"""
Software Model of Huynh (2017) Deep Neural Network Accelerator Architecture
(Updated with ReLU Hidden Activations).

Reference:
    Thang Viet Huynh, "Deep Neural Network Accelerator based on FPGA,"
    2017 4th NAFOSTED Conference on Information and Computer Science, pp. 254-257.

Architecture details:
  - Fully-connected feedforward DNN with M computing layers (up to 8 layers).
  - Forward propagation (Algorithm 1):
        x_{k+1} = f(W_k * x_k),   k = 1, ..., M - 1   (hidden layers)
        output  = W_M * x_M                           (output layer logits)
    where f(t) = max(0, t) is the ReLU activation function (replacing the
    paper's logistic sigmoid for simpler FPGA hardware implementation).
  - Bias convention (Section II.D, Fig. 3):
    Each layer's weight matrix W_k has shape (n_out, n_in + 1), where the extra
    column holds the bias weight multiplied by a constant input of 1.0
    (e.g., for 5-3-5-2-3: W1 is 3x6, W2 is 5x4, W3 is 2x6, W4 is 3x3).
  - Hardware execution model (Section II.B-D):
    A single physical computing layer (DNN_Layer) containing S = max(n_k) neurons
    is reused sequentially across logical layers. Within a layer, all neurons
    compute in parallel while the N = n_in + 1 inputs are streamed sequentially
    into each neuron's Dot_Product (MAC) unit, followed by Activation_Function.
  - Benchmark topologies on MNIST (Table III, FP16 on FPGA):
        784-40-40-10   -> 97.20% (Virtex-5 XC5VLX-110T, optimal 2 hidden layers)
        784-126-126-10 -> 98.16% (ZynQ-7000 XC7Z045, optimal 2 hidden layers)
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np


def relu(t: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation: f(t) = max(0, t)."""
    return np.maximum(np.float32(0.0), t)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    """Derivative of ReLU with respect to pre-activation z: 1 if z > 0 else 0."""
    return (z > 0.0).astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax used during training for cross-entropy loss."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def load_mnist(npz_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads MNIST from a local .npz file and normalizes 28x28 pixels to [0, 1]."""
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"MNIST dataset not found at '{npz_path}'. "
            "Download mnist.npz first."
        )
    with np.load(npz_path) as data:
        x_train = data["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
        y_train = data["y_train"].astype(np.int64)
        x_test = data["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
        y_test = data["y_test"].astype(np.int64)
    return x_train, y_train, x_test, y_test


class HuynhDNN:
    """
    Software model of the Huynh (2017) fully-connected feedforward DNN with ReLU
    hidden activations and linear output logits.

    Stores augmented weight matrices W_k of shape (n_out, n_in + 1), matching
    the paper's Weight_Memory layout where the last column is the neuron bias.
    """

    def __init__(self, layer_sizes: list[int], seed: int = 42):
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output sizes.")
        self.layer_sizes = list(layer_sizes)
        self.num_layers = len(layer_sizes) - 1  # M computing layers
        self.max_neurons = max(layer_sizes[1:])  # S physical computing neurons

        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        for idx, (n_in, n_out) in enumerate(zip(layer_sizes[:-1], layer_sizes[1:])):
            # He / Kaiming normal initialization suited for ReLU hidden layers
            scale = np.sqrt(2.0 / n_in) if idx < self.num_layers - 1 else np.sqrt(1.0 / n_in)
            w_mat = rng.normal(0.0, scale, size=(n_out, n_in)).astype(np.float32)
            bias_col = np.zeros((n_out, 1), dtype=np.float32)
            # Augmented matrix W_k: (n_out, n_in + 1)
            self.weights.append(np.hstack([w_mat, bias_col]))

    @property
    def topology_str(self) -> str:
        return "-".join(str(s) for s in self.layer_sizes)

    def forward_fp32(
        self, x: np.ndarray, return_cache: bool = False
    ) -> np.ndarray | tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """
        Standard FP32 batched forward propagation following Algorithm 1:
            Hidden layers (k = 1..M-1): x_{k+1} = ReLU(W_k @ [x_k; 1])
            Output layer  (k = M)     : logits  = W_M @ [x_M; 1]
        """
        single = x.ndim == 1
        a = np.atleast_2d(x).astype(np.float32)
        activations = [a]
        pre_activations = []

        for k, w_k in enumerate(self.weights):
            ones = np.ones((a.shape[0], 1), dtype=np.float32)
            a_aug = np.hstack([a, ones])  # (batch, n_in + 1)
            z = a_aug @ w_k.T             # (batch, n_out)
            a = relu(z) if k < self.num_layers - 1 else z
            pre_activations.append(z)
            activations.append(a)

        out = a[0] if single else a
        if return_cache:
            return out, activations, pre_activations
        return out

    def forward_fp16(self, x: np.ndarray) -> np.ndarray:
        """
        IEEE FP16 (half-precision) forward propagation matching the 2017 Huynh
        paper's 16-bit floating-point representation with ReLU activations.
        """
        single = x.ndim == 1
        a = np.atleast_2d(x).astype(np.float16)

        for k, w_k in enumerate(self.weights):
            w16 = w_k.astype(np.float16)
            ones = np.ones((a.shape[0], 1), dtype=np.float16)
            a_aug = np.hstack([a, ones])
            z = a_aug @ w16.T
            a = np.maximum(np.float16(0.0), z) if k < self.num_layers - 1 else z

        return a[0] if single else a

    def forward_hardware_sim_fp32(self, x_single: np.ndarray) -> np.ndarray:
        """
        Single-sample forward propagation explicitly mirroring Huynh's single
        physical DNN_Layer architecture (Fig. 2 & Fig. 4):
          - Reuses S = max_neurons physical neurons across M logical layers.
          - Streams N = n_in + 1 inputs sequentially into parallel Dot_Product MACs.
        """
        # Register file holding outputs of the S physical neurons
        neuron_reg = np.zeros(self.max_neurons, dtype=np.float32)
        current_in = np.asarray(x_single, dtype=np.float32)

        for layer_select in range(self.num_layers):
            w_k = self.weights[layer_select]
            n_out, n_inputs = w_k.shape  # n_inputs = n_in + 1 (includes bias input 1.0)
            x_aug = np.append(current_in, np.float32(1.0))

            # Parallel Dot_Product across active neurons, sequential MAC over N inputs
            acc = np.zeros(n_out, dtype=np.float32)
            for i in range(n_inputs):
                acc = acc + w_k[:, i] * x_aug[i]

            # Activation_Function unit: ReLU on hidden layers, linear logits on output
            if layer_select < self.num_layers - 1:
                neuron_reg[:n_out] = relu(acc)
            else:
                neuron_reg[:n_out] = acc
            current_in = neuron_reg[:n_out].copy()

        return current_in

    def backpropagation(
        self,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
        y_onehot: np.ndarray,
        weight_decay: float = 1e-4,
    ) -> tuple[list[np.ndarray], float]:
        """
        Dedicated backpropagation step for softmax cross-entropy loss with ReLU
        hidden layers.

        Args:
            activations: Cached layer outputs [x_1, a_1, ..., logits] from forward propagation.
            pre_activations: Cached pre-activation values [z_1, ..., z_M] from forward propagation.
            y_onehot: Ground-truth one-hot targets of shape (batch, num_classes).
            weight_decay: L2 regularization factor applied to weights (excluding bias column).

        Returns:
            grads: List of gradient arrays matching self.weights shapes.
            loss: Scalar mean cross-entropy loss for the mini-batch.
        """
        bs = y_onehot.shape[0]
        logits = pre_activations[-1]
        probs = softmax(logits)

        # Categorical cross-entropy loss
        eps = 1e-7
        probs_clipped = np.clip(probs, eps, 1.0 - eps)
        loss = float(-np.mean(np.sum(y_onehot * np.log(probs_clipped), axis=1)))

        # Output layer gradient for softmax + cross-entropy: (probs - y_onehot) / bs
        delta = (probs - y_onehot) / bs  # (bs, n_out)
        grads: list[np.ndarray] = [np.empty_like(w) for w in self.weights]

        for k in range(self.num_layers - 1, -1, -1):
            a_prev = activations[k]
            ones = np.ones((bs, 1), dtype=np.float32)
            a_prev_aug = np.hstack([a_prev, ones])  # (bs, n_in + 1)

            # Gradient w.r.t. augmented weight matrix W_k
            grad_w = (delta.T @ a_prev_aug).astype(np.float32)
            # Apply L2 weight decay only to weights (not the bias column)
            if weight_decay > 0.0:
                grad_w[:, :-1] += weight_decay * self.weights[k][:, :-1]
            grads[k] = grad_w

            # Propagate delta backward through W_k and ReLU derivative
            if k > 0:
                w_no_bias = self.weights[k][:, :-1]
                delta = (delta @ w_no_bias) * relu_derivative(pre_activations[k - 1])

        return grads, loss

    def update_params(
        self,
        grads: list[np.ndarray],
        velocities: list[np.ndarray],
        lr: float,
        momentum: float = 0.9,
    ) -> None:
        """
        Updates all layer weight matrices in-place using SGD with momentum.

        Args:
            grads: Gradients computed by backpropagation().
            velocities: Per-layer momentum velocity buffers (updated in-place).
            lr: Current learning rate.
            momentum: Momentum coefficient.
        """
        for k in range(self.num_layers):
            velocities[k] = momentum * velocities[k] - lr * grads[k]
            self.weights[k] += velocities[k]

    def predict(self, x: np.ndarray, precision: str = "fp32") -> np.ndarray:
        if precision == "fp32":
            logits = self.forward_fp32(x)
        elif precision == "fp16":
            logits = self.forward_fp16(x)
        else:
            raise ValueError(f"Unsupported precision: {precision}")
        return np.argmax(logits, axis=-1)

    def evaluate(self, x: np.ndarray, y: np.ndarray, precision: str = "fp32") -> float:
        preds = self.predict(x, precision=precision)
        return float(np.mean(preds == y))

    def train_sgd(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 0.05,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        lr_decay: float = 0.95,
        seed: int = 42,
        verbose: bool = True,
    ) -> dict[str, list[float]]:
        """
        Off-line backpropagation training with mini-batch SGD + momentum in FP32
        (mirroring Section III.A of Huynh 2017).
        """
        rng = np.random.default_rng(seed)
        n_samples = x_train.shape[0]
        num_classes = self.layer_sizes[-1]
        y_onehot = np.eye(num_classes, dtype=np.float32)[y_train]

        velocities = [np.zeros_like(w) for w in self.weights]
        history = {"train_loss": [], "train_acc": [], "val_acc": []}

        t0 = time.perf_counter()
        current_lr = lr

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            x_shuf = x_train[perm]
            y_shuf = y_onehot[perm]

            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                xb = x_shuf[start : start + batch_size]
                yb = y_shuf[start : start + batch_size]
                bs = xb.shape[0]

                # 1. Forward propagation
                _, activations, pre_activations = self.forward_fp32(xb, return_cache=True)

                # 2. Backpropagation
                grads, loss = self.backpropagation(
                    activations, pre_activations, yb, weight_decay=weight_decay
                )
                epoch_loss += loss * bs

                # 3. Parameter update (SGD with momentum)
                self.update_params(grads, velocities, current_lr, momentum=momentum)

            current_lr *= lr_decay
            avg_loss = epoch_loss / n_samples
            train_acc = self.evaluate(x_train[:10000], y_train[:10000], precision="fp32")
            history["train_loss"].append(float(avg_loss))
            history["train_acc"].append(train_acc)

            val_str = ""
            if x_val is not None and y_val is not None:
                val_acc = self.evaluate(x_val, y_val, precision="fp32")
                history["val_acc"].append(val_acc)
                val_str = f" | test_acc: {val_acc * 100:6.2f}%"

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
                elapsed = time.perf_counter() - t0
                print(
                    f"Epoch {epoch:2d}/{epochs} ({elapsed:5.1f}s) | "
                    f"loss: {avg_loss:.4f} | train_acc: {train_acc * 100:6.2f}%{val_str}"
                )

        return history

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload: dict[str, Any] = {"layer_sizes": np.array(self.layer_sizes, dtype=np.int64)}
        for idx, w in enumerate(self.weights):
            payload[f"W{idx + 1}"] = w
        np.savez(path, **payload)

    @classmethod
    def load(cls, path: str) -> "HuynhDNN":
        with np.load(path) as data:
            layer_sizes = data["layer_sizes"].tolist()
            model = cls(layer_sizes)
            model.weights = [data[f"W{i + 1}"].astype(np.float32) for i in range(model.num_layers)]
        return model


if __name__ == "__main__":
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    mnist_path = os.path.join(repo_root, "data", "mnist.npz")
    weights_dir = os.path.join(os.path.dirname(__file__), "weights")

    x_train, y_train, x_test, y_test = load_mnist(mnist_path)

    # Train both optimal 2-hidden-layer topologies from Huynh (2017) Table III
    for topo in ([784, 40, 40, 10], [784, 126, 126, 10]):
        dnn = HuynhDNN(topo, seed=42)
        print(f"\n=== Training Huynh DNN (ReLU) {dnn.topology_str} (S={dnn.max_neurons} physical neurons) ===")
        dnn.train_sgd(x_train, y_train, x_test, y_test, epochs=25, batch_size=64, lr=0.05)

        fp32_acc = dnn.evaluate(x_test, y_test, precision="fp32")
        fp16_acc = dnn.evaluate(x_test, y_test, precision="fp16")
        print(f"Final Test Accuracy ({dnn.topology_str}): FP32 = {fp32_acc*100:.2f}%, FP16 = {fp16_acc*100:.2f}%")

        # Verify hardware sequential simulator matches batched FP32
        diff = np.max(np.abs(dnn.forward_fp32(x_test[0]) - dnn.forward_hardware_sim_fp32(x_test[0])))
        print(f"Max abs diff (batched FP32 vs sequential hardware sim): {diff:.2e}")

        save_path = os.path.join(weights_dir, f"huynh_{dnn.topology_str}.npz")
        dnn.save(save_path)
        print(f"Saved weights to {save_path}")
