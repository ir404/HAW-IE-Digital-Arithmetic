"""
Trains the 784-126-126-10 ReLU NeuralNetwork from NN_MNIST.py on MNIST,
quantizes a copy to FP8 [1,5,2] using fp8_152.py, and builds a standalone
offline interactive HTML visualizer (MNIST_Digits.html) from viewer_template.html.
"""

import base64
import copy
import json
import math
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_FP8_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "fp8"))
for _p in (_THIS_DIR, _FP8_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fp8_152 import FP8_152  # noqa: E402
from NN_MNIST import NeuralNetwork, quantize_fp8  # noqa: E402


@torch.no_grad()
def predict_all(model: nn.Module, x_tensor: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    preds = []
    for start in range(0, x_tensor.size(0), batch_size):
        logits = model(x_tensor[start : start + batch_size])
        preds.append(logits.argmax(dim=1))
    return torch.cat(preds, dim=0)


def extract_flat_fp32(model: nn.Module) -> np.ndarray:
    """Packs [W1.T, b1, W2.T, b2, W3.T, b3] into a contiguous float32 1D array."""
    chunks = []
    for layer in (model.fc1, model.fc2, model.fc3):
        w_in_out = layer.weight.detach().cpu().numpy().T.astype(np.float32)
        b_out = layer.bias.detach().cpu().numpy().astype(np.float32)
        chunks.extend([w_in_out.ravel(), b_out.ravel()])
    return np.concatenate(chunks)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    batch_size = 64
    learning_rate = 0.001
    epochs = 10

    data_dir = os.path.join(_THIS_DIR, "data")
    raw_train = datasets.MNIST(root=data_dir, train=True, download=True)
    raw_test = datasets.MNIST(root=data_dir, train=False, download=True)

    # Pre-normalize uint8 [0..255] -> float32 [0.0..1.0] (identical to transforms.ToTensor())
    x_train = raw_train.data.unsqueeze(1).to(torch.float32).div_(255.0)
    y_train = raw_train.targets.to(torch.long)
    x_test = raw_test.data.unsqueeze(1).to(torch.float32).div_(255.0)
    y_test = raw_test.targets.to(torch.long)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)

    model = NeuralNetwork()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Record W3 (126 x 10) checkpoints at initialization and after every epoch
    checkpoints = [model.fc3.weight.detach().cpu().numpy().T.astype(np.float32).ravel()]
    history = []

    print(f"Training NeuralNetwork (784 -> 126 -> 126 -> 10, ReLU) for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        train_preds = predict_all(model, x_train)
        test_preds = predict_all(model, x_test)
        train_acc = 100.0 * (train_preds == y_train).float().mean().item()
        test_acc = 100.0 * (test_preds == y_test).float().mean().item()

        checkpoints.append(model.fc3.weight.detach().cpu().numpy().T.astype(np.float32).ravel())
        history.append([round(avg_loss, 6), round(train_acc, 4), round(test_acc, 4)])
        print(
            f"  Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%",
            flush=True,
        )

    # Quantize model copy to FP8 [1,5,2] using NN_MNIST.quantize_fp8
    model_quant = copy.deepcopy(model)
    with torch.no_grad():
        for param in model_quant.parameters():
            param.copy_(quantize_fp8(param))

    pred_fp32 = predict_all(model, x_test).numpy()
    pred_fp8 = predict_all(model_quant, x_test).numpy()
    y_test_np = y_test.numpy()

    fp32_correct = int(np.sum(pred_fp32 == y_test_np))
    fp8_correct = int(np.sum(pred_fp8 == y_test_np))
    fp32_acc = 100.0 * fp32_correct / len(y_test_np)
    fp8_acc = 100.0 * fp8_correct / len(y_test_np)
    agree_pct = 100.0 * float(np.mean(pred_fp32 == pred_fp8))

    print(f"\nFinal FP32 Test Accuracy        : {fp32_acc:.2f}% ({fp32_correct}/10000)")
    print(f"Final FP8 [1,5,2] Test Accuracy : {fp8_acc:.2f}% ({fp8_correct}/10000)")
    print(f"FP32 vs FP8 Prediction Agreement: {agree_pct:.2f}%")

    # Pack FP32 parameters and exact FP8 8-bit codes
    flat_fp32 = extract_flat_fp32(model)
    fp8_objs = [FP8_152.from_float(float(v)) for v in flat_fp32]
    assert not any(o.is_inf() or o.is_nan() for o in fp8_objs), "Unexpected Inf/NaN in quantized weights!"
    flat_fp8_codes = np.array([o.to_bits() for o in fp8_objs], dtype=np.uint8)

    fp8_lut = []
    for bits in range(256):
        val = FP8_152.from_bits(bits).to_float()
        fp8_lut.append(val if math.isfinite(val) else 0.0)

    # Curate representative test samples: balanced digits + mistakes + FP32!=FP8 cases
    selected: list[int] = []
    seen: set[int] = set()

    # 1. Interleaved clean samples across digits 0..9 (80 samples)
    per_digit = [np.where((y_test_np == d) & (pred_fp32 == d))[0] for d in range(10)]
    for round_idx in range(8):
        for d in range(10):
            if round_idx < len(per_digit[d]):
                idx = int(per_digit[d][round_idx])
                if idx not in seen:
                    selected.append(idx)
                    seen.add(idx)

    # 2. Disagreements between FP32 and FP8 (up to 25)
    diff_indices = np.where(pred_fp32 != pred_fp8)[0]
    for idx in diff_indices[:25]:
        i = int(idx)
        if i not in seen:
            selected.append(i)
            seen.add(i)

    # 3. Misclassified digits (up to 25)
    err_indices = np.where(pred_fp32 != y_test_np)[0]
    for idx in err_indices[:25]:
        i = int(idx)
        if i not in seen:
            selected.append(i)
            seen.add(i)

    sample_imgs_u8 = raw_test.data[selected].numpy().astype(np.uint8).reshape(-1, 784)
    sample_labels = [int(y_test_np[i]) for i in selected]

    payload = {
        "epochs": epochs,
        "fp32_b64": base64.b64encode(flat_fp32.tobytes()).decode("ascii"),
        "fp8_b64": base64.b64encode(flat_fp8_codes.tobytes()).decode("ascii"),
        "fp8_lut": fp8_lut,
        "ckpt_b64": base64.b64encode(np.concatenate(checkpoints).astype(np.float32).tobytes()).decode("ascii"),
        "samples_b64": base64.b64encode(sample_imgs_u8.tobytes()).decode("ascii"),
        "labels": sample_labels,
        "history": history,
        "test_fp32_acc": round(fp32_acc, 2),
        "test_fp8_acc": round(fp8_acc, 2),
        "test_fp32_correct": fp32_correct,
        "test_fp8_correct": fp8_correct,
        "agree_pct": round(agree_pct, 2),
    }

    template_path = os.path.join(_THIS_DIR, "viewer_template.html")
    out_html_path = os.path.join(_THIS_DIR, "MNIST_Digits.html")

    with open(template_path, "r", encoding="utf-8") as f:
        html_template = f.read()

    json_blob = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    final_html = html_template.replace("MODEL_DATA", json_blob, 1)

    with open(out_html_path, "w", encoding="utf-8") as f:
        f.write(final_html)

    size_kb = os.path.getsize(out_html_path) / 1024.0
    print(
        f"\nBuilt standalone interactive viewer: {out_html_path} ({size_kb:.1f} KB, "
        f"{len(selected)} embedded samples, {len(diff_indices)} total FP32!=FP8 test cases)."
    )


if __name__ == "__main__":
    main()
