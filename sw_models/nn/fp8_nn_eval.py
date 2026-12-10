"""
FP8 [1,5,2] Evaluation of the Huynh (2017) Deep Neural Network on MNIST.

Evaluates how well the user's FP8_152 floating-point software model
(`sw_models/fp8/fp8_152.py`) performs on the Huynh (2017) FPGA DNN architecture
compared against FP32 and FP16 (the paper's 16-bit baseline).

Because FP8_152 is an 8-bit format (only 256 bit patterns), we precompute exact
256x256 lookup tables directly from `FP8_152.add()` and `FP8_152.mul()`, and
verify 100% bit-exactness against direct Python `FP8_152` object execution on
real MNIST samples before running full 10,000-image evaluations.

Evaluated arithmetic modes:
  1. FP32 Baseline           : Standard single-precision float32 inference.
  2. FP16 (Huynh 2017)       : IEEE half-precision float16 inference.
  3. FP8_152 + FP32 Acc      : FP8_152 inputs, weights & activations; FP32 MAC accumulator.
  4. FP8_152 Sequential MAC  : Full bit-exact FP8_152 (Huynh sequential Dot_Product order).
  5. FP8_152 Tree-Reduce MAC : Full bit-exact FP8_152 using a balanced adder tree (depth log2 N).
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

# Ensure sibling packages (fp8/ and nn/) are importable regardless of CWD
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SW_MODELS_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_FP8_DIR = os.path.join(_SW_MODELS_DIR, "fp8")
for _p in (_FP8_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fp8_152 import FP8_152  # noqa: E402
from huynh_dnn import HuynhDNN, load_mnist, relu  # noqa: E402


class FP8_152_Engine:
    """
    Bit-exact LUT-accelerated execution engine built directly from FP8_152.

    Every entry in ADD_LUT, MUL_LUT, DECODE_LUT, and RELU_LUT is generated
    directly by calling `FP8_152` methods, guaranteeing exact bit-level fidelity.
    """

    def __init__(self) -> None:
        t0 = time.perf_counter()
        objs = [FP8_152.from_bits(b) for b in range(256)]

        self.decode_lut = np.array([o.to_float() for o in objs], dtype=np.float32)

        # 256x256 exact bit-level tables for FP8_152.add and FP8_152.mul
        self.add_lut = np.empty((256, 256), dtype=np.uint8)
        self.mul_lut = np.empty((256, 256), dtype=np.uint8)
        for a in range(256):
            oa = objs[a]
            for b in range(256):
                ob = objs[b]
                self.add_lut[a, b] = oa.add(ob).to_bits()
                self.mul_lut[a, b] = oa.mul(ob).to_bits()

        # 256-entry exact activation LUT for ReLU f(t) = max(0, t)
        self.relu_lut = np.empty(256, dtype=np.uint8)
        for b, ob in enumerate(objs):
            if ob.is_nan():
                self.relu_lut[b] = FP8_152.nan().to_bits()
            elif ob.sign == 1:
                self.relu_lut[b] = FP8_152.zero(0).to_bits()
            else:
                self.relu_lut[b] = ob.to_bits()

        self.zero_bits = np.uint8(FP8_152.zero(0).to_bits())
        self.one_bits = np.uint8(FP8_152.from_float(1.0).to_bits())
        self.build_time_s = time.perf_counter() - t0

    @staticmethod
    def encode_array(arr: np.ndarray) -> np.ndarray:
        """
        Vectorized encoder matching FP8_152.from_float() bit-for-bit.
        """
        x = np.asarray(arr, dtype=np.float64)
        out = np.zeros(x.shape, dtype=np.uint8)

        nan_mask = np.isnan(x)
        inf_mask = np.isinf(x)
        sign = (np.copysign(1.0, x) < 0).astype(np.uint8)
        abs_x = np.abs(x)
        zero_mask = (abs_x == 0.0) & ~nan_mask

        finite_nz = ~(nan_mask | inf_mask | zero_mask)

        if np.any(finite_nz):
            vals = abs_x[finite_nz]
            s_nz = sign[finite_nz]
            m, e = np.frexp(vals)
            m = m * 2.0
            e = e - 1
            biased_exp = e + FP8_152.BIAS

            # Normal range before rounding
            underflow = biased_exp <= FP8_152.EXP_ZERO
            overflow = biased_exp >= FP8_152.EXP_SPECIAL
            normal = ~(underflow | overflow)

            codes = np.zeros(vals.shape, dtype=np.uint8)
            codes[underflow] = (s_nz[underflow] << 7)  # FTZ
            codes[overflow] = (s_nz[overflow] << 7) | (FP8_152.EXP_SPECIAL << 2)

            if np.any(normal):
                mn = m[normal] - 1.0
                en = biased_exp[normal].copy()
                sn = s_nz[normal]
                frac = np.floor(mn * 4.0 + 0.5).astype(np.int64)

                carry = frac >= 4
                en[carry] += 1
                frac[carry] = 0

                ovf_after = en >= FP8_152.EXP_SPECIAL
                norm_codes = np.empty(en.shape, dtype=np.uint8)
                norm_codes[ovf_after] = (sn[ovf_after] << 7) | (FP8_152.EXP_SPECIAL << 2)
                ok = ~ovf_after
                norm_codes[ok] = (
                    (sn[ok] << 7)
                    | (en[ok].astype(np.uint8) << 2)
                    | (frac[ok].astype(np.uint8) & 0x03)
                )
                codes[normal] = norm_codes

            out[finite_nz] = codes

        out[zero_mask] = sign[zero_mask] << 7
        out[inf_mask] = (sign[inf_mask] << 7) | (FP8_152.EXP_SPECIAL << 2)
        out[nan_mask] = (FP8_152.EXP_SPECIAL << 2) | FP8_152.FRAC_NAN
        return out

    def decode_array(self, bits: np.ndarray) -> np.ndarray:
        return self.decode_lut[bits]

    def verify_encoder(self) -> None:
        """Asserts encode_array matches FP8_152.from_float on edge & random values."""
        rng = np.random.default_rng(123)
        samples = np.concatenate([
            self.decode_lut.astype(np.float64),
            np.array([0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1e-10, -1e-10, 1e6, -1e6]),
            rng.normal(0.0, 5.0, size=2000),
            rng.uniform(-1e-3, 1e-3, size=1000),
        ])
        vec_bits = self.encode_array(samples)
        ref_bits = np.array([FP8_152.from_float(float(v)).to_bits() for v in samples], dtype=np.uint8)
        mismatches = np.sum(vec_bits != ref_bits)
        assert mismatches == 0, f"Encoder mismatch on {mismatches} values!"

    def forward_direct_objects(self, model: HuynhDNN, x_single: np.ndarray) -> np.ndarray:
        """
        Reference single-sample forward propagation calling FP8_152 Python objects
        directly in Huynh's sequential MAC order. Used to prove bit-exactness of
        the LUT engine.
        """
        a = [FP8_152.from_float(float(v)) for v in x_single]
        one = FP8_152.from_float(1.0)

        for layer_idx, w_k in enumerate(model.weights):
            a_aug = a + [one]
            n_out, n_in = w_k.shape
            is_hidden = layer_idx < model.num_layers - 1
            next_a = []
            for neuron_idx in range(n_out):
                acc = FP8_152.zero(0)
                w_row = w_k[neuron_idx]
                for i in range(n_in):
                    w_fp8 = FP8_152.from_float(float(w_row[i]))
                    prod = w_fp8.mul(a_aug[i])
                    acc = acc.add(prod)
                # ReLU on hidden layers; raw linear logits on the output layer
                if is_hidden:
                    if acc.is_nan():
                        act = FP8_152.nan()
                    elif acc.sign == 1:
                        act = FP8_152.zero(0)
                    else:
                        act = acc
                else:
                    act = acc
                next_a.append(act)
            a = next_a

        return np.array([o.to_bits() for o in a], dtype=np.uint8)

    def forward_fp8_mixed_acc(self, model: HuynhDNN, x: np.ndarray) -> np.ndarray:
        """
        Mode 3: Inputs, weights, and layer activations quantized to FP8_152,
        while the dot-product accumulation runs in FP32.
        """
        a_bits = self.encode_array(np.atleast_2d(x))
        a = self.decode_array(a_bits)

        for layer_idx, w_k in enumerate(model.weights):
            w_q = self.decode_array(self.encode_array(w_k))
            ones = np.ones((a.shape[0], 1), dtype=np.float32)
            a_aug = np.hstack([a, ones])
            z = a_aug @ w_q.T
            a_fp32 = relu(z) if layer_idx < model.num_layers - 1 else z
            # Quantize layer output back to FP8_152
            a = self.decode_array(self.encode_array(a_fp32))

        return a

    def forward_fp8_sequential(
        self, model: HuynhDNN, x: np.ndarray, batch_size: int = 1000
    ) -> tuple[np.ndarray, dict[str, int]]:
        """
        Mode 4: 100% bit-exact FP8_152 sequential MAC (Huynh hardware order).
        Returns (output_bits, diagnostics).
        """
        x2d = np.atleast_2d(x)
        n_samples = x2d.shape[0]
        w_bits_list = [self.encode_array(w) for w in model.weights]
        add_lut = self.add_lut
        mul_lut = self.mul_lut
        relu_lut = self.relu_lut

        all_out_bits = np.empty((n_samples, model.layer_sizes[-1]), dtype=np.uint8)
        inf_pre_count = 0
        nan_pre_count = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            bs = end - start
            a_bits = self.encode_array(x2d[start:end])

            for layer_idx, w_bits in enumerate(w_bits_list):
                n_out, n_in = w_bits.shape
                ones = np.full((bs, 1), self.one_bits, dtype=np.uint8)
                a_aug = np.hstack([a_bits, ones])  # (bs, n_in)

                acc = np.full((bs, n_out), self.zero_bits, dtype=np.uint8)
                for i in range(n_in):
                    # Broadcast: a_aug[:, i:i+1] is (bs, 1), w_bits[:, i] is (n_out,)
                    prod = mul_lut[w_bits[:, i], a_aug[:, i : i + 1]]
                    acc = add_lut[acc, prod]

                # Track Inf / NaN occurrences in pre-activations
                exp_field = (acc >> 2) & 0x1F
                frac_field = acc & 0x03
                inf_pre_count += int(np.sum((exp_field == 31) & (frac_field == 0)))
                nan_pre_count += int(np.sum((exp_field == 31) & (frac_field != 0)))

                a_bits = relu_lut[acc] if layer_idx < model.num_layers - 1 else acc

            all_out_bits[start:end] = a_bits

        return all_out_bits, {"pre_act_inf": inf_pre_count, "pre_act_nan": nan_pre_count}

    def forward_fp8_tree(
        self, model: HuynhDNN, x: np.ndarray, batch_size: int = 500
    ) -> tuple[np.ndarray, dict[str, int]]:
        """
        Mode 5: 100% bit-exact FP8_152 with balanced pairwise tree reduction
        instead of sequential accumulation (reduces rounding depth from N to log2 N).
        """
        x2d = np.atleast_2d(x)
        n_samples = x2d.shape[0]
        w_bits_list = [self.encode_array(w) for w in model.weights]
        add_lut = self.add_lut
        mul_lut = self.mul_lut
        relu_lut = self.relu_lut

        all_out_bits = np.empty((n_samples, model.layer_sizes[-1]), dtype=np.uint8)
        inf_pre_count = 0
        nan_pre_count = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            bs = end - start
            a_bits = self.encode_array(x2d[start:end])

            for layer_idx, w_bits in enumerate(w_bits_list):
                n_out, n_in = w_bits.shape
                ones = np.full((bs, 1), self.one_bits, dtype=np.uint8)
                a_aug = np.hstack([a_bits, ones])  # (bs, n_in)

                # Compute all products: shape (bs, n_out, n_in)
                # Note: w_bits is (n_out, n_in), a_aug[:, None, :] is (bs, 1, n_in)
                prods = mul_lut[w_bits[None, :, :], a_aug[:, None, :]]

                # Balanced pairwise reduction along axis=-1
                cur = prods
                while cur.shape[-1] > 1:
                    k = cur.shape[-1]
                    pairs = k // 2
                    summed = add_lut[cur[:, :, 0 : 2 * pairs : 2], cur[:, :, 1 : 2 * pairs : 2]]
                    if k % 2 == 1:
                        cur = np.concatenate([summed, cur[:, :, -1:]], axis=-1)
                    else:
                        cur = summed
                acc = cur[:, :, 0]

                exp_field = (acc >> 2) & 0x1F
                frac_field = acc & 0x03
                inf_pre_count += int(np.sum((exp_field == 31) & (frac_field == 0)))
                nan_pre_count += int(np.sum((exp_field == 31) & (frac_field != 0)))

                a_bits = relu_lut[acc] if layer_idx < model.num_layers - 1 else acc

            all_out_bits[start:end] = a_bits

        return all_out_bits, {"pre_act_inf": inf_pre_count, "pre_act_nan": nan_pre_count}


def analyze_weight_quantization(engine: FP8_152_Engine, model: HuynhDNN) -> dict[str, float]:
    """Computes quantization statistics when encoding FP32 weights into FP8_152."""
    all_w = np.concatenate([w.ravel() for w in model.weights])
    w_bits = engine.encode_array(all_w)
    w_q = engine.decode_array(w_bits)

    exp_field = (w_bits >> 2) & 0x1F
    frac_field = w_bits & 0x03
    ftz_pct = 100.0 * float(np.mean((all_w != 0.0) & (exp_field == 0)))
    inf_pct = 100.0 * float(np.mean((exp_field == 31) & (frac_field == 0)))
    mae = float(np.mean(np.abs(all_w - w_q)))
    rmse = float(np.sqrt(np.mean((all_w - w_q) ** 2)))
    return {
        "total_params": int(all_w.size),
        "min_w": float(np.min(all_w)),
        "max_w": float(np.max(all_w)),
        "ftz_pct": ftz_pct,
        "inf_pct": inf_pct,
        "mae": mae,
        "rmse": rmse,
    }


def evaluate_model(
    engine: FP8_152_Engine,
    model: HuynhDNN,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Runs all 5 precision modes on a trained HuynhDNN and collects metrics."""
    print(f"\n{'=' * 72}")
    print(f"Evaluating Huynh DNN Topology: {model.topology_str} (S = {model.max_neurons} neurons)")
    print(f"{'=' * 72}")

    # 1. Bit-exactness check on sample #0 against direct Python FP8_152 objects
    t_ver = time.perf_counter()
    direct_bits = engine.forward_direct_objects(model, x_test[0])
    lut_bits, _ = engine.forward_fp8_sequential(model, x_test[0:1], batch_size=1)
    assert np.array_equal(direct_bits, lut_bits[0]), (
        f"Bit mismatch between direct FP8_152 objects and LUT engine!\n"
        f"Direct: {direct_bits}\nLUT:    {lut_bits[0]}"
    )
    print(
        f"[VERIFIED] LUT sequential engine matches direct FP8_152 Python objects "
        f"bit-for-bit on test image #0 ({time.perf_counter() - t_ver:.2f}s)."
    )

    # Weight quantization stats
    w_stats = analyze_weight_quantization(engine, model)
    print(
        f"Weights ({w_stats['total_params']:,} params): range [{w_stats['min_w']:.3f}, {w_stats['max_w']:.3f}], "
        f"FTZ = {w_stats['ftz_pct']:.3f}%, Inf = {w_stats['inf_pct']:.3f}%, "
        f"MAE = {w_stats['mae']:.4f}, RMSE = {w_stats['rmse']:.4f}"
    )

    results = {"topology": model.topology_str, "w_stats": w_stats, "modes": {}}

    # Mode 1: FP32 Baseline
    t0 = time.perf_counter()
    out_fp32 = model.forward_fp32(x_test)
    pred_fp32 = np.argmax(out_fp32, axis=1)
    acc_fp32 = float(np.mean(pred_fp32 == y_test))
    results["modes"]["FP32"] = {
        "acc": acc_fp32,
        "preds": pred_fp32,
        "time_s": time.perf_counter() - t0,
    }

    # Mode 2: FP16 (Huynh 2017 paper)
    t0 = time.perf_counter()
    out_fp16 = model.forward_fp16(x_test)
    pred_fp16 = np.argmax(out_fp16, axis=1)
    acc_fp16 = float(np.mean(pred_fp16 == y_test))
    results["modes"]["FP16 (Paper)"] = {
        "acc": acc_fp16,
        "preds": pred_fp16,
        "time_s": time.perf_counter() - t0,
    }

    # Mode 3: FP8_152 Storage + FP32 Accumulator
    t0 = time.perf_counter()
    out_mixed = engine.forward_fp8_mixed_acc(model, x_test)
    pred_mixed = np.argmax(out_mixed, axis=1)
    acc_mixed = float(np.mean(pred_mixed == y_test))
    results["modes"]["FP8_152 + FP32 Acc"] = {
        "acc": acc_mixed,
        "preds": pred_mixed,
        "time_s": time.perf_counter() - t0,
    }

    # Mode 4: Full Bit-Exact FP8_152 Sequential MAC
    t0 = time.perf_counter()
    out_seq_bits, diag_seq = engine.forward_fp8_sequential(model, x_test)
    out_seq = engine.decode_array(out_seq_bits)
    pred_seq = np.argmax(out_seq, axis=1)
    acc_seq = float(np.mean(pred_seq == y_test))
    results["modes"]["FP8_152 Seq MAC"] = {
        "acc": acc_seq,
        "preds": pred_seq,
        "time_s": time.perf_counter() - t0,
        "diag": diag_seq,
    }

    # Mode 5: Full Bit-Exact FP8_152 Tree-Reduction MAC
    t0 = time.perf_counter()
    out_tree_bits, diag_tree = engine.forward_fp8_tree(model, x_test)
    out_tree = engine.decode_array(out_tree_bits)
    pred_tree = np.argmax(out_tree, axis=1)
    acc_tree = float(np.mean(pred_tree == y_test))
    results["modes"]["FP8_152 Tree MAC"] = {
        "acc": acc_tree,
        "preds": pred_tree,
        "time_s": time.perf_counter() - t0,
        "diag": diag_tree,
    }

    # Print summary table
    print(f"\n{'Mode':<22} | {'Accuracy':>9} | {'Delta vs FP32':>13} | {'Time':>7} | Notes")
    print("-" * 78)
    for name, info in results["modes"].items():
        delta = (info["acc"] - acc_fp32) * 100.0
        notes = ""
        if "diag" in info:
            notes = f"pre-act Inf={info['diag']['pre_act_inf']}, NaN={info['diag']['pre_act_nan']}"
        print(
            f"{name:<22} | {info['acc']*100:8.2f}% | {delta:+12.2f}% | "
            f"{info['time_s']:6.2f}s | {notes}"
        )

    # Agreement rate with FP32 predictions
    for name in ("FP8_152 + FP32 Acc", "FP8_152 Seq MAC", "FP8_152 Tree MAC"):
        agree = float(np.mean(results["modes"][name]["preds"] == pred_fp32)) * 100.0
        print(f"  Prediction agreement with FP32 ({name}): {agree:.2f}%")

    return results


def save_comparison_plot(all_results: list[dict], y_test: np.ndarray, out_path: str) -> None:
    """Generates a visual comparison chart of FP32 vs FP16 vs FP8_152 modes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mode_names = [
        "FP32",
        "FP16 (Paper)",
        "FP8_152 + FP32 Acc",
        "FP8_152 Seq MAC",
        "FP8_152 Tree MAC",
    ]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    fig.suptitle(
        "Huynh (2017) FPGA DNN Architecture on MNIST: FP32 vs FP16 vs FP8 [1,5,2]",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Overall Accuracy Comparison across topologies
    ax1 = axes[0]
    x_pos = np.arange(len(all_results))
    width = 0.15
    for idx, mode in enumerate(mode_names):
        accs = [r["modes"][mode]["acc"] * 100.0 for r in all_results]
        bars = ax1.bar(
            x_pos + (idx - 2) * width,
            accs,
            width=width,
            label=mode,
            color=colors[idx],
        )
        for bar, val in zip(bars, accs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.35,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=45,
            )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([r["topology"] for r in all_results], fontsize=10)
    ax1.set_ylabel("MNIST Test Accuracy (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("1. Overall MNIST Test Accuracy (10,000 images)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Per-Digit Accuracy for the primary topology (784-40-40-10)
    ax2 = axes[1]
    primary = all_results[0]
    digits = np.arange(10)
    for mode, color, marker in [
        ("FP32", "#1f77b4", "o"),
        ("FP8_152 + FP32 Acc", "#ff7f0e", "s"),
        ("FP8_152 Seq MAC", "#d62728", "^"),
        ("FP8_152 Tree MAC", "#9467bd", "D"),
    ]:
        preds = primary["modes"][mode]["preds"]
        per_digit = [float(np.mean(preds[y_test == d] == d)) * 100.0 for d in digits]
        ax2.plot(digits, per_digit, marker=marker, linewidth=1.8, label=mode, color=color)

    ax2.set_xticks(digits)
    ax2.set_xlabel("MNIST Digit Class")
    ax2.set_ylabel("Recognition Accuracy (%)")
    ax2.set_title(f"2. Per-Digit Accuracy ({primary['topology']})")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved evaluation chart to: {out_path}")


if __name__ == "__main__":
    repo_root = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
    mnist_path = os.path.join(repo_root, "data", "mnist.npz")
    weights_dir = os.path.join(_THIS_DIR, "weights")

    x_train, y_train, x_test, y_test = load_mnist(mnist_path)

    print("Building bit-exact FP8_152 lookup tables from fp8_152.py...")
    engine = FP8_152_Engine()
    engine.verify_encoder()
    print(f"FP8_152 LUTs built and encoder verified in {engine.build_time_s:.2f}s.")

    all_results = []
    for topo_name in ("784-40-40-10", "784-126-126-10"):
        w_path = os.path.join(weights_dir, f"huynh_{topo_name}.npz")
        if not os.path.exists(w_path):
            print(f"Weights not found at {w_path}; run huynh_dnn.py first.")
            continue
        model = HuynhDNN.load(w_path)
        res = evaluate_model(engine, model, x_test, y_test)
        all_results.append(res)

    if all_results:
        plot_path = os.path.join(_THIS_DIR, "fp8_nn_evaluation.png")
        save_comparison_plot(all_results, y_test, plot_path)
