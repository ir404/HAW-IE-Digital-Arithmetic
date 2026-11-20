"""
Visualises all finite representable values of the FP8 [1,5,2] format.
"""

import matplotlib.pyplot as plt
from fp8_152 import FP8_152


def collect_finite_values() -> list[float]:
    """Sweeps all 256 8-bit patterns and returns sorted unique finite floats."""
    unique_vals = set()
    for bits in range(256):
        fp8 = FP8_152.from_bits(bits)
        if fp8.is_inf() or fp8.is_nan():
            continue
        # Collapse -0.0 and +0.0 into a single 0.0 marker for plotting
        unique_vals.add(0.0 if fp8.is_zero() else fp8.to_float())
    return sorted(unique_vals)


def plot_fp8_distribution(zoom_limit: float = 8.0) -> None:
    """Plots zoomed density, full symlog dynamic range, and the quantisation staircase."""
    finite_vals = collect_finite_values()
    zoom_vals = [v for v in finite_vals if -zoom_limit <= v <= zoom_limit]
    min_normal = 2.0 ** (1 - FP8_152.BIAS)  # 2^-14

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), constrained_layout=True)
    fig.suptitle(
        "FP8 [1,5,2] Representable Values (Bias = 15, Flush-to-Zero)",
        fontsize=13,
        fontweight="bold",
    )

    # 1. Zoomed linear number line showing 4 evenly spaced steps per binade
    ax1 = axes[0]
    ax1.eventplot(
        zoom_vals,
        orientation="horizontal",
        lineoffsets=0,
        linelengths=0.6,
        linewidths=1.3,
        colors="#1f77b4",
    )
    ax1.axvline(0.0, color="crimson", linestyle="--", linewidth=1, label="Zero (0.0)")
    ax1.set_xlim(-zoom_limit, zoom_limit)
    ax1.set_yticks([])
    ax1.set_xlabel("Decimal Value")
    ax1.set_title(
        f"1. Number Line Density in [-{zoom_limit:g}, {zoom_limit:g}] "
        "(4 steps per power-of-two binade)"
    )
    ax1.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # 2. Full finite dynamic range on a symmetric logarithmic scale
    ax2 = axes[1]
    ax2.eventplot(
        finite_vals,
        orientation="horizontal",
        lineoffsets=0,
        linelengths=0.6,
        linewidths=1.1,
        colors="#2ca02c",
    )
    ax2.axvspan(
        -min_normal,
        min_normal,
        color="gold",
        alpha=0.35,
        label=rf"FTZ Gap ($\pm 2^{{-14}} \approx \pm {min_normal:.2e}$)",
    )
    ax2.set_xscale("symlog", linthresh=1e-4, linscale=0.5)
    ax2.set_xlim(-80000, 80000)
    ax2.set_yticks([])
    ax2.set_xlabel("Decimal Value (Symmetric Log Scale)")
    ax2.set_title(
        rf"2. Full Finite Dynamic Range ({len(finite_vals)} Unique Values: "
        r"$\pm 2^{-14}$ to $\pm 57,344$)"
    )
    ax2.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right")

    # 3. Quantisation transfer curve comparing continuous input vs FP8 output
    ax3 = axes[2]
    steps = 2000
    xs = [-zoom_limit + i * (2.0 * zoom_limit / steps) for i in range(steps + 1)]
    ys = [FP8_152.from_float(x).to_float() for x in xs]

    ax3.plot(xs, xs, color="grey", linestyle="--", linewidth=1, label="Ideal (y = x)")
    ax3.plot(xs, ys, color="#d62728", linewidth=1.6, label="FP8 Quantised")
    ax3.set_xlim(-zoom_limit, zoom_limit)
    ax3.set_ylim(-zoom_limit, zoom_limit)
    ax3.set_xlabel("Input Decimal Value (x)")
    ax3.set_ylabel("Represented FP8 Value")
    ax3.set_title(f"3. Quantisation Staircase on [-{zoom_limit:g}, {zoom_limit:g}]")
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper left")

    plt.show()


if __name__ == "__main__":
    plot_fp8_distribution(zoom_limit=8.0)