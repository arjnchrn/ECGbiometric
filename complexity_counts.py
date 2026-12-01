"""End-to-end operation counts and cycle model for the ECG feature extractor.

Counts one 200-sample beat through the feature extractor
(Conv1D x3 + MaxPool x3 + Dense 128); the training-only softmax layer is excluded.

Counting rules (paper, Section IV-C):
  - a MAC over K inputs = K products + K additions (K-1 accumulations + bias)
  - power-of-two order n: n shifts + n additions per product
    (n-1 to combine partial products, 1 accumulation; negative weight -> subtraction)
  - binary (conv3 only, per-filter scale): conv3 products -> add/sub,
    + one scaling multiplication per conv3 output
  - ReLU and max-pool: one comparison per output element
Cycle model: multiplication = 3 cycles, everything else = 1 cycle.

Usage:  python complexity_counts.py      (writes the three figure PNGs)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MULT_CYCLES = 3
INPUT_LEN, KERNEL, POOL = 200, 5, 2
CONV_FILTERS = [32, 64, 64]
DENSE_UNITS = 128


def architecture():
    """Per-layer MACs, ReLU and pool comparisons, output sizes."""
    layers, L, C = [], INPUT_LEN, 1
    relu = pool = 0
    for F in CONV_FILTERS:
        out = L - KERNEL + 1
        layers.append({"name": f"conv{len(layers)+1}", "macs": out * F * KERNEL * C, "outputs": out * F})
        relu += out * F
        L = out // POOL
        pool += L * F
        C = F
    flat = L * C
    layers.append({"name": "dense", "macs": flat * DENSE_UNITS, "outputs": DENSE_UNITS})
    relu += DENSE_UNITS
    return layers, relu, pool


def count(variant):
    layers, relu, pool = architecture()
    M = sum(l["macs"] for l in layers)
    ops = {"multiplication": 0, "addition": 0, "bit_shift": 0, "comparison": relu + pool}
    if variant == "original":
        ops["multiplication"] = M
        ops["addition"] = M
    elif variant == "binary":
        conv3 = layers[2]
        ops["multiplication"] = (M - conv3["macs"]) + conv3["outputs"]  # other layers + scaling
        ops["addition"] = M
    elif variant.startswith("approx_n"):
        n = int(variant[-1])
        ops["bit_shift"] = n * M
        ops["addition"] = n * M
    return ops


def cycles(ops):
    return (MULT_CYCLES * ops["multiplication"] + ops["addition"]
            + ops["bit_shift"] + ops["comparison"])


VARIANTS = ["original", "binary", "approx_n1", "approx_n2", "approx_n3"]
LABELS = ["Original", "Binary\n(conv3)", "Approx.\nn=1", "Approx.\nn=2", "Approx.\nn=3"]
OPS = ["multiplication", "addition", "bit_shift", "comparison"]
OP_LABELS = ["Multiplication", "Addition/Subtraction", "Bit shift", "Comparison (ReLU/pool)"]
# one fixed colour per operation type, shared by every figure
COLORS = {"multiplication": "#C44E52", "addition": "#4C72B0",
          "bit_shift": "#55A868", "comparison": "#8C8C8C"}


def main():
    data = {v: count(v) for v in VARIANTS}
    x = np.arange(len(VARIANTS))

    # Fig. 2: raw operation counts
    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.2
    for i, op in enumerate(OPS):
        ax.bar(x + (i - 1.5) * w, [data[v][op] / 1e6 for v in VARIANTS], w,
               color=COLORS[op], label=OP_LABELS[i])
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Operations per beat (millions)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("plot_operations_comparison.png", dpi=300)

    # Fig. 3: cycle-weighted breakdown (stacked)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    bottom = np.zeros(len(VARIANTS))
    for i, op in enumerate(OPS):
        weight = MULT_CYCLES if op == "multiplication" else 1
        vals = np.array([data[v][op] * weight / 1e6 for v in VARIANTS])
        ax.bar(x, vals, 0.55, bottom=bottom, color=COLORS[op], label=OP_LABELS[i])
        bottom += vals
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("CPU cycles per beat (millions)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("complexity_plot.png", dpi=300)

    # Fig. 4: total cycles, with change vs. original
    tot = [cycles(data[v]) for v in VARIANTS]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(x, [t / 1e6 for t in tot], 0.55, color="#4C72B0")
    ax.axhline(tot[0] / 1e6, color="#333333", lw=0.8, ls="--")
    for b, t in zip(bars, tot):
        d = (t - tot[0]) / tot[0] * 100
        lab = f"{t/1e6:.2f}M" + ("" if t == tot[0] and b is bars[0] else f"\n({d:+.1f}%)")
        ax.text(b.get_x() + b.get_width() / 2, t / 1e6, lab, ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Total CPU cycles per beat (millions)")
    ax.set_ylim(0, max(tot) / 1e6 * 1.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("cpu_cycles_comparison.png", dpi=300)

    for v in VARIANTS:
        print(f"{v:10s} {data[v]}  cycles={cycles(data[v]):,}")
    print("matching: 640 cycles per enrolled user (128-D, squared Euclidean)")


if __name__ == "__main__":
    main()
