from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .tables import CASES, LABELS, ROOT, combined, comparisons, pareto, read

DEST = Path("figures/v2")
NAVY, TEAL, ORANGE, BLUE = "#112D45", "#00796D", "#B44617", "#3968AD"
PALETTE = [NAVY, TEAL, ORANGE, BLUE]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(DEST/f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def panels(title, ylabel, xlabel):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    fig.suptitle(title, weight="bold", fontsize=16)
    fig.supylabel(ylabel)
    fig.supxlabel(xlabel)
    for ax, label in zip(axes.flat, LABELS):
        ax.set_title(label)
    return fig, axes.flat


def bars(table, names, labels, title, filename):
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    width = .76/len(names)
    x = np.arange(4)
    for j, (key, label) in enumerate(zip(names, labels)):
        values = table[key].to_numpy()
        rects = ax.bar(x+(j-(len(names)-1)/2)*width, values, width, color=PALETTE[j], label=label)
        ax.bar_label(rects, fmt="%.3f" if filename == "02_training" else "%.2f", fontsize=9, padding=3)
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Test accuracy change (pp)", title=title)
    ax.axhline(0, color=NAVY, lw=.8)
    ax.margins(y=.25)
    ax.legend(ncols=len(names), loc="upper center", bbox_to_anchor=(.5, -.1))
    save(fig, filename)


def figures():
    DEST.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.titlepad": 13,
                         "text.color": NAVY, "axes.labelcolor": NAVY, "axes.spines.right": False,
                         "axes.spines.top": False, "pdf.fonttype": 42})
    pairs = comparisons()
    pairs.to_csv(ROOT/"comparisons.csv", index=False)
    summary = combined("summary")
    changes = summary.pivot(index="case", columns="variant", values="change").loc[CASES]
    bars(changes, ["tensor4", "channel4"], ["One scale per layer", "One per output channel"],
         "INT4 accuracy relative to each model’s FP32 baseline", "01_channels")
    bars(changes, ["tensor4", "control4", "qat4"], ["PTQ", "Tuned FP32 then PTQ", "QAT"],
         "INT4 after three extra training epochs versus original PTQ", "02_training")
    bars(changes, ["layer1", "layer2", "layer3", "layer4"], ["First", "Second", "Third", "Fourth (CNN only)"],
         "Isolated INT4 effects by layer in forward order", "04_sensitivity")
    bars(changes, ["tensor4", "output8", "ends8"], ["INT4", "INT8 output", "INT8 first and last"],
         "Does protecting the output transfer across datasets?", "05_transfer")

    fig, axes = panels("Fine-tuning from the same checkpoint", "Mean validation accuracy (%)", "Extra epochs")
    for case, ax in zip(CASES, axes):
        history = read(case, "training")
        initial = read(case, "test").groupby("variant").validation.mean()
        for mode, start, color in zip(["control", "qat4", "qat8"], ["FP32", "tensor4", "tensor8"], PALETTE):
            curve = history[history["mode"] == mode].groupby("epoch").validation.mean()
            ax.plot(range(4), [initial[start], *curve], "o-", color=color, label=mode)
        ax.set_xticks(range(4))
        ax.legend(fontsize=8, ncols=3, loc="lower right")
        ax.margins(y=.3)
    save(fig, "03_epochs")

    fig, axes = panels("Greedy bit widths by validation loss allowance", "Allowed loss (pp)", "Layer in forward order")
    for case, ax in zip(CASES, axes):
        rows = read(case, "search").query("method == 'greedy'")
        n = 4 if case.endswith("cnn") else 3
        matrix = np.full((5, n), np.nan)
        for i, value in enumerate(rows.widths):
            if isinstance(value, str):
                matrix[i] = list(map(int, value.split("/")))
        ax.imshow(np.log2(matrix), cmap="GnBu", vmin=1, vmax=5, aspect="auto")
        for (i, j), b in np.ndenumerate(matrix):
            ax.text(j, i, "—" if np.isnan(b) else str(int(b)), ha="center", va="center",
                    color="white" if b >= 16 else NAVY)
        ax.set(xticks=range(n), xticklabels=range(1,n+1), yticks=range(5), yticklabels=rows.loss)
    save(fig, "06_widths")

    fig, axes = panels("Smallest validation-feasible archive", "File size (decimal kB)", "Allowed loss (pp)")
    for case, ax in zip(CASES, axes):
        search = read(case, "search")
        for method, marker, color in [("greedy", "o-", ORANGE), ("exact", "x--", NAVY)]:
            s = search[search.method == method]
            ax.plot(s.loss, s.file_bytes/1000, marker, label=method, color=color)
        ax.legend(fontsize=8)
    save(fig, "07_allocation")

    fig, axes = panels("Search time and cost of missed reductions", "Excess kB over optimum", "Greedy search time (s)")
    for case, ax in zip(CASES, axes):
        s = read(case, "all_searches").query("method == 'greedy'")
        ax.scatter(s.seconds, s.gap_bytes/1000, s=40, c=s.loss, cmap="viridis", vmin=0, vmax=2, alpha=.85)
        ax.axhline(0, ls=":", color=NAVY)
        ax.set_title(f"{LABELS[CASES.index(case)]}   /   {s.gap_bytes.eq(0).sum()} of 25 optimal")
    fig.colorbar(axes[0].collections[0], ax=fig.axes[:4], label="Allowed loss (pp)")
    save(fig, "08_cost")

    fig, axes = panels("CPU inference speed relative to PyTorch FP32", "Speed ratio (×)", "Batch size")
    for case, ax in zip(CASES, axes):
        table = read(case, "runtime")
        for engine, color in zip(["Torch8", "ORT", "ORT8"], [ORANGE, BLUE, TEAL]):
            rows = table[table.engine == engine]
            ax.plot(rows.batch, rows.speedup, ".-", label=engine, color=color)
        ax.axhline(1, color=NAVY, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1,8,32,64,128,256], [1,8,32,64,128,256])
        ax.legend(fontsize=8, ncols=3, loc="upper left")
        ax.set_ylim(0, ax.get_ylim()[1]*1.35)
    save(fig, "09_backends")

    fig, axes = panels("Sampled resident memory above the post-load baseline",
                       "Additional RSS (MiB)", "Batch 128   /   Three fresh CPU processes per engine")
    for case, ax in zip(CASES, axes):
        memory = read(case, "memory")
        for i, engine in enumerate(["Torch", "Torch8", "ORT", "ORT8"]):
            values = memory[memory.engine == engine].inference_delta/2**20
            ax.scatter([i-.08, i, i+.08], values, color=PALETTE[i], s=24)
        ax.set_xticks(range(4), ["Torch", "Torch8", "ORT", "ORT8"])
        ax.set_ylim(bottom=0)
    save(fig, "10_memory")

    fig, axes = panels("Validation trade-offs across all width assignments", "Accuracy (%)", "File size (decimal kB)")
    for case, ax in zip(CASES, axes):
        grid = read(case, "grid")
        best = pareto(grid)
        ax.scatter(grid.file_bytes/1000, grid.validation, s=13, color="#B1C3D2")
        ax.plot(best.file_bytes/1000, best.validation, "o-", color=TEAL, ms=4)
        ax.axvline(read(case, "search").budget.iloc[0]/1000, color=ORANGE, ls="--")
    save(fig, "11_frontier")

    fig, axes = panels("Paired test accuracy changes with 95% t intervals", "Change (pp)", "Representation versus FP32")
    for case, ax in zip(CASES, axes):
        rows = summary[summary.case == case].set_index("variant").loc[["tensor8","tensor4","channel4","qat4","qat8"]]
        ax.axhline(0, color=NAVY, ls=":")
        ax.errorbar(rows.index, rows.change, yerr=rows.high-rows.change, fmt="o", color=TEAL, capsize=5)
    save(fig, "12_intervals")

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    subset = pairs[(pairs.candidate == "qat4") & (pairs.reference == "control4")]
    ax.axvline(0, color=NAVY, lw=1)
    ax.errorbar(subset["mean"], LABELS, xerr=subset.high-subset["mean"], fmt="o", ms=9, color=TEAL, capsize=6)
    for j, row in enumerate(subset.itertuples()):
        ax.annotate(f"{row.mean:+.2f} pp", (row.mean, j), xytext=(0, 13),
                    ha="center", textcoords="offset points", weight="bold")
    ax.set(title="BitShrink   /   What did INT4-aware training add?",
           xlabel="QAT minus equally fine-tuned FP32 followed by INT4 PTQ (percentage points)")
    ax.margins(x=.18, y=.25)
    ax.invert_yaxis()
    fig.supxlabel("Five paired seeds per model   /   95% t intervals   /   Reconstructed weights", fontsize=10)
    save(fig, "13_summary")
