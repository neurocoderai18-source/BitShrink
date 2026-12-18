from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .dataset import training_split
from .quantization import decode

NAVY, TEAL, ORANGE = "#142C46", "#00827C", "#C95619"
COLORS = dict(FP32=NAVY, FP16="#4879B1", INT8=TEAL, Native8="#537B42",
              INT4=ORANGE, Mixed="#704FA0", INT2="#9A4154")


def save(name):
    plt.savefig(f"figures/{name}.png", dpi=300, bbox_inches="tight", pad_inches=.22)
    plt.close()


def bars(ax, values, title, unit, digits=2):
    ax.barh(values.index, values, color=[COLORS[k] for k in values.index])
    ax.bar_label(ax.containers[0], fmt=f"%.{digits}f", padding=4)
    ax.set(title=title, xlabel=unit, xlim=(0, values.max()*1.23))
    ax.invert_yaxis()


def figures():
    plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "text.color": NAVY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlepad": 14, "figure.constrained_layout.use": True})
    table = pd.read_csv("results/benchmark_results.csv")
    rows = table[table.batch == 1].set_index("name")
    history = pd.read_csv("results/training_history.csv")
    sensitivity = pd.read_csv("results/layer_sensitivity.csv")
    saved = np.load("models/predictions.npz")
    labels = saved["classes"]
    data, fit, _ = training_split()
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    fig.suptitle("Fashion-MNIST   /   Training examples", weight="bold")
    for i, ax in enumerate(axes.flat):
        index = fit[(data.targets[fit] == i).nonzero()[0].item()]
        ax.imshow(data.data[index], cmap="gray")
        ax.set_title(labels[i], fontsize=11)
        ax.axis("off")
    save("01_dataset_samples")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        for key, color in [("train", NAVY), ("val", TEAL)]:
            ax.plot(history.epoch, history[key+"_"+metric], ".-", label=key, color=color)
        ax.set(title=metric.capitalize(), xlabel="Epoch", ylabel="Nats" if metric=="loss" else "Fraction")
        ax.legend()
    save("02_training_curves")

    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(rows))
    for offset, field, color, label in [(-.19, "file_bytes", NAVY, "File"),
                                        (.19, "weight_bytes", TEAL, "Weights only")]:
        rects = ax.barh(y+offset, rows[field]/1e6, .35, color=color, label=label)
        ax.bar_label(rects, fmt="%.3f", fontsize=9, padding=3)
    ax.set(yticks=y, yticklabels=rows.index, xlabel="MB (decimal)", xlim=(0, 2.6),
           title="Serialised size vs theoretical weight storage")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    save("03_model_size_comparison")

    for field, title, filename in [
        ("accuracy", "Test accuracy", "04_accuracy_comparison"),
        ("agreement", "Predictions matching FP32", "09_prediction_agreement")]:
        fig, ax = plt.subplots(figsize=(7, 4))
        bars(ax, rows[field], title, "Percent")
        save(filename)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, batch in zip(axes, [1, 128]):
        frame = table[table.batch == batch].set_index("name")
        bars(ax, frame.mean_ms, f"CPU   /   Batch {batch}", "Mean ms per batch", 3)
    fig.suptitle("Only Native8 uses integer kernels • INT rows and Mixed run in FP32")
    save("05_inference_latency")

    fig, ax = plt.subplots(figsize=(8, 4))
    for name, row in rows.iterrows():
        ax.scatter(row.ratio, row.accuracy, s=220 if name=="INT8" else 70, color=COLORS[name], label=name)
    ax.set(title="Accuracy retained as files shrink", ylabel="Test accuracy (%)",
           xlabel="FP32 file size / model file size (×)")
    ax.margins(.1, .2)
    if "Native8" in rows.index and rows.loc["Native8","accuracy"] == rows.loc["INT8","accuracy"]:
        ax.annotate("INT8 and Native8 coincide", (rows.loc["INT8","ratio"], rows.loc["INT8","accuracy"]),
                    xytext=(1, 65), arrowprops=dict(arrowstyle="-", color=NAVY), fontsize=10)
    ax.legend(bbox_to_anchor=(1, 1))
    save("06_compression_vs_accuracy")

    original = decode("models/FP32.pt")[0].weight.detach().numpy().flatten()
    rebuilt = decode("models/INT4.pt")[0].weight.detach().numpy().flatten()
    scale = torch.load("models/INT4.pt", weights_only=True)[0][3]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, values, title, bins in zip(axes, [original, np.rint(rebuilt/scale), rebuilt],
            ["FP32 weights", "INT4 codes", "Reconstructed weights"], [80, np.arange(-7.5, 8), 80]):
        ax.hist(values, bins=bins, color=TEAL)
        ax.set(title=title, xlabel="Value", ylabel="Count")
    fig.suptitle("First linear layer")
    save("07_weight_distribution")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ["INT8", "INT4"]):
        restored = decode(f"models/{name}.pt")[0].weight.detach().numpy().flatten()
        ax.hist(original-restored, bins=50, color=COLORS[name])
        ax.set(title=name+"   /   First layer", xlabel="Original − reconstructed", ylabel="Count")
        ax.tick_params(axis="x", labelrotation=25)
    save("08_quantization_error")

    fig, ax = plt.subplots(figsize=(8, 4))
    for start, offset, key in [(0, -.18, "INT8"), (4, .18, "INT4")]:
        rects = ax.bar(np.arange(4)+offset, sensitivity.drop_pp[start:start+4], .35,
                       color=COLORS[key], label=key)
        ax.bar_label(rects, fmt="%.2f", padding=3)
    ax.axhline(0, color=NAVY, lw=.7)
    ax.set(xticks=range(4), xticklabels=["First", "Second", "Output", "All"],
           title="Which layer is most sensitive?", ylabel="Validation accuracy drop (pp)")
    ax.margins(y=.25)
    ax.legend()
    save("10_layer_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    subset = rows.loc[["INT8", "Mixed", "INT4"]]
    bars(axes[0], subset.file_bytes/1000, "File size", "kB")
    bars(axes[1], subset.accuracy, "Test accuracy", "Percent")
    fig.suptitle("Mixed layer widths   /   "+rows.loc["Mixed", "bits"]+" bits")
    save("11_mixed_precision_comparison")

    fig, axes = plt.subplots(2, 4, figsize=(11, 6))
    same = saved["FP32"] == saved["INT4"]
    examples = np.r_[np.flatnonzero(same)[:4], np.flatnonzero(~same)[:4]]
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, examples):
        ax.imshow(saved["images"][index], cmap="gray")
        lines = ["True · "+labels[saved["truth"][index]]]
        for key in ("FP32", "INT4"):
            lines.append(f"{key}  {labels[saved[key][index]]}  {saved[key+'_confidence'][index]:.1%}")
        ax.set_title("\n".join(lines), fontsize=10, color=TEAL if same[index] else ORANGE)
    save("12_prediction_examples")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, name in zip(axes, ["FP32", "INT4"]):
        matrix = saved[name+"_matrix"]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1000)
        ax.set(xticks=range(10), yticks=range(10), yticklabels=labels, title=name,
               xlabel="Predicted class", ylabel="Actual class")
        ax.set_xticklabels(labels, rotation=60, ha="right")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                    color="white" if value>500 else NAVY)
    save("13_confusion_matrices")
    summary(rows)


def summary(rows):
    base, result = rows.loc["FP32"], rows.loc["INT8"]
    fig = plt.figure(figsize=(8, 5), facecolor=NAVY)
    fig.text(.06, .84, "BitShrink", color="white", fontsize=30, weight="bold")
    fig.text(.06, .75, "FASHION-MNIST     /     INT8 STORAGE     /     FP32 EXECUTION", color="#78DFD1")
    metrics = [
        ("File size (MB)", f"{base.file_bytes/1e6:.3f} → {result.file_bytes/1e6:.3f}"),
        ("Compression", f"{result.ratio:.2f}×"),
        ("Test accuracy", f"{base.accuracy:.2f}% → {result.accuracy:.2f}%"),
        ("Accuracy change", f"{-result.drop_pp:+.2f} pp"),
        ("Prediction agreement", f"{result.agreement:.2f}%"),
        ("CPU speed ratio • batch 1", f"{result.speedup:.2f}×")]
    for i, (label, value) in enumerate(metrics):
        x, y = .06+.5*(i%2), .61-.19*(i//2)
        fig.text(x, y, label, color="#BDD0E2", fontsize=12)
        fig.text(x, y-.09, value, color="white", fontsize=20, weight="bold")
    fig.text(.06, .035, "Reconstruction restores FP32 memory use before inference.", color="#78DFD1")
    save("14_executive_summary")
    lines = ["# BitShrink · test results", "", "Mean latency on one CPU thread.", ""]
    for name, row in rows.iterrows():
        lines.append(f"- {name} ({row.execution}) · {row.accuracy:.2f}% accuracy, "
                     f"{row.ratio:.2f}× compression, {row.mean_ms:.4f} ms at batch 1.")
    Path("results/experiment_summary.md").write_text("\n".join(lines), encoding="utf-8")

