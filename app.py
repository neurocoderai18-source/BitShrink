"""Read-only research dashboard. Training and benchmarking are separate commands."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from v2.tables import CASES, LABELS, ROOT, read, combined, pareto

st.set_page_config(page_title="BitShrink | Research lab", page_icon="◩", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"] {background:#112d45}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] h2 {color:white}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#112d45}
.block-container {max-width:1320px;padding:3.3rem 3rem}
[data-testid="stMetricValue"] {color:#00796d;font-weight:650}
h1,h2,h3 {color:#112d45;letter-spacing:-.03em}
@media (prefers-color-scheme:dark) {
    .stMain h1,.stMain h2,.stMain h3 {color:inherit}
    [data-testid="stMetricValue"] {color:#269d91}
}
</style>""", unsafe_allow_html=True)
pages = ["Executive overview", "Model comparison", "Quantisation maths", "Layer sensitivity",
         "Precision optimiser", "Pareto frontier", "Batch crossover", "Architectures",
         "Memory profiling", "Prediction explorer"]
with st.sidebar:
    st.header("◩  BitShrink")
    st.caption("V2   /   ML systems research")
    page = st.radio("Research views", pages, label_visibility="collapsed")
    st.divider()
    st.caption("Local measurements · 5 training seeds")
required = ["summary.csv", "test.csv", "grid.csv", "runtime.csv", "memory.csv",
            "search.csv", "all_searches.csv", "predictions.npz"]
if not all((ROOT/c/file).exists() for c in CASES for file in required):
    st.info("Run python research.py full to create missing research tables.")
    st.stop()

title, picker = st.columns([3, 1])
title.title(page)
label = picker.selectbox("Experiment", LABELS, label_visibility="collapsed")
case = CASES[LABELS.index(label)]
summary = read(case, "summary").set_index("variant")
test = read(case, "test")
grid = read(case, "grid")
runtime = read(case, "runtime")
plots = Path("figures/v2")
name_map = {"tensor4":"INT4 · tensor", "tensor8":"INT8 · tensor", "channel4":"INT4 · channel",
            "channel8":"INT8 · channel", "control":"FP32 tuned", "control4":"Tuned then INT4",
            "control8":"Tuned then INT8", "qat4":"INT4 QAT", "qat8":"INT8 QAT",
            "ends8":"INT8 ends", "output8":"INT8 output"}


def chart(filename):
    path = plots/(filename+".png")
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info("Run python research.py plots to regenerate this chart.")


def pretty(table):
    st.dataframe(table.round(4), hide_index=True, width="stretch")


if page == pages[0]:
    st.caption(f"{label}   /   Mean test accuracy across five training seeds. CPU timings use seed 42.")
    a, b, c, d = st.columns(4)
    a.metric("FP32 accuracy", f"{summary.loc['FP32','mean']:.2f}%")
    b.metric("INT4 file compression", f"{summary.loc['tensor4','ratio']:.2f}×")
    c.metric("INT4 QAT accuracy", f"{summary.loc['qat4','mean']:.2f}%")
    gain = summary.loc["qat4","mean"] - summary.loc["control4","mean"]
    d.metric("QAT vs tuned PTQ", f"{gain:+.2f} pp")
    st.divider()
    left, right = st.columns([2, 1], gap="large")
    with left:
        chart("13_summary")
    with right:
        st.subheader("How to read the results")
        st.write("Both training paths get three extra epochs. Only QAT rounds weights during training.")
        st.write("The chart compares the same training seeds. A positive change favours QAT. The bars show uncertainty across those runs.")
        st.caption("INT4 files pack two codes per byte. Inference reconstructs FP32 weights.")
        st.link_button("Read the technical report", "https://github.com/neurocoderai18-source/BitShrink/blob/main/docs/research_report.md")
    st.subheader("Deployment at batch 128")
    pretty(runtime.query("batch == 128")[["engine","accuracy","mean_ms","p95_ms","images_s","file_bytes"]])
elif page == pages[1]:
    st.write("Changes and 95% intervals use each seed’s FP32 baseline. File sizes include metadata.")
    rows = summary.reset_index()
    rows.variant = rows.variant.replace(name_map)
    pretty(rows)
    st.download_button("Download paired results", test.to_csv(index=False), f"{case}.csv")
    chart("03_epochs")
elif page == pages[2]:
    st.latex(r"m=2^{b-1}-1,\quad s=\max |W|/m,\quad q=\mathrm{clip}(\mathrm{round}(w/s),-m,m)")
    bits = st.radio("Bits", [2, 4, 8], horizontal=True, index=1)
    bound = st.selectbox("Maximum absolute weight", [.5, 1., 2.], index=1)
    value = st.slider("Weight", -bound, bound, .13, .01)
    m = 2**(bits-1)-1
    step = bound/m
    code = int(np.clip(np.rint(value/step), -m, m))
    for col, (key, number) in zip(st.columns(5), [("Scale",step), ("Code",code),
            ("Reconstructed",code*step), ("Absolute error",abs(value-code*step)), ("Levels",2*m+1)]):
        col.metric(key, f"{number:.5g}")
    st.write("One output-channel scale per filter or dense neuron narrows the grid when rows have different ranges.")
    chart("01_channels")
elif page == pages[3]:
    st.write("Only one weight matrix changes to INT4 at a time. Other layers stay at FP32.")
    rows = summary[summary.index.str.startswith("layer")].reset_index()
    rows["kind"] = ["Convolution","Convolution","Dense","Output"] if len(rows)==4 else ["Dense","Dense","Output"]
    pretty(rows[["variant","kind","change","low","high","ratio","agreement"]])
    chart("05_transfer")
elif page in pages[4:6]:
    st.caption("Seed 42 · 5,000 validation images · FP16 describes storage · All candidates run in FP32")
    if page == pages[4]:
        from v2.allocator import greedy, feasible
        full = int(grid.file_bytes.max())
        budget = st.slider("Maximum file size in bytes", 0, full, full//2)
        loss = st.slider("Maximum validation loss (percentage points)", 0., 5., .5, .05)
        widths = st.multiselect("Allowed bit widths", [4, 8, 16, 32], default=[4, 8, 16, 32])
        choices = {tuple(map(int,r["widths"].split("/"))): r for r in grid.to_dict("records")}
        options = {k:r for k,r in choices.items() if set(k).issubset(widths)}
        if not options:
            st.warning("Select at least one precision.")
            st.stop()
        seen = set()

        def lookup(key):
            seen.add(key)
            return options[key]

        fast = greedy(len(next(iter(options))), lookup, loss, budget, widths)
        exact = feasible(options.values(), loss, budget)
        for col, method, row, count in zip(st.columns(2), ["Greedy", "Exhaustive"], [fast, exact],
                                           [len(seen),len(options)]):
            col.subheader(method)
            col.caption(f"{count} distinct validation configurations consulted")
            if row is None:
                col.warning("No feasible result found by this method.")
            else:
                col.metric("Bits by layer", row["widths"])
                col.write(f"**{row['validation']:.2f}%** validation accuracy · {row['drop_pp']:+.2f} pp loss")
                col.write(f"{row['file_bytes']:,} bytes · {full/row['file_bytes']:.2f}× compression")
                col.caption(f"Tensor payload including scales · {row['estimated_bytes']:,} bytes")
        st.caption("The controls query measured candidates. The default runs below timed each greedy search separately. One exhaustive grid answered all five loss limits, so its time repeats in the table.")
        runs = combined("all_searches")
        greedy_runs = runs[runs.method == "greedy"]
        grids = runs[runs.method == "exact"].drop_duplicates(["case", "seed"])
        st.write(f"Across all models and seeds, greedy matched the smallest file in "
                 f"{greedy_runs.gap_bytes.eq(0).sum()} of {len(greedy_runs)} decisions. "
                 f"Reusing the exhaustive grids took {grids.seconds.sum():.2f} s in total. "
                 f"The individual greedy queries took {greedy_runs.seconds.sum():.2f} s combined.")
        pretty(read(case, "search"))
    else:
        st.write("Each frontier point improves validation accuracy over all smaller files. The dashed line marks the default 50% budget.")
        chart("11_frontier")
        pretty(pareto(grid))
elif page == pages[6]:
    st.write("Torch8 uses dynamic INT8 linear layers. CNN convolutions stay floating point. ORT8 uses calibrated quantisation.")
    batch = st.select_slider("Batch size", [1, 8, 32, 64, 128, 256], value=128)
    pretty(runtime[runtime.batch == batch][["engine","mean_ms","median_ms","p95_ms","images_s","speedup","load_ms","conversion_ms"]])
    chart("09_backends")
    with st.expander("V1 · Fashion MLP crossover probe"):
        st.image("figures/15_batch_speedup.png")
elif page == pages[7]:
    group = combined("summary")
    st.write("Mean accuracy (%) across five seeds. Compare precision changes within each task.")
    st.dataframe(group.pivot(index="case", columns="variant", values="mean")[["FP32","tensor4","channel4","qat4","qat8"]])
    chart("12_intervals")
elif page == pages[8]:
    st.write("Fresh processes, three runs per backend. Values are bytes. RSS includes the runtime and allocator.")
    pretty(read(case, "memory"))
    chart("10_memory")
else:
    saved = np.load(ROOT/case/"predictions.npz")
    name = st.selectbox("Compare FP32 with", [k for k in summary.index if k!="FP32"], index=1)
    changed = saved[name] != saved["FP32"]
    only = st.checkbox("Only disagreements", disabled=not changed.any())
    choices = np.flatnonzero(changed) if only and changed.any() else np.arange(len(changed))
    idx = st.selectbox("Test image index", choices)
    a, b, c = st.columns(3)
    a.metric("True class", saved["classes"][saved["truth"][idx]])
    for col, key in [(b,"FP32"),(c,name)]:
        col.metric(key, saved["classes"][saved[key][idx]])
        col.write(f"Confidence {saved[key+'_confidence'][idx]:.2%}")
    st.write("Prediction changed" if changed[idx] else "Same prediction")
    st.caption("Predictions are included. Viewing source pixels requires the local dataset.")
    if st.toggle("Show image from dataset (downloads if missing)"):
        from v2.core import data
        images, _, _ = data(case, False)
        st.image(images[idx].permute(1,2,0).squeeze().numpy(), width=220)

