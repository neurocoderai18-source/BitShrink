from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from src.quantization import limit, quantize_weights, dequantize_weights

st.set_page_config(page_title="BitShrink", layout="wide")
st.title("BitShrink — Neural Network Compression Lab")
if not Path("models/predictions.npz").exists():
    st.info("Run python main.py first to generate predictions.")
    st.stop()

table = pd.read_csv("results/benchmark_results.csv")
rows = table[table.batch == 1].set_index("name")
saved = np.load("models/predictions.npz")
name = st.selectbox("Compare FP32 with", rows.index[1:])
st.write(f"Layer widths in bits · {rows.loc[name, 'bits']}")
st.caption(f"{rows.loc[name, 'execution']} • Reconstructed integer models simulate low precision. "
           "Predictions come from the saved batch-128 test run.")
changed = saved[name] != saved["FP32"]
choices = np.arange(len(changed))
if st.checkbox("Only disagreements", disabled=not changed.any()) and changed.any():
    choices = choices[changed]
index = st.selectbox("Test image", choices)
classes = saved["classes"]
left, middle, right = st.columns(3)
left.image(saved["images"][index], width=170, caption="Actual · " + classes[saved["truth"][index]])
for panel, key in [(middle, "FP32"), (right, name)]:
    panel.metric(key, classes[saved[key][index]])
    panel.write(f"Confidence {saved[key+'_confidence'][index]:.2%}")
st.write("Prediction changed" if changed[index] else "Same prediction")
st.subheader("Measured CPU performance")
st.dataframe(table[table.name.isin(["FP32", name])][
    ["name", "batch", "file_bytes", "accuracy", "mean_ms", "p95_ms", "images_s", "speedup", "mae", "mse"]
], hide_index=True)
st.caption("Accuracy (%) uses batch 128 on every row. Speedup divides FP32 time by model time. "
           "File bytes measure portable archives. MAE and MSE measure weight reconstruction error.")
if name == "Native8":
    st.write(f"Separate PyTorch dynamic state dictionary · {rows.loc[name, 'native_state_bytes']:,.0f} bytes")
    st.dataframe(pd.read_csv("results/native_batches.csv"), hide_index=True)
with st.expander("Validation search across eight precision assignments"):
    st.dataframe(pd.read_csv("results/grid.csv")[["bits", "file_bytes", "accuracy", "drop_pp", "pareto"]],
                 hide_index=True)
    st.dataframe(pd.read_csv("results/choices.csv"), hide_index=True)

st.subheader("Try symmetric quantisation")
bits = st.radio("Bits", [2, 4, 8], horizontal=True)
bound = st.selectbox("Maximum absolute weight", [1., .5, 2.])
value = st.slider("Weight", -bound, bound, .13, .01)
codes, scale = quantize_weights(torch.tensor([value, bound]), bits)
result = dequantize_weights(codes, scale)[0].item()
st.write(f"Scale {scale:.6f} · Code {codes[0].item()} · Reconstructed {result:.6f} · "
         f"Absolute error {abs(result-value):.6f} · {2*limit(bits)+1} levels")
plot = st.selectbox("Explore figures", sorted(Path("figures").glob("*.png")), format_func=lambda p: p.stem)
if plot:
    st.image(str(plot))

