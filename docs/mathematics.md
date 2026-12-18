# From pixels to packed bytes

A batch $X$ has shape $B\times784$. Each linear map returns $XW^\top+b$ with one bias per output. ReLU keeps $\max(0,z)$ between maps. Cross entropy for label $y$ is $\log\sum_j e^{z_j}-z_y$. The final scores are logits. Softmax converts them to probabilities for reporting confidence.

## One scale per weight matrix

$$m=2^{b-1}-1,\quad s=\max |W|/m,\quad Q=\mathrm{clip}(\mathrm{round}(W/s),-m,m),\quad \hat W=sQ.$$

Use $s=1$ when every weight is zero. Nearest rounding uses ties to even. Inside the calibrated interval the absolute error is bounded by half a step, up to floating point error. For a maximum magnitude of 0.7 and four bits the step is 0.1. A weight of −0.26 becomes −3 and reconstructs to −0.30.

The symmetric grid has 255, 15 or 3 usable levels. INT8 stores signed bytes directly. At lower widths add $m$ to each code and place consecutive fields from least to most significant bits. For four bits, −3 and 2 become 4 and 9, so the byte is $4+16(9)=148$. Mask and shift, remove trailing padding using the saved shape, then subtract $m$. The unused top field value never appears as data.

## What gets counted

- Ideal weight bytes are $\sum_l n_l b_l/8$ for weight count $n_l$. The actual file includes biases, scales, shapes, bit widths, byte alignment and PyTorch archive overhead.
- For FP32 file length $F$ and candidate length $C$, compression is $F/C$ and reduction is $100(F-C)/F$ percent.
- MAE averages $|W-\hat W|$ and MSE averages $(W-\hat W)^2$ across all weight entries. Biases are excluded. A large layer contributes more entries.
- Accuracy is the percentage correct. Drop is baseline accuracy minus candidate accuracy in percentage points. Agreement counts equal predictions divided by example count times 100. Confidence averages the largest softmax probability.
- Matrix rows are ground truth. For each class divide the diagonal by column total for precision and row total for recall. Average each across ten classes. Macro F1 averages the individual $2PR/(P+R)$ scores. Undefined ratios contribute zero.
- Mean time ratio is FP32 time divided by candidate time at the same batch size. Throughput is batch size divided by mean seconds per batch.

