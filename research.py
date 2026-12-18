"""Command line entry point for V2. Run from the repository root."""
import argparse
import torch

from v2.core import CASES, SEEDS, ROOT, OUT, data, split, restore
from v2.training import train_case
from v2.evaluate import evaluate, stability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["demo", "baseline", "train", "score", "allocate",
                                          "benchmark", "memory", "stability", "verify", "plots", "full"])
    parser.add_argument("--case", choices=CASES, help="Default is all four cases")
    parser.add_argument("--fresh", action="store_true", help="Retrain instead of reusing checkpoints")
    parser.add_argument("--budget", type=int, help="Maximum file bytes for allocate (default 50%%)")
    parser.add_argument("--loss", type=float, default=.5, help="Allowed validation loss in points")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == "demo":
        import pandas as pd
        for case in CASES:
            table = pd.read_csv(OUT/case/"summary.csv").set_index("variant")
            print(case, table.loc[["FP32", "tensor4", "channel4", "qat4"], ["mean", "change", "ratio"]])
        return
    for case in ([args.case] if args.case else CASES):
        if args.task in ("baseline", "train", "full"):
            baseline = args.task == "baseline"
            train_case(case, [42] if baseline else SEEDS, not args.fresh, baseline)
        if args.task in ("score", "full"):
            evaluate(case)
        if args.task in ("stability", "full"):
            stability(case)
        if args.task == "allocate":
            from v2.allocator import allocate
            x, y, _ = data(case)
            _, valid = split(len(y))
            model = restore(case, ROOT/case/"42/base.pt")
            _, rows = allocate(model, x[valid], y[valid], losses=[args.loss], max_bytes=args.budget)
            print(case, rows)
        if args.task in ("benchmark", "full"):
            from v2.backends import benchmark
            benchmark(case)
        if args.task in ("memory", "full"):
            from v2.memory import profile
            profile(case)
        if args.task in ("verify", "full"):
            from v2.verify import verify
            verify(case)
    if args.task == "plots" or (args.task == "full" and not args.case):
        from v2.plots import figures
        figures()


if __name__ == "__main__":
    main()
