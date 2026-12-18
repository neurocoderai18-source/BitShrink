import argparse
from pathlib import Path
from src.train import train
from src.experiments import evaluate
from src.visualize import figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="Load models/best.pt if present")
    args = parser.parse_args()
    for folder in ("models", "results", "figures"):
        Path(folder).mkdir(exist_ok=True)
    if not args.reuse or not Path("models/best.pt").exists():
        train()
    evaluate()
    figures()

