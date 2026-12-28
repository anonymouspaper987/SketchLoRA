"""Score a file of saved predictions: python evaluation/evaluate.py predictions.npz"""
import argparse

import numpy as np

from metrics import mutual_information, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help=".npz file with p (rows, classes) or (samples, rows, classes) and y (rows,)")
    data = np.load(parser.parse_args().file)
    p, y = data["p"].astype(np.float64), data["y"].astype(np.int64)
    if p.ndim not in (2, 3) or p.shape[-2] != len(y):
        raise SystemExit(f"p has shape {p.shape} and y has shape {y.shape}: expected (rows, classes) or (samples, rows, classes)")
    scores = summary(p.mean(0) if p.ndim == 3 else p, y)
    if p.ndim == 3:
        scores["mutual information"] = float(mutual_information(p).mean())
    for name, value in scores.items():
        print(f"{name:20s} {value:.4f}")


if __name__ == "__main__":
    main()
