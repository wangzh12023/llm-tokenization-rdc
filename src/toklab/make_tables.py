from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .utils import ensure_dir


def display_tokenizer(name: str) -> str:
    labels = {
        "bpe_32000": "BPE-32K",
        "pathpiece_32000": "PathPiece",
        "unpacking_16000": "Unpacking",
        "adaptbpe_code": "AdaptBPE",
        "zip2zip_code": "zip2zip",
        "shorthand_gsm8k": "Shorthand",
        "byteflow_coding_rate": "ByteFlow",
    }
    s = str(name)
    if s.startswith("byteflow_"):
        return "ByteFlow-" + s.replace("byteflow_", "")
    return labels.get(s, s)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create compact CSV/LaTeX result tables.")
    parser.add_argument("--metrics-csv", default="runs/results/tokenizer_metrics.csv")
    parser.add_argument("--eval-csv", default=None)
    parser.add_argument("--out-dir", default="runs/tables")
    args = parser.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    df = metrics[metrics["split"] == "valid"].copy()
    if args.eval_csv and Path(args.eval_csv).exists():
        ev = pd.read_csv(args.eval_csv)
        if {"tokenizer", "dataset", "split", "eval_bpb"}.issubset(ev.columns):
            ev = ev[ev["split"] == "valid"].sort_values("eval_bpb").drop_duplicates(["tokenizer", "dataset"], keep="first")
            df = df.merge(ev[["tokenizer", "dataset", "eval_bpb"]], on=["tokenizer", "dataset"], how="left")
        else:
            df["eval_bpb"] = pd.NA
    else:
        df["eval_bpb"] = pd.NA
    df["cell"] = df.apply(
        lambda r: f"{r['r_fixed']:.2f}/{r['eval_bpb']:.2f}" if pd.notna(r["eval_bpb"]) else f"{r['r_fixed']:.2f}/--",
        axis=1,
    )
    df["method_label"] = df["tokenizer"].map(display_tokenizer)
    pivot = df.pivot_table(index="method_label", columns="dataset", values="cell", aggfunc="first")
    pivot.index.name = "Method"
    out = ensure_dir(args.out_dir)
    pivot.to_csv(out / "tab2_domain.csv")
    latex = pivot.to_latex(escape=True, na_rep="---")
    (out / "tab2_domain.tex").write_text(latex, encoding="utf-8")
    print(f"Wrote tables under {out}")


if __name__ == "__main__":
    main()
