from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .utils import ensure_dir, write_json


METHOD_COLORS = {
    "bpe": "#4C78A8",
    "pathpiece": "#F58518",
    "unpacking": "#54A24B",
    "adaptbpe": "#B279A2",
    "zip2zip": "#E45756",
    "byteflow": "#72B7B2",
    "shorthand": "#EECA3B",
}


def method_key(name: str) -> str:
    s = str(name).lower()
    for key in ["pathpiece", "unpacking", "adaptbpe", "zip2zip", "byteflow", "shorthand", "bpe"]:
        if key in s:
            return key
    return s.split("_")[0]


def add_controlled_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "controlled" in out.columns:
        out["is_controlled"] = out["controlled"].astype(str).str.lower().isin({"1", "true", "yes"})
    elif "result_tier" in out.columns:
        out["is_controlled"] = out["result_tier"].astype(str).str.lower().eq("controlled")
    elif "method" in out.columns:
        out["is_controlled"] = out["method"].astype(str).isin({"bpe", "unpacking", "pathpiece_proxy"})
    else:
        out["is_controlled"] = out["tokenizer"].map(method_key).isin({"bpe", "pathpiece", "unpacking"})
    return out


def pareto_mask(df: pd.DataFrame, x: str, y: str, z: str) -> pd.Series:
    """Return nondominated points for lower x/y and higher z."""

    if df.empty:
        return pd.Series(dtype=bool)
    vals = df[[x, y, z]].to_numpy(dtype=float)
    dominated = np.zeros(len(df), dtype=bool)
    for i, vi in enumerate(vals):
        if not np.isfinite(vi).all():
            dominated[i] = True
            continue
        for j, vj in enumerate(vals):
            if i == j or not np.isfinite(vj).all():
                continue
            weakly_better = vj[0] <= vi[0] and vj[1] <= vi[1] and vj[2] >= vi[2]
            strictly_better = vj[0] < vi[0] or vj[1] < vi[1] or vj[2] > vi[2]
            if weakly_better and strictly_better:
                dominated[i] = True
                break
    return pd.Series(~dominated, index=df.index)


def load_optional(path: str | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def merge_eval(metrics: pd.DataFrame, evals: pd.DataFrame) -> pd.DataFrame:
    df = metrics.copy()
    if evals.empty:
        df["y_loss"] = df["r_emp"]
        df["y_loss_name"] = "R_emp fallback"
        return add_controlled_flags(df)
    ev = evals.copy()
    if {"tokenizer", "dataset", "split", "eval_bpb"}.issubset(ev.columns):
        ev = ev[ev["split"].isin(["valid", "test"])]
        ev = ev.sort_values("eval_bpb").drop_duplicates(["tokenizer", "dataset", "split"], keep="first")
        df = df.merge(ev[["tokenizer", "dataset", "split", "eval_bpb", "eval_ppl_token"]], on=["tokenizer", "dataset", "split"], how="left")
    else:
        df["eval_bpb"] = np.nan
        df["eval_ppl_token"] = np.nan
    df["y_loss"] = df["eval_bpb"].fillna(df["r_emp"])
    df["y_loss_name"] = np.where(df["eval_bpb"].notna(), "BPB", "R_emp fallback")
    return add_controlled_flags(df)


def savefig(path: Path) -> None:
    ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def fig1_rd(df: pd.DataFrame, out: Path) -> None:
    d = df[(df["dataset"].str.contains("wikitext", case=False)) & (df["split"] == "valid")].copy()
    if d.empty:
        return
    plt.figure(figsize=(4.2, 3.2))
    for key, g in d.groupby(d["tokenizer"].map(method_key)):
        g = g.sort_values("r_fixed")
        controlled = bool(g["is_controlled"].all())
        plt.plot(
            g["r_fixed"],
            g["y_loss"],
            marker="o" if controlled else "x",
            linestyle="-" if controlled else "None",
            label=key if controlled else f"{key} (proxy)",
            color=METHOD_COLORS.get(key),
            alpha=1.0 if controlled else 0.45,
        )
    plt.xlabel("Rate R_fixed (bits/byte)")
    plt.ylabel("BPB when available; otherwise R_emp fallback")
    plt.yscale("log" if d["y_loss"].max() / max(d["y_loss"].min(), 1e-9) > 20 else "linear")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7)
    savefig(out)


def fig2_pareto(df: pd.DataFrame, throughput: pd.DataFrame, out: Path) -> None:
    d = df[(df["dataset"].str.contains("wikitext", case=False)) & (df["split"] == "valid")].copy()
    if d.empty:
        return
    if not throughput.empty:
        th = throughput.sort_values("raw_bytes_per_sec").drop_duplicates("tokenizer", keep="last")
        d = d.merge(th[["tokenizer", "raw_bytes_per_sec"]], on="tokenizer", how="left")
    d["z"] = d.get("raw_bytes_per_sec", pd.Series(index=d.index, dtype=float)).fillna(d["encode_raw_bytes_per_sec"])
    fig = plt.figure(figsize=(5.2, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    for key, g in d.groupby(d["tokenizer"].map(method_key)):
        controlled = bool(g["is_controlled"].all())
        ax.scatter(
            g["r_fixed"],
            g["y_loss"],
            g["z"],
            label=key if controlled else f"{key} (proxy)",
            s=42 if controlled else 28,
            marker="o" if controlled else "x",
            color=METHOD_COLORS.get(key),
            alpha=1.0 if controlled else 0.35,
        )
    controlled = d[d["is_controlled"]].copy()
    if len(controlled) >= 2:
        front = controlled[pareto_mask(controlled, "r_fixed", "y_loss", "z")].sort_values("r_fixed")
        ax.plot(front["r_fixed"], front["y_loss"], front["z"], color="black", linewidth=1.2, label="controlled front")
    ax.set_xlabel("R_fixed")
    ax.set_ylabel("BPB / fallback")
    ax.set_zlabel("raw bytes/s")
    ax.legend(fontsize=7)
    savefig(out)


def fig3_domain(df: pd.DataFrame, out: Path) -> None:
    d = df[df["split"] == "valid"].copy()
    if d.empty:
        return
    is_true_bpe = d["tokenizer"].str.lower().str.match(r"^bpe(_|$)|^bpe-")
    bases = d[is_true_bpe].sort_values("r_fixed").drop_duplicates("dataset")
    base_map = dict(zip(bases["dataset"], bases["r_fixed"]))
    d["gain"] = d.apply(lambda r: (base_map.get(r["dataset"], np.nan) - r["r_fixed"]) / base_map.get(r["dataset"], np.nan) * 100, axis=1)
    pivot = d.pivot_table(index="dataset", columns="tokenizer", values="gain", aggfunc="mean")
    plt.figure(figsize=(7.0, 3.4))
    pivot.plot(kind="bar", ax=plt.gca(), width=0.82)
    plt.ylabel("Compression gain vs BPE (%)")
    plt.xlabel("")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.legend(fontsize=6, ncol=2)
    plt.grid(axis="y", alpha=0.25)
    savefig(out)


def fig4_paradox(df: pd.DataFrame, out: Path) -> None:
    d = df[df["split"] == "valid"].copy()
    if d.empty:
        return
    score_col = next((c for c in ["downstream_score", "task_score", "exact_match", "em"] if c in d.columns), None)
    if score_col:
        d["score"] = pd.to_numeric(d[score_col], errors="coerce")
        score_label = score_col
        independent_score = True
    else:
        d["score"] = -d["y_loss"]
        score_label = "diagnostic score (-loss)"
        independent_score = False
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, xcol, title in [(axes[0], "tokens_per_byte", "Unweighted length"), (axes[1], "y_loss", "Information-weighted length")]:
        ax.scatter(d[xcol], d["score"], s=24)
        if len(d) >= 3 and d[xcol].nunique() > 1 and (independent_score or xcol != "y_loss"):
            slope, intercept, r, p, _ = stats.linregress(d[xcol], d["score"])
            xs = np.linspace(d[xcol].min(), d[xcol].max(), 100)
            ax.plot(xs, slope * xs + intercept, color="black", linewidth=1)
            ax.text(0.03, 0.95, f"r={r:.2f}, p={p:.2g}", transform=ax.transAxes, va="top", fontsize=8)
        elif xcol == "y_loss":
            ax.text(0.03, 0.95, "not a confirmation\nscore=-loss", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel(xcol)
        ax.set_ylabel(score_label)
        ax.grid(alpha=0.25)
    savefig(out)


def fig5_signal(df: pd.DataFrame, out: Path) -> None:
    d = df[df["tokenizer"].str.lower().str.contains("byteflow") & (df["split"] == "valid")].copy()
    if d.empty:
        return
    d["signal"] = d["tokenizer"].str.extract(r"(coding_rate|entropy|frequency|random)", expand=False).fillna("byteflow")
    plt.figure(figsize=(4.4, 3.2))
    for sig, g in d.groupby("signal"):
        g = g.sort_values("r_fixed")
        plt.plot(g["r_fixed"], g["y_loss"], marker="o", label=sig)
    plt.xlabel("R_fixed")
    plt.ylabel("BPB / fallback")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=7)
    savefig(out)


def fig6_fano(fano: pd.DataFrame, out: Path) -> None:
    if fano.empty:
        return
    d = fano.sort_values("measured_error")
    y = np.arange(len(d))
    plt.figure(figsize=(5.0, max(2.8, 0.35 * len(d))))
    plt.barh(y - 0.15, d["fano_error_lb"], height=0.28, label="Fano lower bound", color="#4C78A8")
    plt.barh(y + 0.15, d["measured_error"], height=0.28, label="Measured diagnostic error", color="#F58518")
    plt.yticks(y, d["tokenizer"])
    plt.xlabel("Error rate")
    plt.xlim(0, min(1.0, max(0.05, float(d["measured_error"].max()) * 1.15)))
    plt.legend(fontsize=7)
    plt.grid(axis="x", alpha=0.25)
    savefig(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create figures from experiment CSV files.")
    parser.add_argument("--metrics-csv", default="runs/results/tokenizer_metrics.csv")
    parser.add_argument("--eval-csv", default=None)
    parser.add_argument("--throughput-csv", default=None)
    parser.add_argument("--fano-csv", default=None)
    parser.add_argument("--out-dir", default="runs/figures")
    args = parser.parse_args()

    metrics = pd.read_csv(args.metrics_csv)
    evals = load_optional(args.eval_csv)
    throughput = load_optional(args.throughput_csv)
    fano = load_optional(args.fano_csv)
    df = merge_eval(metrics, evals)
    out = ensure_dir(args.out_dir)
    fig1_rd(df, out / "fig1_rd.pdf")
    fig2_pareto(df, throughput, out / "fig2_pareto.pdf")
    fig3_domain(df, out / "fig3_domain.pdf")
    fig4_paradox(df, out / "fig4_paradox.pdf")
    fig5_signal(df, out / "fig5_signal.pdf")
    fig6_fano(fano, out / "fig6_fano.pdf")
    write_json(
        {
            "metrics_csv": args.metrics_csv,
            "eval_csv": args.eval_csv,
            "throughput_csv": args.throughput_csv,
            "fano_csv": args.fano_csv,
            "loss_fallback_rule": "Uses eval_bpb where present; otherwise uses r_emp as a visualization fallback only.",
            "pareto_rule": "Only rows with result_tier=controlled or controlled=true are eligible for controlled Pareto fronts.",
            "fig4_note": "A valid paradox test requires an independent downstream score column; otherwise Fig.4 is diagnostic only.",
        },
        out / "figure_manifest.json",
    )
    print(f"Wrote figures under {out}")


if __name__ == "__main__":
    main()
