from __future__ import annotations

import argparse
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from .tokenizers import load_tokenizer
from .utils import Timer, ensure_dir, iter_text_documents, read_json, write_json


def doc_metrics(tok, doc: str) -> dict:
    raw_bytes = len(doc.encode("utf-8"))
    ids = tok.encode(doc)
    token_count = len(ids)
    counts = Counter(ids)
    return {
        "raw_bytes": raw_bytes,
        "token_count": token_count,
        "unique_tokens": len(counts),
        "counts": counts,
    }


def bootstrap_ci(values: list[float], rng: np.random.Generator, samples: int = 1000) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    means = []
    for _ in range(samples):
        idx = rng.integers(0, len(arr), len(arr))
        means.append(float(arr[idx].mean()))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def compute_one(tokenizer_dir: Path, text_file: Path, dataset: str, split: str, bootstrap: int, seed: int) -> dict:
    tok = load_tokenizer(tokenizer_dir)
    cfg = read_json(tokenizer_dir / "tokenizer_config.json")
    result_tier = cfg.get("result_tier")
    method = cfg.get("method", cfg.get("name", tokenizer_dir.name))
    if result_tier is None:
        result_tier = "controlled" if method in {"bpe", "unpacking", "pathpiece_proxy"} else "proxy"
    total_bytes = 0
    total_tokens = 0
    token_counter: Counter[int] = Counter()
    per_doc_tokens_per_byte: list[float] = []
    docs = list(iter_text_documents(text_file))
    with Timer() as timer:
        for doc in tqdm(docs, desc=f"metrics:{tokenizer_dir.name}:{dataset}:{split}"):
            m = doc_metrics(tok, doc)
            if m["raw_bytes"] == 0:
                continue
            total_bytes += m["raw_bytes"]
            total_tokens += m["token_count"]
            token_counter.update(m["counts"])
            per_doc_tokens_per_byte.append(m["token_count"] / m["raw_bytes"])
    vocab_size = max(1, int(tok.vocab_size))
    r_fixed = total_tokens * math.log2(vocab_size) / max(1, total_bytes)
    total_seen = sum(token_counter.values())
    entropy_bits = 0.0
    for c in token_counter.values():
        p = c / max(1, total_seen)
        entropy_bits -= c * math.log2(p)
    r_emp = entropy_bits / max(1, total_bytes)
    rng = np.random.default_rng(seed)
    ci_lo, ci_hi = bootstrap_ci(per_doc_tokens_per_byte, rng, samples=bootstrap)
    return {
        "tokenizer": tokenizer_dir.name,
        "method": method,
        "result_tier": result_tier,
        "implementation_kind": cfg.get("implementation_kind", ""),
        "signal": cfg.get("signal", ""),
        "dataset": dataset,
        "split": split,
        "tokenizer_dir": str(tokenizer_dir),
        "text_file": str(text_file),
        "vocab_size": vocab_size,
        "raw_bytes": total_bytes,
        "token_count": total_tokens,
        "tokens_per_byte": total_tokens / max(1, total_bytes),
        "tokens_per_byte_ci_low": ci_lo,
        "tokens_per_byte_ci_high": ci_hi,
        "r_fixed": r_fixed,
        "r_emp": r_emp,
        "encode_docs_per_sec": len(docs) / max(timer.elapsed, 1e-9),
        "encode_raw_bytes_per_sec": total_bytes / max(timer.elapsed, 1e-9),
        "elapsed_sec": timer.elapsed,
        "controlled": result_tier == "controlled",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute tokenizer rate and encoding metrics.")
    parser.add_argument("--tokenizer-dirs", nargs="+", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--splits", nargs="+", default=["valid", "test"])
    parser.add_argument("--out-csv", default="runs/results/tokenizer_metrics.csv")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = read_json(args.data_manifest)
    rows = []
    for dataset, split_info in manifest["datasets"].items():
        for split in args.splits:
            if split not in split_info:
                continue
            text_file = Path(split_info[split]["path"])
            for tok_dir in args.tokenizer_dirs:
                rows.append(compute_one(Path(tok_dir), text_file, dataset, split, args.bootstrap, args.seed))
    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    write_json({"rows": len(rows), "out_csv": str(out_csv)}, out_csv.with_suffix(".json"))
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
