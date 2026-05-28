from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Iterable

from datasets import load_dataset
from tqdm import tqdm

from .utils import ensure_dir, set_seed, write_json

DOC_SEP = "\n\n<|doc|>\n\n"


def _limit_docs(docs: Iterable[str], max_mb: float | None, max_docs: int | None) -> list[str]:
    out: list[str] = []
    total = 0
    max_bytes = None if max_mb is None else int(max_mb * 1024 * 1024)
    for doc in docs:
        doc = (doc or "").strip()
        if not doc:
            continue
        b = len(doc.encode("utf-8"))
        if max_docs is not None and len(out) >= max_docs:
            break
        if max_bytes is not None and total + b > max_bytes and out:
            break
        out.append(doc)
        total += b
    return out


def _write_split(path: Path, docs: list[str]) -> dict:
    ensure_dir(path.parent)
    path.write_text(DOC_SEP.join(docs) + "\n", encoding="utf-8")
    total_bytes = sum(len(d.encode("utf-8")) for d in docs)
    return {"path": str(path), "documents": len(docs), "raw_bytes": total_bytes}


def prepare_wikitext(out_dir: Path, max_train_mb: float, max_eval_mb: float) -> dict:
    ds = load_dataset("wikitext", "wikitext-103-raw-v1")
    train_docs = _limit_docs((x["text"] for x in ds["train"]), max_train_mb, None)
    valid_docs = _limit_docs((x["text"] for x in ds["validation"]), max_eval_mb, None)
    test_docs = _limit_docs((x["text"] for x in ds["test"]), max_eval_mb, None)
    root = ensure_dir(out_dir / "wikitext103")
    return {
        "train": _write_split(root / "train.txt", train_docs),
        "valid": _write_split(root / "valid.txt", valid_docs),
        "test": _write_split(root / "test.txt", test_docs),
    }


def _code_doc(row: dict) -> str:
    for key in ("whole_func_string", "func_code_string", "code", "function"):
        if key in row and row[key]:
            return str(row[key])
    return ""


def prepare_codesearchnet(out_dir: Path, max_train_mb: float, max_eval_mb: float) -> dict:
    try:
        ds = load_dataset("code_search_net", "python")
    except Exception:
        ds = load_dataset("code_search_net", "python", trust_remote_code=True)
    train_docs = _limit_docs((_code_doc(x) for x in ds["train"]), max_train_mb, None)
    valid_docs = _limit_docs((_code_doc(x) for x in ds["validation"]), max_eval_mb, None)
    test_docs = _limit_docs((_code_doc(x) for x in ds["test"]), max_eval_mb, None)
    root = ensure_dir(out_dir / "codesearchnet_python")
    return {
        "train": _write_split(root / "train.txt", train_docs),
        "valid": _write_split(root / "valid.txt", valid_docs),
        "test": _write_split(root / "test.txt", test_docs),
    }


def _gsm_doc(row: dict) -> str:
    return f"Question: {row['question']}\nAnswer: {row['answer']}"


def prepare_gsm8k(out_dir: Path, max_train_mb: float, max_eval_mb: float) -> dict:
    ds = load_dataset("gsm8k", "main")
    train_docs = _limit_docs((_gsm_doc(x) for x in ds["train"]), max_train_mb, None)
    test_all = list(_limit_docs((_gsm_doc(x) for x in ds["test"]), max_eval_mb * 2, None))
    mid = max(1, len(test_all) // 2)
    valid_docs = test_all[:mid]
    test_docs = test_all[mid:]
    root = ensure_dir(out_dir / "gsm8k")
    return {
        "train": _write_split(root / "train.txt", train_docs),
        "valid": _write_split(root / "valid.txt", valid_docs),
        "test": _write_split(root / "test.txt", test_docs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and materialize text splits for tokenizer experiments.")
    parser.add_argument("--out-dir", default="runs/data")
    parser.add_argument("--datasets", nargs="+", default=["wikitext", "code", "gsm8k"])
    parser.add_argument("--max-train-mb", type=float, default=100.0)
    parser.add_argument("--max-eval-mb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir)
    manifest: dict[str, dict] = {
        "seed": args.seed,
        "max_train_mb": args.max_train_mb,
        "max_eval_mb": args.max_eval_mb,
        "doc_separator": DOC_SEP.strip(),
        "datasets": {},
    }

    names = set(args.datasets)
    if "wikitext" in names or "wikitext103" in names:
        manifest["datasets"]["wikitext103"] = prepare_wikitext(out_dir, args.max_train_mb, args.max_eval_mb)
    if "code" in names or "codesearchnet" in names:
        manifest["datasets"]["codesearchnet_python"] = prepare_codesearchnet(out_dir, args.max_train_mb, args.max_eval_mb)
    if "gsm8k" in names:
        manifest["datasets"]["gsm8k"] = prepare_gsm8k(out_dir, args.max_train_mb, args.max_eval_mb)

    write_json(manifest, out_dir / "dataset_manifest.json")
    print(f"Wrote manifest to {out_dir / 'dataset_manifest.json'}")


if __name__ == "__main__":
    main()
