from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .tokenizers import load_tokenizer
from .utils import ensure_dir, iter_text_documents, read_json, write_json


def encode_file(tokenizer_dir: Path, text_file: Path, out_prefix: Path) -> dict:
    tok = load_tokenizer(tokenizer_dir)
    ids: list[int] = []
    raw_bytes = 0
    docs = 0
    for doc in tqdm(iter_text_documents(text_file), desc=f"encode:{tokenizer_dir.name}:{text_file.name}"):
        enc = tok.encode(doc)
        if enc:
            ids.extend(enc)
            docs += 1
            raw_bytes += len(doc.encode("utf-8"))
    arr = np.asarray(ids, dtype=np.uint32)
    ensure_dir(out_prefix.parent)
    np.save(str(out_prefix) + ".npy", arr)
    stats = {
        "tokenizer_dir": str(tokenizer_dir),
        "text_file": str(text_file),
        "array_file": str(out_prefix) + ".npy",
        "documents": docs,
        "raw_bytes": raw_bytes,
        "tokens": int(arr.size),
        "vocab_size": int(tok.vocab_size),
    }
    write_json(stats, str(out_prefix) + ".stats.json")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode text splits into uint32 numpy arrays.")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--dataset", default="wikitext103")
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--out-dir", default="runs/encoded")
    args = parser.parse_args()

    manifest = read_json(args.data_manifest)
    out_root = ensure_dir(Path(args.out_dir) / Path(args.tokenizer_dir).name / args.dataset)
    stats = {}
    for split in args.splits:
        text_file = Path(manifest["datasets"][args.dataset][split]["path"])
        stats[split] = encode_file(Path(args.tokenizer_dir), text_file, out_root / split)
        stats[split]["dataset"] = args.dataset
        stats[split]["split"] = split
    write_json(stats, out_root / "encoded_manifest.json")
    print(f"Wrote encoded files under {out_root}")


if __name__ == "__main__":
    main()
