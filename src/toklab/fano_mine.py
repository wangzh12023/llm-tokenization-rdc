from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from .tokenizers import load_tokenizer
from .utils import ensure_dir, invert_fano, read_json, set_seed, write_json


def hashed_features(token_ids: list[int], dim: int) -> np.ndarray:
    x = np.zeros(dim, dtype=np.float32)
    if not token_ids:
        return x
    for pos, tid in enumerate(token_ids):
        h = (int(tid) * 1000003 + pos * 9176) % dim
        x[h] += 1.0
    norm = np.linalg.norm(x)
    if norm > 0:
        x /= norm
    return x


def make_next_byte_dataset(text_file: Path, tokenizer_dir: Path, samples: int, context_bytes: int, feature_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    text = text_file.read_text(encoding="utf-8", errors="replace")
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= context_bytes + 1:
        raise ValueError(f"Not enough bytes in {text_file} for context_bytes={context_bytes}")
    starts = rng.integers(0, len(raw) - context_bytes - 1, size=samples)
    tok = load_tokenizer(tokenizer_dir)
    X = np.zeros((samples, feature_dim), dtype=np.float32)
    y = np.zeros(samples, dtype=np.int64)
    for i, s in enumerate(tqdm(starts, desc=f"fano-features:{tokenizer_dir.name}")):
        ctx = raw[s : s + context_bytes].decode("utf-8", errors="replace")
        y[i] = int(raw[s + context_bytes])
        X[i] = hashed_features(tok.encode(ctx), feature_dim)
    return X, y


class MineNet(nn.Module):
    def __init__(self, x_dim: int, y_classes: int, hidden: int):
        super().__init__()
        self.y_emb = nn.Embedding(y_classes, hidden)
        self.x_proj = nn.Linear(x_dim, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.x_proj(x), self.y_emb(y)], dim=-1)
        return self.net(h).squeeze(-1)


def estimate_mi_mine(X: np.ndarray, y: np.ndarray, steps: int, batch_size: int, hidden: int, lr: float, seed: int, shuffle_labels: bool) -> float:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_t = torch.from_numpy(X).to(device)
    y_np = y.copy()
    if shuffle_labels:
        rng = np.random.default_rng(seed)
        rng.shuffle(y_np)
    y_t = torch.from_numpy(y_np).long().to(device)
    net = MineNet(X.shape[1], 256, hidden).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    ema_et = None
    vals = []
    for step in tqdm(range(steps), desc="MINE-shuffle" if shuffle_labels else "MINE"):
        idx = rng.integers(0, n, size=batch_size)
        y_perm_idx = rng.integers(0, n, size=batch_size)
        x_b = X_t[idx]
        y_joint = y_t[idx]
        y_marg = y_t[y_perm_idx]
        t_joint = net(x_b, y_joint)
        t_marg = net(x_b, y_marg)
        et = torch.exp(torch.clamp(t_marg, max=20)).mean()
        if ema_et is None:
            ema_et = et.detach()
        else:
            ema_et = 0.99 * ema_et + 0.01 * et.detach()
        loss = -(t_joint.mean() - torch.log(et + 1e-8))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step > steps // 2 and step % 20 == 0:
            vals.append(float((t_joint.mean() - torch.log(et + 1e-8)).detach().cpu()) / math.log(2.0))
    return float(np.mean(vals)) if vals else 0.0


class ByteClassifier(nn.Module):
    def __init__(self, x_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim, hidden), nn.ReLU(), nn.Linear(hidden, 256))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def classifier_error(X: np.ndarray, y: np.ndarray, seed: int, hidden: int, steps: int, batch_size: int, lr: float) -> float:
    counts = Counter(map(int, y.tolist()))
    can_stratify = len(counts) > 1 and min(counts.values()) >= 2
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y if can_stratify else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xtr = torch.from_numpy(X_train).to(device)
    ytr = torch.from_numpy(y_train).long().to(device)
    Xte = torch.from_numpy(X_test).to(device)
    yte = torch.from_numpy(y_test).long().to(device)
    clf = ByteClassifier(X.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    n = Xtr.shape[0]
    for _ in tqdm(range(steps), desc="byte-classifier"):
        idx = rng.integers(0, n, size=batch_size)
        logits = clf(Xtr[idx])
        loss = F.cross_entropy(logits, ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = clf(Xte).argmax(dim=-1)
        err = 1.0 - float((pred == yte).float().mean().cpu())
    return err


def empirical_entropy(y: np.ndarray) -> float:
    c = Counter(map(int, y.tolist()))
    n = len(y)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def run_one(args: argparse.Namespace, tokenizer_dir: Path, text_file: Path) -> dict:
    X, y = make_next_byte_dataset(text_file, tokenizer_dir, args.samples, args.context_bytes, args.feature_dim, args.seed)
    mi_bits = estimate_mi_mine(X, y, args.mine_steps, args.batch_size, args.hidden, args.lr, args.seed, shuffle_labels=False)
    mi_shuffle_bits = estimate_mi_mine(X, y, max(100, args.mine_steps // 3), args.batch_size, args.hidden, args.lr, args.seed + 17, shuffle_labels=True)
    err = classifier_error(X, y, args.seed, args.hidden, args.classifier_steps, args.batch_size, args.lr)
    hy = empirical_entropy(y)
    residual = max(0.0, hy - max(0.0, mi_bits))
    fano_lb = invert_fano(residual, 256)
    return {
        "tokenizer": tokenizer_dir.name,
        "tokenizer_dir": str(tokenizer_dir),
        "text_file": str(text_file),
        "samples": args.samples,
        "context_bytes": args.context_bytes,
        "feature_dim": args.feature_dim,
        "h_y_bits": hy,
        "mi_bits": mi_bits,
        "mi_shuffle_bits": mi_shuffle_bits,
        "fano_error_lb": fano_lb,
        "measured_error": err,
        "slack": err - fano_lb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate a Fano-style diagnostic with MINE on next-byte labels.")
    parser.add_argument("--tokenizer-dirs", nargs="+", required=True)
    parser.add_argument("--data-manifest", required=True)
    parser.add_argument("--dataset", default="wikitext103")
    parser.add_argument("--split", default="valid")
    parser.add_argument("--out-csv", default="runs/results/fano_mine.csv")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--context-bytes", type=int, default=512)
    parser.add_argument("--feature-dim", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--mine-steps", type=int, default=2000)
    parser.add_argument("--classifier-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = read_json(args.data_manifest)
    text_file = Path(manifest["datasets"][args.dataset][args.split]["path"])
    rows = [run_one(args, Path(td), text_file) for td in args.tokenizer_dirs]
    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    write_json({"rows": len(rows), "out_csv": str(out_csv)}, out_csv.with_suffix(".json"))
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
