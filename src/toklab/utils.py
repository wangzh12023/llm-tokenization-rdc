from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    return project_root().parent


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def iter_text_documents(path: str | Path) -> Iterable[str]:
    """Yield documents split by the prepare_data separator.

    The file remains valid plain text. If the separator is absent, the whole file
    is returned as one document.
    """

    sep = "\n\n<|doc|>\n\n"
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if sep in text:
        for doc in text.split(sep):
            doc = doc.strip()
            if doc:
                yield doc
    elif text.strip():
        yield text


def raw_bytes(texts: Iterable[str]) -> int:
    return sum(len(t.encode("utf-8")) for t in texts)


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def invert_fano(residual_entropy_bits: float, num_classes: int) -> float:
    """Invert phi_m(p)=h2(p)+p*log2(m-1) on [0, 1-1/m]."""

    residual_entropy_bits = max(0.0, float(residual_entropy_bits))
    if num_classes <= 1:
        return 0.0
    upper = 1.0 - 1.0 / num_classes
    max_phi = binary_entropy(upper) + upper * math.log2(num_classes - 1)
    if residual_entropy_bits >= max_phi:
        return upper
    lo, hi = 0.0, upper
    for _ in range(80):
        mid = (lo + hi) / 2.0
        val = binary_entropy(mid) + mid * math.log2(num_classes - 1)
        if val < residual_entropy_bits:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.start


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default
