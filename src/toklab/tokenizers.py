from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm
from tqdm import tqdm

from .utils import ensure_dir, iter_text_documents, read_json, set_seed, write_json


META_PIECES = {"<unk>", "<s>", "</s>", "<pad>"}
SPIECE_UNDERLINE = "\u2581"


class TokenizerWrapper:
    name: str

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode_ids(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    def save(self, out_dir: str | Path) -> None:
        raise NotImplementedError


class SentencePieceWrapper(TokenizerWrapper):
    def __init__(self, model_path: str | Path, name: str = "spm", mode: str = "spm", max_piece_chars: int = 32):
        self.model_path = str(model_path)
        self.name = name
        self.mode = mode
        self.max_piece_chars = max_piece_chars
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(self.model_path)
        self._piece_to_id = {self.sp.id_to_piece(i): i for i in range(self.sp.get_piece_size())}
        self._path_vocab = {
            p: i
            for p, i in self._piece_to_id.items()
            if p not in META_PIECES and not p.startswith("<0x") and len(p) <= max_piece_chars
        }

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())

    def _normalize_for_pathpiece(self, text: str) -> str:
        return "".join(self.sp.encode(text, out_type=str))

    def _pathpiece_encode(self, text: str) -> list[int]:
        s = self._normalize_for_pathpiece(text)
        if not s:
            return []
        n = len(s)
        inf = 10**12
        dp = [inf] * (n + 1)
        back = [-1] * (n + 1)
        back_piece: list[str | None] = [None] * (n + 1)
        dp[0] = 0
        for i in range(n):
            if dp[i] >= inf:
                continue
            max_j = min(n, i + self.max_piece_chars)
            for j in range(i + 1, max_j + 1):
                piece = s[i:j]
                if piece in self._path_vocab:
                    cand = dp[i] + 1
                    if cand < dp[j] or (cand == dp[j] and i < back[j]):
                        dp[j] = cand
                        back[j] = i
                        back_piece[j] = piece
        if dp[n] >= inf:
            return list(self.sp.encode(text, out_type=int))
        pieces: list[str] = []
        cur = n
        while cur > 0:
            piece = back_piece[cur]
            if piece is None:
                return list(self.sp.encode(text, out_type=int))
            pieces.append(piece)
            cur = back[cur]
        pieces.reverse()
        return [self._piece_to_id[p] for p in pieces]

    def encode(self, text: str) -> list[int]:
        if self.mode == "pathpiece":
            return self._pathpiece_encode(text)
        return list(self.sp.encode(text, out_type=int))

    def decode_ids(self, ids: Sequence[int]) -> str:
        return self.sp.decode(list(map(int, ids)))

    def save(self, out_dir: str | Path) -> None:
        out_dir = ensure_dir(out_dir)
        dst = out_dir / Path(self.model_path).name
        if Path(self.model_path).resolve() != dst.resolve():
            dst.write_bytes(Path(self.model_path).read_bytes())
        write_json(
            {
                "type": "sentencepiece",
                "name": self.name,
                "mode": self.mode,
                "model_file": dst.name,
                "max_piece_chars": self.max_piece_chars,
                "vocab_size": self.vocab_size,
            },
            out_dir / "tokenizer_config.json",
        )


class PhraseWrapper(TokenizerWrapper):
    """A frozen phrase layer over a base tokenizer.

    Shared phrase layer for AdaptBPE, zip2zip and Shorthand variants.
    """

    def __init__(self, base: TokenizerWrapper, phrases: list[list[int]], name: str):
        self.base = base
        self.phrases = [tuple(map(int, p)) for p in phrases if len(p) > 1]
        self.name = name
        self._trie: dict[int, dict] = {}
        for idx, phrase in enumerate(self.phrases):
            node = self._trie
            for tok in phrase:
                node = node.setdefault(tok, {})
            node["_id"] = self.base.vocab_size + idx

    @property
    def vocab_size(self) -> int:
        return self.base.vocab_size + len(self.phrases)

    def encode_base(self, text: str) -> list[int]:
        return self.base.encode(text)

    def encode(self, text: str) -> list[int]:
        base_ids = self.encode_base(text)
        out: list[int] = []
        i = 0
        while i < len(base_ids):
            node = self._trie
            best_id = None
            best_j = i
            j = i
            while j < len(base_ids) and base_ids[j] in node:
                node = node[base_ids[j]]
                j += 1
                if "_id" in node:
                    best_id = int(node["_id"])
                    best_j = j
            if best_id is None:
                out.append(base_ids[i])
                i += 1
            else:
                out.append(best_id)
                i = best_j
        return out

    def _expand(self, ids: Sequence[int]) -> list[int]:
        base_ids: list[int] = []
        for idx in ids:
            idx = int(idx)
            if idx < self.base.vocab_size:
                base_ids.append(idx)
            else:
                pidx = idx - self.base.vocab_size
                if 0 <= pidx < len(self.phrases):
                    base_ids.extend(self.phrases[pidx])
        return base_ids

    def decode_ids(self, ids: Sequence[int]) -> str:
        return self.base.decode_ids(self._expand(ids))

    def save(self, out_dir: str | Path) -> None:
        out_dir = ensure_dir(out_dir)
        base_dir = ensure_dir(out_dir / "base")
        self.base.save(base_dir)
        write_json(
            {
                "type": "phrase",
                "name": self.name,
                "base_dir": "base",
                "phrases": [list(p) for p in self.phrases],
                "base_vocab_size": self.base.vocab_size,
                "vocab_size": self.vocab_size,
            },
            out_dir / "tokenizer_config.json",
        )


class BytePatchWrapper(TokenizerWrapper):
    def __init__(self, patches: list[bytes], name: str = "byteflow_proxy"):
        self.patches = [bytes(p) for p in patches if len(p) > 1]
        self.name = name
        self._trie: dict[int, dict] = {}
        for idx, patch in enumerate(self.patches):
            node = self._trie
            for b in patch:
                node = node.setdefault(int(b), {})
            node["_id"] = 256 + idx

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.patches)

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8", errors="replace")
        out: list[int] = []
        i = 0
        while i < len(raw):
            node = self._trie
            best_id = None
            best_j = i
            j = i
            while j < len(raw) and int(raw[j]) in node:
                node = node[int(raw[j])]
                j += 1
                if "_id" in node:
                    best_id = int(node["_id"])
                    best_j = j
            if best_id is None:
                out.append(int(raw[i]))
                i += 1
            else:
                out.append(best_id)
                i = best_j
        return out

    def decode_ids(self, ids: Sequence[int]) -> str:
        chunks: list[bytes] = []
        for idx in ids:
            idx = int(idx)
            if idx < 256:
                chunks.append(bytes([idx]))
            else:
                pidx = idx - 256
                if 0 <= pidx < len(self.patches):
                    chunks.append(self.patches[pidx])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save(self, out_dir: str | Path) -> None:
        out_dir = ensure_dir(out_dir)
        write_json(
            {
                "type": "bytepatch",
                "name": self.name,
                "patches_hex": [p.hex() for p in self.patches],
                "vocab_size": self.vocab_size,
            },
            out_dir / "tokenizer_config.json",
        )


def load_tokenizer(path: str | Path) -> TokenizerWrapper:
    path = Path(path)
    cfg = read_json(path / "tokenizer_config.json")
    typ = cfg["type"]
    if typ == "sentencepiece":
        return SentencePieceWrapper(
            path / cfg["model_file"],
            name=cfg.get("name", path.name),
            mode=cfg.get("mode", "spm"),
            max_piece_chars=int(cfg.get("max_piece_chars", 32)),
        )
    if typ == "phrase":
        base = load_tokenizer(path / cfg["base_dir"])
        return PhraseWrapper(base, cfg["phrases"], name=cfg.get("name", path.name))
    if typ == "bytepatch":
        patches = [bytes.fromhex(x) for x in cfg["patches_hex"]]
        return BytePatchWrapper(patches, name=cfg.get("name", path.name))
    raise ValueError(f"Unknown tokenizer type in {path}: {typ}")


def train_sentencepiece(input_files: list[str], out_dir: Path, vocab_size: int, model_type: str, name: str) -> SentencePieceWrapper:
    ensure_dir(out_dir)
    input_arg = ",".join(input_files)
    prefix = out_dir / name
    spm.SentencePieceTrainer.train(
        input=input_arg,
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        num_threads=8,
        train_extremely_large_corpus=True,
    )
    tok = SentencePieceWrapper(str(prefix) + ".model", name=name, mode="spm")
    tok.save(out_dir)
    return tok


def count_ngrams(seqs: Iterable[list[int]], min_n: int, max_n: int, max_docs: int | None = None) -> Counter[tuple[int, ...]]:
    counts: Counter[tuple[int, ...]] = Counter()
    for doc_i, ids in enumerate(seqs):
        if max_docs is not None and doc_i >= max_docs:
            break
        L = len(ids)
        for n in range(min_n, max_n + 1):
            if L < n:
                continue
            for i in range(0, L - n + 1):
                counts[tuple(ids[i : i + n])] += 1
    return counts


def select_phrases_from_counts(
    counts: Counter[tuple[int, ...]],
    max_phrases: int,
    min_count: int,
    score_len_bonus: float = 0.25,
) -> list[list[int]]:
    scored = []
    for phrase, count in counts.items():
        if count < min_count or len(phrase) <= 1:
            continue
        score = count * (len(phrase) ** score_len_bonus)
        scored.append((score, count, len(phrase), phrase))
    scored.sort(reverse=True)
    selected: list[list[int]] = []
    used = set()
    for _, _, _, phrase in scored:
        if phrase in used:
            continue
        selected.append(list(phrase))
        used.add(phrase)
        if len(selected) >= max_phrases:
            break
    return selected


def mine_zip2zip_phrases(base: TokenizerWrapper, train_file: str, max_phrases: int, min_count: int, max_subtokens: int) -> list[list[int]]:
    emitted: Counter[tuple[int, ...]] = Counter()
    for text in tqdm(iter_text_documents(train_file), desc="mining LZW phrases"):
        ids = base.encode(text)
        dictionary: set[tuple[int, ...]] = {(i,) for i in range(base.vocab_size)}
        w: tuple[int, ...] = ()
        for tok in ids:
            wk = w + (tok,)
            if wk in dictionary and len(wk) <= max_subtokens:
                w = wk
            else:
                if len(w) > 1:
                    emitted[w] += 1
                if len(wk) <= max_subtokens:
                    dictionary.add(wk)
                w = (tok,)
        if len(w) > 1:
            emitted[w] += 1
    return select_phrases_from_counts(emitted, max_phrases=max_phrases, min_count=min_count)


def mine_shorthand_phrases(base: TokenizerWrapper, train_file: str, max_phrases: int, min_count: int, max_n: int) -> list[list[int]]:
    seqs = [base.encode(t) for t in tqdm(iter_text_documents(train_file), desc="encoding reasoning traces")]
    counts = count_ngrams(seqs, min_n=2, max_n=max_n)
    prefix_next: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
    for ids in seqs:
        for n in range(2, max_n + 1):
            for i in range(0, max(0, len(ids) - n)):
                prefix_next[tuple(ids[i : i + n - 1])][ids[i + n - 1]] += 1
    scored = []
    for phrase, count in counts.items():
        if count < min_count:
            continue
        prefix = phrase[:-1]
        nxt = prefix_next.get(prefix, Counter())
        total = sum(nxt.values())
        entropy = 0.0
        if total:
            for c in nxt.values():
                p = c / total
                entropy -= p * math.log2(p)
        score = count * len(phrase) / (1.0 + entropy)
        scored.append((score, count, len(phrase), phrase))
    scored.sort(reverse=True)
    return [list(p) for _, _, _, p in scored[:max_phrases]]


def mine_domain_phrases(base: TokenizerWrapper, domain_spm: SentencePieceWrapper, train_file: str, max_phrases: int, min_count: int) -> list[list[int]]:
    piece_counts: Counter[str] = Counter()
    for text in tqdm(iter_text_documents(train_file), desc="mining domain pieces"):
        for piece in domain_spm.sp.encode(text, out_type=str):
            if piece not in META_PIECES:
                piece_counts[piece] += 1
    phrases: list[list[int]] = []
    for piece, count in piece_counts.most_common(max_phrases * 5):
        if count < min_count:
            continue
        text_piece = piece.replace(SPIECE_UNDERLINE, " ")
        ids = base.encode(text_piece)
        if len(ids) > 1:
            phrases.append(ids)
        if len(phrases) >= max_phrases:
            break
    return phrases


def _byte_entropy(bs: bytes) -> float:
    c = Counter(bs)
    total = len(bs)
    return -sum((v / total) * math.log2(v / total) for v in c.values())


def mine_byte_patches(train_file: str, max_patches: int, min_count: int, min_len: int, max_len: int, signal: str, seed: int) -> list[bytes]:
    rng = random.Random(seed)
    counts: Counter[bytes] = Counter()
    for text in tqdm(iter_text_documents(train_file), desc=f"mining byte patches:{signal}"):
        raw = text.encode("utf-8", errors="replace")
        for n in range(min_len, max_len + 1):
            if len(raw) < n:
                continue
            stride = max(1, n // 2)
            for i in range(0, len(raw) - n + 1, stride):
                counts[raw[i : i + n]] += 1
    scored = []
    for patch, count in counts.items():
        if count < min_count:
            continue
        if signal == "frequency":
            score = count
        elif signal == "entropy":
            score = count * _byte_entropy(patch)
        elif signal == "coding_rate":
            uniq = len(set(patch))
            mean = sum(patch) / len(patch)
            var = sum((b - mean) ** 2 for b in patch) / len(patch)
            score = count * math.log1p(uniq * var / 255.0)
        elif signal == "random":
            score = rng.random()
        else:
            raise ValueError(f"Unknown byte patch signal: {signal}")
        scored.append((score, len(patch), count, patch))
    scored.sort(reverse=True)
    return [p for _, _, _, p in scored[:max_patches]]


def build_tokenizer(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = ensure_dir(Path(args.out_dir))
    method = args.method.lower()
    train_files = [str(Path(p)) for p in args.train_files]

    if method in {"bpe", "unpacking"}:
        name = f"{method}_{args.vocab_size}"
        tok = train_sentencepiece(train_files, out_dir, args.vocab_size, "bpe", name)
        cfg = read_json(out_dir / "tokenizer_config.json")
        cfg["method"] = method
        cfg["result_tier"] = "controlled"
        cfg["implementation_kind"] = "exact" if method == "bpe" else "controlled_proxy"
        cfg["notes"] = "Unpacking proxy uses controlled BPE compression settings when method=unpacking."
        write_json(cfg, out_dir / "tokenizer_config.json")
        return

    if method == "pathpiece":
        if args.base_tokenizer:
            base_cfg = Path(args.base_tokenizer) / "tokenizer_config.json"
            base = load_tokenizer(args.base_tokenizer)
            if not isinstance(base, SentencePieceWrapper):
                raise ValueError("PathPiece proxy expects a SentencePiece base tokenizer.")
            tok = SentencePieceWrapper(base.model_path, name=f"pathpiece_{base.vocab_size}", mode="pathpiece", max_piece_chars=args.max_piece_chars)
            tok.save(out_dir)
        else:
            tok = train_sentencepiece(train_files, out_dir, args.vocab_size, "bpe", f"pathpiece_{args.vocab_size}")
            tok = SentencePieceWrapper(str(out_dir / f"pathpiece_{args.vocab_size}.model"), name=f"pathpiece_{args.vocab_size}", mode="pathpiece", max_piece_chars=args.max_piece_chars)
            tok.save(out_dir)
        cfg = read_json(out_dir / "tokenizer_config.json")
        cfg["method"] = "pathpiece_proxy"
        cfg["result_tier"] = "controlled"
        cfg["implementation_kind"] = "controlled_proxy"
        cfg["notes"] = "Shortest-path segmentation over a SentencePiece BPE vocabulary, matching the PathPiece segmentation idea."
        write_json(cfg, out_dir / "tokenizer_config.json")
        return

    if method in {"adaptbpe", "zip2zip", "shorthand"}:
        if not args.base_tokenizer:
            raise ValueError(f"{method} requires --base-tokenizer")
        base = load_tokenizer(args.base_tokenizer)
        if method == "adaptbpe":
            domain_dir = out_dir / "_domain_spm"
            domain_spm = train_sentencepiece(train_files, domain_dir, args.vocab_size, "bpe", "domain_bpe")
            phrases = mine_domain_phrases(base, domain_spm, train_files[0], args.max_phrases, args.min_count)
        elif method == "zip2zip":
            phrases = mine_zip2zip_phrases(base, train_files[0], args.max_phrases, args.min_count, args.max_subtokens)
        else:
            phrases = mine_shorthand_phrases(base, train_files[0], args.max_phrases, args.min_count, args.max_subtokens)
        tok = PhraseWrapper(base, phrases, name=f"{method}_proxy")
        tok.save(out_dir)
        cfg = read_json(out_dir / "tokenizer_config.json")
        cfg["method"] = f"{method}_proxy"
        cfg["result_tier"] = "proxy"
        cfg["implementation_kind"] = "proxy"
        cfg["num_phrases"] = len(phrases)
        write_json(cfg, out_dir / "tokenizer_config.json")
        return

    if method == "byteflow":
        patches = mine_byte_patches(
            train_files[0],
            max_patches=args.max_phrases,
            min_count=args.min_count,
            min_len=args.min_patch_len,
            max_len=args.max_patch_len,
            signal=args.signal,
            seed=args.seed,
        )
        tok = BytePatchWrapper(patches, name=f"byteflow_{args.signal}_proxy")
        tok.save(out_dir)
        cfg = read_json(out_dir / "tokenizer_config.json")
        cfg["method"] = "byteflow_proxy"
        cfg["result_tier"] = "proxy"
        cfg["implementation_kind"] = "proxy"
        cfg["signal"] = args.signal
        cfg["num_patches"] = len(patches)
        write_json(cfg, out_dir / "tokenizer_config.json")
        return

    raise ValueError(f"Unsupported method: {args.method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or build tokenizer artifacts.")
    parser.add_argument("--method", required=True, choices=["bpe", "pathpiece", "unpacking", "adaptbpe", "zip2zip", "byteflow", "shorthand"])
    parser.add_argument("--train-files", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--base-tokenizer", default=None)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--max-phrases", type=int, default=4096)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--max-subtokens", type=int, default=8)
    parser.add_argument("--max-piece-chars", type=int, default=16)
    parser.add_argument("--signal", choices=["coding_rate", "entropy", "frequency", "random"], default="coding_rate")
    parser.add_argument("--min-patch-len", type=int, default=2)
    parser.add_argument("--max-patch-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_tokenizer(args)
    print(f"Wrote tokenizer to {args.out_dir}")


if __name__ == "__main__":
    main()
