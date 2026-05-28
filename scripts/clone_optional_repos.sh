#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party_repos"
mkdir -p "$DEST"

clone_or_skip() {
  local name="$1"
  local url="$2"
  if [ -d "$DEST/$name/.git" ]; then
    echo "[skip] $name already exists"
  else
    echo "[clone] $name <- $url"
    git clone --depth 1 "$url" "$DEST/$name" || echo "[warn] failed to clone $name"
  fi
}

clone_or_skip pathpiece https://github.com/kensho-technologies/pathpiece.git
clone_or_skip zip2zip https://github.com/epfl-dlab/zip2zip.git
clone_or_skip Adapt-BPE https://github.com/vijini/Adapt-BPE.git

echo "Optional repositories are under $DEST"
