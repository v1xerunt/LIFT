#!/bin/bash
# Convert all downloaded NICE PDFs to layout text (data/nice/txt/<TA>/<name>.txt). PDFs are untrusted data: only pdftotext is run on them.
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
for f in "$ROOT"/data/raw/nice/TA*/*.pdf; do
  ta=$(basename "$(dirname "$f")"); n=$(basename "$f" .pdf)
  mkdir -p "$ROOT/data/nice/txt/$ta"
  out="$ROOT/data/nice/txt/$ta/$n.txt"
  [ -s "$out" ] || pdftotext -layout "$f" "$out"
done
