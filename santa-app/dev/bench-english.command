#!/bin/bash
# Double-click: compare Whisper and Parakeet for English dictation on this Mac.
# Needs the synthetic clips first (make-samples.command).
cd "$(dirname "$0")" || exit 1
PY="$HOME/Library/Application Support/Santa/venv/bin/python"
mkdir -p out
"$PY" bench_english.py 2>&1 | tee out/bench-english-console.txt
echo; read -r -p "Press Return to close."
