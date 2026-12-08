#!/bin/sh
# Main protocol: reruns every run in grid.jsonl (each under 10 s on one laptop CPU thread) and checks each result.
set -e
cd "$(dirname "$0")"
rm -f runs/repro.jsonl
python3 analysis/run_many.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
