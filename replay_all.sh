#!/bin/bash
# Causal replay of all sample recordings in parallel (logs in rt/)
cd "$(dirname "$0")"
for v in "" 2 3 4; do
  .venv/bin/python pipeline.py data/ac6_team$v.mp4 rt/replay${v}_log.csv rt/events$v.json > rt/replay${v}_out.txt 2>&1 &
done
wait
