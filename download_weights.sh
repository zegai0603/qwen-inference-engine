#!/bin/sh
# Fetch Qwen2.5-0.5B-Instruct (Apache-2.0, ungated) into ./weights. About 1 GB.
set -e
base=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main
mkdir -p weights
for f in config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "weights/$f" ] || curl -L --fail -o "weights/$f" "$base/$f"
done
