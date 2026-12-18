#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

out_dir="src/dl_split_inference/proto"
mkdir -p "$out_dir"

uv run python -m grpc_tools.protoc \
  -I proto \
  --python_out="$out_dir" \
  --pyi_out="$out_dir" \
  --grpc_python_out="$out_dir" \
  proto/inference.proto

python3 -c '
from pathlib import Path
p = Path("src/dl_split_inference/proto/inference_pb2_grpc.py")
text = p.read_text()
old = "import inference_pb2 as inference__pb2"
new = "from . import inference_pb2 as inference__pb2"
if old not in text:
    raise SystemExit(f"expected import not found in {p}")
p.write_text(text.replace(old, new, 1))
'
