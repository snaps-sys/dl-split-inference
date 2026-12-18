# dl-split-inference

Unified MobileNetV3-Large split inference gRPC worker matching `consensus-prod/proto/inference.proto`.

Every worker serves `cut == 0` (full model, `part` ignored), `PART_FIRST`, and `PART_SECOND` on one endpoint, plus `grpc.health.v1.Health` for `"inference.v1.Inference"`.

## Setup

```bash
uv sync
```

## Proto generation

`proto/inference.proto` is kept byte-identical to `consensus-prod`. Regenerate after any proto update:

```bash
./scripts/gen_proto.sh
```

## Run worker

```bash
# UDS (default, matches consensus-prod)
uv run dl-worker --bind unix:///run/achtung/worker.sock --checkpoint path/to/best_model.pt

# TCP dev mode with uninitialized weights
uv run dl-worker --bind 127.0.0.1:50051 --random-weights --no-warmup
```

CLI flags / env vars:
- `--bind` / `DL_WORKER_BIND` (default: `unix:///run/achtung/worker.sock`)
- `--checkpoint` / `DL_WORKER_CHECKPOINT` (or `--random-weights` for tests/smoke)
- `--device` / `DL_WORKER_DEVICE` (default: `cpu`)
- `--max-workers` / `DL_WORKER_MAX_WORKERS` (default: `2`)
- `--torch-threads` / `DL_WORKER_TORCH_THREADS` (default: `cpu_count // max_workers`)
- `--max-concurrent-rpcs` / `DL_WORKER_MAX_CONCURRENT_RPCS` (default: `8`)
- `--no-warmup`

## Smoke test

```bash
uv run dl-smoke --target unix:///run/achtung/worker.sock --cut 5
```

## Tests & lint

```bash
uv run pytest -v
uv run ruff check src tests
```
