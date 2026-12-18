from __future__ import annotations

import argparse
import os
from pathlib import Path

import grpc
import numpy as np
from grpc_health.v1 import health_pb2, health_pb2_grpc

from dl_split_inference.codec import MAX_MESSAGE_SIZE
from dl_split_inference.proto import inference_pb2, inference_pb2_grpc
from dl_split_inference.server import INFERENCE_SERVICE, WorkerConfig, serve


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else default


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run unified split inference gRPC worker"
    )
    parser.add_argument(
        "--bind",
        default=os.environ.get("DL_WORKER_BIND", "unix:///run/achtung/worker.sock"),
        help="UDS path (unix:///... or /...) or TCP host:port TODO",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ["DL_WORKER_CHECKPOINT"])
        if "DL_WORKER_CHECKPOINT" in os.environ
        else None,
        help="Path to MobileNetV3-Large state_dict checkpoint",
    )
    parser.add_argument(
        "--random-weights",
        action="store_true",
        help="Run with uninitialized weights (tests/smoke only)",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("DL_WORKER_DEVICE", "cpu"),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=_env_int("DL_WORKER_MAX_WORKERS", 2),
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=int(os.environ["DL_WORKER_TORCH_THREADS"])
        if "DL_WORKER_TORCH_THREADS" in os.environ
        else None,
    )
    parser.add_argument(
        "--max-concurrent-rpcs",
        type=int,
        default=_env_int("DL_WORKER_MAX_CONCURRENT_RPCS", 8),
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip startup warmup inference",
    )
    args = parser.parse_args(argv)

    if args.random_weights and args.checkpoint is not None:
        parser.error("--random-weights and --checkpoint are mutually exclusive")
    if not args.random_weights and args.checkpoint is None:
        parser.error(
            "provide --checkpoint (or DL_WORKER_CHECKPOINT) or --random-weights"
        )

    config = WorkerConfig(
        bind=args.bind,
        checkpoint=None if args.random_weights else args.checkpoint,
        device=args.device,
        max_workers=args.max_workers,
        torch_threads=args.torch_threads,
        max_concurrent_rpcs=args.max_concurrent_rpcs,
        warmup=not args.no_warmup,
    )
    serve(config)


def _normalize_target(target: str) -> str:
    if target.startswith("/"):
        return f"unix://{target}"
    return target


def smoke_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Smoke-test a running inference worker"
    )
    parser.add_argument("--target", default="unix:///run/achtung/worker.sock")
    parser.add_argument("--cut", type=int, default=5)
    parser.add_argument("--request-id", type=int, default=1)
    args = parser.parse_args(argv)

    options = [
        ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
        ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
    ]
    target = _normalize_target(args.target)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32).astype(
        "<f4", copy=False
    )

    with grpc.insecure_channel(target, options=options) as channel:
        health_stub = health_pb2_grpc.HealthStub(channel)
        h = health_stub.Check(health_pb2.HealthCheckRequest(service=INFERENCE_SERVICE))
        print(
            f"Health({INFERENCE_SERVICE}): {health_pb2.HealthCheckResponse.ServingStatus.Name(h.status)}"
        )

        stub = inference_pb2_grpc.InferenceStub(channel)
        if args.cut == 0:
            resp = stub.Infer(
                inference_pb2.InferRequest(
                    request_id=args.request_id,
                    cut=0,
                    shape=list(x.shape),
                    dtype=inference_pb2.DTYPE_FLOAT32,
                    payload=x.tobytes(),
                    part=inference_pb2.PART_FIRST,
                )
            )
            print(f"cut=0 -> label={resp.label}, confidence={resp.confidence}")
            return

        r1 = stub.Infer(
            inference_pb2.InferRequest(
                request_id=args.request_id,
                cut=args.cut,
                shape=list(x.shape),
                dtype=inference_pb2.DTYPE_FLOAT32,
                payload=x.tobytes(),
                part=inference_pb2.PART_FIRST,
            )
        )
        print(f"PART_FIRST shape={list(r1.shape)}, bytes={len(r1.payload)}")

        r2 = stub.Infer(
            inference_pb2.InferRequest(
                request_id=args.request_id,
                cut=args.cut,
                shape=list(r1.shape),
                dtype=r1.dtype,
                payload=r1.payload,
                part=inference_pb2.PART_SECOND,
            )
        )
        print(f"PART_SECOND -> label={r2.label}, confidence={r2.confidence}")
