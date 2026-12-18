from __future__ import annotations

import os
import signal
import stat
from concurrent import futures
from dataclasses import dataclass
from pathlib import Path

import grpc
import torch
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from dl_split_inference.codec import MAX_MESSAGE_SIZE, decode_tensor, encode_tensor
from dl_split_inference.model import SplitMobileNet
from dl_split_inference.proto import inference_pb2, inference_pb2_grpc

INFERENCE_SERVICE = "inference.v1.Inference"


@dataclass(frozen=True)
class WorkerConfig:
    bind: str = "unix:///run/achtung/worker.sock"
    checkpoint: Path | None = None
    device: str = "cpu"
    max_workers: int = 2
    torch_threads: int | None = None
    max_concurrent_rpcs: int = 8
    warmup: bool = True
    max_message_bytes: int = MAX_MESSAGE_SIZE


class InferenceServicer(inference_pb2_grpc.InferenceServicer):
    def __init__(self, model: SplitMobileNet) -> None:
        self._model = model

    def Infer(
        self,
        request: inference_pb2.InferRequest,
        context: grpc.ServicerContext,
    ) -> inference_pb2.InferResponse:
        if not context.is_active():
            context.abort(grpc.StatusCode.CANCELLED, "request cancelled")

        if request.request_id == 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "request_id must be non-zero"
            )

        cut = request.cut
        if cut > self._model.num_features:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"invalid cut: {cut}")

        if cut != 0 and request.part not in (
            inference_pb2.PART_FIRST,
            inference_pb2.PART_SECOND,
        ):
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, f"invalid part: {request.part}"
            )

        try:
            x = decode_tensor(
                request.payload,
                request.shape,
                request.dtype,
                expected_dtype=inference_pb2.DTYPE_FLOAT32,
            )
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

        try:
            if cut == 0:
                label, confidence = self._model.forward_full(x)
                return inference_pb2.InferResponse(
                    request_id=request.request_id,
                    label=label,
                    confidence=confidence,
                )
            if request.part == inference_pb2.PART_FIRST:
                out = self._model.forward_first(x, cut)
                out_shape, payload = encode_tensor(out)
                return inference_pb2.InferResponse(
                    request_id=request.request_id,
                    shape=out_shape,
                    dtype=inference_pb2.DTYPE_FLOAT32,
                    payload=payload,
                )
            label, confidence = self._model.forward_second(x, cut)
            return inference_pb2.InferResponse(
                request_id=request.request_id,
                label=label,
                confidence=confidence,
            )
        except torch.cuda.OutOfMemoryError:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "cuda out of memory")
        except ValueError as exc:
            context.abort(grpc.StatusCode.INTERNAL, str(exc))
        except RuntimeError as exc:
            msg = str(exc)
            if any(
                k in msg for k in ("Expected", "channels", "size", "dimension", "shape")
            ):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, msg)
            context.abort(grpc.StatusCode.INTERNAL, msg)
        except Exception as exc:  # noqa: BLE001
            context.abort(grpc.StatusCode.INTERNAL, f"inference failed: {exc}")


def _parse_uds_path(bind: str) -> Path | None:
    if bind.startswith("unix://"):
        return Path(bind.removeprefix("unix://"))
    if bind.startswith("/"):
        return Path(bind)
    return None


def _prepare_uds_socket(sock_path: Path) -> str:
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists() or sock_path.is_symlink():
        mode = sock_path.lstat().st_mode
        if not stat.S_ISSOCK(mode):
            raise RuntimeError(f"bind path exists and is not a socket: {sock_path}")
        sock_path.unlink()
    return f"unix://{sock_path}"


def create_server(
    config: WorkerConfig,
    model: SplitMobileNet | None = None,
) -> tuple[grpc.Server, health.HealthServicer, Path | None]:
    if config.max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    if config.device == "cpu":
        threads = config.torch_threads or max(
            1, (os.cpu_count() or 1) // config.max_workers
        )
        torch.set_num_threads(threads)

    options = [
        ("grpc.max_send_message_length", config.max_message_bytes),
        ("grpc.max_receive_message_length", config.max_message_bytes),
    ]
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=config.max_workers),
        options=options,
        maximum_concurrent_rpcs=config.max_concurrent_rpcs,
    )

    health_servicer = health.HealthServicer()
    for svc in ("", INFERENCE_SERVICE):
        health_servicer.set(svc, health_pb2.HealthCheckResponse.NOT_SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    loaded_model = (
        model if model is not None else SplitMobileNet(config.checkpoint, config.device)
    )
    if config.warmup:
        loaded_model.warmup()

    inference_pb2_grpc.add_InferenceServicer_to_server(
        InferenceServicer(loaded_model), server
    )

    sock_path = _parse_uds_path(config.bind)
    bind_addr = _prepare_uds_socket(sock_path) if sock_path is not None else config.bind
    port = server.add_insecure_port(bind_addr)
    if port == 0 and sock_path is None:
        raise RuntimeError(f"failed to bind gRPC server to {bind_addr}")

    for svc in ("", INFERENCE_SERVICE):
        health_servicer.set(svc, health_pb2.HealthCheckResponse.SERVING)

    return server, health_servicer, sock_path


def serve(config: WorkerConfig) -> None:
    server, health_servicer, sock_path = create_server(config)
    server.start()

    def _shutdown(_signum: int, _frame: object) -> None:
        for svc in ("", INFERENCE_SERVICE):
            health_servicer.set(svc, health_pb2.HealthCheckResponse.NOT_SERVING)
        server.stop(grace=5)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        server.wait_for_termination()
    finally:
        if sock_path is not None:
            sock_path.unlink(missing_ok=True)
