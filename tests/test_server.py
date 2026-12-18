from pathlib import Path

import grpc
import numpy as np
import pytest
import torch
from grpc_health.v1 import health_pb2, health_pb2_grpc

from dl_split_inference.codec import MAX_MESSAGE_SIZE
from dl_split_inference.model import SplitMobileNet
from dl_split_inference.proto import inference_pb2, inference_pb2_grpc
from dl_split_inference.server import INFERENCE_SERVICE, WorkerConfig, create_server


@pytest.fixture
def uds_server(tmp_path: Path):
    sock_path = tmp_path / "worker.sock"
    torch.manual_seed(123)
    model = SplitMobileNet(checkpoint=None, device="cpu")
    config = WorkerConfig(
        bind=f"unix://{sock_path}",
        checkpoint=None,
        device="cpu",
        max_workers=2,
        torch_threads=1,
        max_concurrent_rpcs=4,
        warmup=False,
    )
    server, health_servicer, created_sock = create_server(config, model=model)
    assert created_sock == sock_path
    server.start()
    options = [
        ("grpc.max_send_message_length", MAX_MESSAGE_SIZE),
        ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
    ]
    channel = grpc.insecure_channel(f"unix://{sock_path}", options=options)
    try:
        yield channel, model, sock_path, health_servicer
    finally:
        channel.close()
        server.stop(grace=1).wait()
        sock_path.unlink(missing_ok=True)


def test_health_serving(uds_server) -> None:
    channel, _, _, _ = uds_server
    stub = health_pb2_grpc.HealthStub(channel)
    for svc in ("", INFERENCE_SERVICE):
        resp = stub.Check(health_pb2.HealthCheckRequest(service=svc))
        assert resp.status == health_pb2.HealthCheckResponse.SERVING


def test_full_and_split_inference_match(uds_server) -> None:
    channel, _, _, _ = uds_server
    stub = inference_pb2_grpc.InferenceStub(channel)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 3, 224, 224), dtype=np.float32).astype("<f4", copy=False)

    # consensus-prod sends cut=0 with part=PART_FIRST
    full = stub.Infer(
        inference_pb2.InferRequest(
            request_id=10,
            cut=0,
            shape=list(x.shape),
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=x.tobytes(),
            part=inference_pb2.PART_FIRST,
        )
    )
    assert full.request_id == 10
    assert 1 <= full.confidence <= 100

    first = stub.Infer(
        inference_pb2.InferRequest(
            request_id=11,
            cut=5,
            shape=list(x.shape),
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=x.tobytes(),
            part=inference_pb2.PART_FIRST,
        )
    )
    assert first.request_id == 11
    assert first.dtype == inference_pb2.DTYPE_FLOAT32
    assert len(first.shape) == 4
    assert len(first.payload) == int(np.prod(first.shape)) * 4

    second = stub.Infer(
        inference_pb2.InferRequest(
            request_id=12,
            cut=5,
            shape=first.shape,
            dtype=first.dtype,
            payload=first.payload,
            part=inference_pb2.PART_SECOND,
        )
    )
    assert second.request_id == 12
    assert second.label == full.label
    assert second.confidence == full.confidence


def test_invalid_requests_return_invalid_argument(uds_server) -> None:
    channel, model, _, _ = uds_server
    stub = inference_pb2_grpc.InferenceStub(channel)
    payload = np.zeros((1, 3, 224, 224), dtype="<f4").tobytes()

    bad_requests = [
        inference_pb2.InferRequest(
            request_id=0,
            cut=0,
            shape=[1, 3, 224, 224],
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=payload,
            part=inference_pb2.PART_FIRST,
        ),
        inference_pb2.InferRequest(
            request_id=1,
            cut=model.num_features + 1,
            shape=[1, 3, 224, 224],
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=payload,
            part=inference_pb2.PART_FIRST,
        ),
        inference_pb2.InferRequest(
            request_id=2,
            cut=1,
            shape=[1, 3, 224, 224],
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=payload,
            part=inference_pb2.PART_UNSPECIFIED,
        ),
        inference_pb2.InferRequest(
            request_id=3,
            cut=0,
            shape=[1, 3, 224, 224],
            dtype=inference_pb2.DTYPE_UNSPECIFIED,
            payload=payload,
            part=inference_pb2.PART_FIRST,
        ),
        inference_pb2.InferRequest(
            request_id=4,
            cut=0,
            shape=[1, 3, 224, 224],
            dtype=inference_pb2.DTYPE_FLOAT32,
            payload=payload[:-4],
            part=inference_pb2.PART_FIRST,
        ),
    ]
    for req in bad_requests:
        with pytest.raises(grpc.RpcError) as exc_info:
            stub.Infer(req)
        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
