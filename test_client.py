import grpc
import workers_pb2
import workers_pb2_grpc as GR


def run_test(image_path: str, cut: int = 5):
    max_msg_size = 64 << 20  # 64 MB
    options = [
        ("grpc.max_send_message_length", max_msg_size),
        ("grpc.max_receive_message_length", max_msg_size),
    ]


    channel_a = grpc.insecure_channel("localhost:50052", options=options)
    channel_b = grpc.insecure_channel("localhost:50051", options=options)
    stub_a = GR.workersStub(channel_a)
    stub_b = GR.workersStub(channel_b)


    req_a = workers_pb2.InferRequest(
        request_id=24321432,
        cut=cut,
        payload=image_path.encode("utf-8"),
    )
    resp_a = stub_a.work(req_a)
    print(f"Worker A output shape: {list(resp_a.shape)}, bytes: {len(resp_a.payload)}")


    req_b = workers_pb2.InferRequest(
        request_id=resp_a.request_id,
        cut=cut,
        shape=resp_a.shape,
        dtype=resp_a.dtype,
        payload=resp_a.payload,
    )
    resp_b = stub_b.work(req_b)
    print(f"Worker B result -> label: {resp_b.label}, confidence: {resp_b.confidence:.2f}%")


if __name__ == "__main__":
    run_test("43018-D8ADD8A7D8AFD8AB-D8AFD8A7D8A6D8B1D989-D8A7D984D988D8B1D8A7D982-2.png", cut=5)  # Replace with a real image path