import grpc
from torchvision import models
import torch
from torch import nn
import workers_pb2_grpc as GR
import workers_pb2
from concurrent import futures
import numpy as np
from torchvision import transforms
import io
from PIL import Image
class listener(GR.workersServicer):
    def __init__(self) -> None:
        self.model = models.mobilenet_v3_large(weights=None, num_classes=2)
        checkpoint = torch.load("best_model.pt", map_location="cpu", weights_only=False)

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
    def work(self, request, context):

        cut = request.cut
        if cut > len(self.model.features):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Invalid cut: {cut}")

        photo_path = request.payload.decode("utf-8").strip()
        img = Image.open(photo_path).convert("RGB")
        x = self.transform(img).unsqueeze(0)


        with torch.no_grad():
            first_part = self.model.features[:cut]
            out = first_part(x)


        payload = out.detach().cpu().contiguous().numpy().tobytes()
        return workers_pb2.InferResponse(
        request_id=request.request_id,
        shape=list(out.shape),
        dtype=workers_pb2.FLOAT32,
        payload=payload,
    )

def serve():
    max_msg_size = 64 << 20
    options = [
        ("grpc.max_send_message_length", max_msg_size),
        ("grpc.max_receive_message_length", max_msg_size),
    ]

    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=options,
    )
    GR.add_workersServicer_to_server(listener(), server)
    server.add_insecure_port("[::]:50052")  
    server.start()
    server.wait_for_termination()



if __name__=="__main__":
   serve()
