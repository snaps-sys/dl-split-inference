import grpc
import torch
from torch import nn
import workers_pb2_grpc as GR
import workers_pb2
from concurrent import futures
import numpy as np
from torchvision import transforms
import io
from PIL import Image
from torchvision import models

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


    def work(self,request,context):
            cut=request.cut
            if cut > len(self.model.features):
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"Invalid cut: {cut}")
            second_part = nn.Sequential(
            self.model.features[cut:],
            self.model.avgpool,
            nn.Flatten(1),
            self.model.classifier,
        )

            arr = np.frombuffer(request.payload, dtype=np.float32).reshape(request.shape)
            x = torch.from_numpy(arr.copy())
            with torch.no_grad():
                    out = second_part(x)
                    probs = torch.softmax(out, dim=1)
                    conf, pred = torch.max(probs, dim=1)
            
            confidence = conf.item() * 100.0
            if pred.item() == 1:
                label = True 
            else:
                label = False
            payload=payload = out.detach().cpu().contiguous().numpy().tobytes() 
            return workers_pb2.InferResponse(
                   request_id=request.request_id,
                   label=label,
                   confidence=confidence,
            )



def serve():
    max_msg_size=64<<20
    opetions=[ 
        ("grpc.max_send_message_length", max_msg_size),
        ("grpc.max_receive_message_length", max_msg_size),
               ]



    server=grpc.server(
         futures.ThreadPoolExecutor(max_workers=10),
         options=opetions
    )
    GR.add_workersServicer_to_server(listener(),server)
    server.add_insecure_port("[::]:50051")  
    server.start()
    server.wait_for_termination()




if __name__=="__main__":
   serve()
