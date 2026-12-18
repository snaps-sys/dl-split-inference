from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

from dl_split_inference.codec import confidence_to_uint32


class SplitMobileNet:
    def __init__(self, checkpoint: Path | None, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model = models.mobilenet_v3_large(weights=None, num_classes=2)
        if checkpoint is not None:
            loaded = torch.load(checkpoint, map_location=self.device, weights_only=True)
            if isinstance(loaded, dict) and "model_state_dict" in loaded:
                state_dict = loaded["model_state_dict"]
            elif isinstance(loaded, dict) and "state_dict" in loaded:
                state_dict = loaded["state_dict"]
            else:
                state_dict = loaded
            self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        features = list(self.model.features)
        self.num_features = len(features)
        # Prebuild slices once to avoid per-RPC nn.Sequential allocation.
        self._prefixes = [nn.Sequential(*features[:cut]) for cut in range(self.num_features + 1)]
        self._suffixes = [
            nn.Sequential(*features[cut:], self.model.avgpool, nn.Flatten(1), self.model.classifier)
            for cut in range(self.num_features + 1)
        ]

    def _validate_cut(self, cut: int) -> None:
        if cut < 0 or cut > self.num_features:
            raise ValueError(f"invalid cut: {cut} (valid: 0..={self.num_features})")

    def forward_first(self, x: torch.Tensor, cut: int) -> torch.Tensor:
        self._validate_cut(cut)
        with torch.inference_mode():
            return self._prefixes[cut](x.to(self.device))

    def forward_second(self, x: torch.Tensor, cut: int) -> tuple[bool, int]:
        self._validate_cut(cut)
        with torch.inference_mode():
            out = self._suffixes[cut](x.to(self.device))
            probs = torch.softmax(out, dim=1)
            conf, pred = torch.max(probs, dim=1)
        label = pred.item() == 1
        confidence = confidence_to_uint32(float(conf.item()))
        return label, confidence

    def forward_full(self, x: torch.Tensor) -> tuple[bool, int]:
        return self.forward_second(x, 0)

    def warmup(self, input_shape: tuple[int, ...] = (1, 3, 224, 224)) -> None:
        with torch.inference_mode():
            self.forward_full(torch.zeros(input_shape, dtype=torch.float32))
