from pathlib import Path

import pytest
import torch

from dl_split_inference.model import SplitMobileNet


@pytest.fixture(scope="module")
def split_model() -> SplitMobileNet:
    torch.manual_seed(42)
    return SplitMobileNet(checkpoint=None, device="cpu")


def test_split_equivalence_across_cuts(split_model: SplitMobileNet) -> None:
    torch.manual_seed(7)
    x = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    full_label, full_conf = split_model.forward_full(x)

    n = split_model.num_features
    for cut in (0, 1, 5, n // 2, n):
        act = split_model.forward_first(x, cut)
        label, conf = split_model.forward_second(act, cut)
        assert label == full_label
        assert abs(conf - full_conf) <= 1

        with torch.inference_mode():
            full_logits = split_model._suffixes[0](x)
            split_logits = split_model._suffixes[cut](act)
        assert torch.allclose(split_logits, full_logits, atol=1e-5)


def test_invalid_cut_raises(split_model: SplitMobileNet) -> None:
    x = torch.zeros(1, 3, 224, 224)
    with pytest.raises(ValueError):
        split_model.forward_first(x, -1)
    with pytest.raises(ValueError):
        split_model.forward_first(x, split_model.num_features + 1)


@pytest.mark.parametrize("wrapper_key", [None, "state_dict", "model_state_dict"])
def test_checkpoint_loading_weights_only(tmp_path: Path, wrapper_key: str | None) -> None:
    base = SplitMobileNet(checkpoint=None, device="cpu")
    sd = base.model.state_dict()
    ckpt = tmp_path / "best_model.pt"
    payload = sd if wrapper_key is None else {wrapper_key: sd}
    torch.save(payload, ckpt)

    reloaded = SplitMobileNet(checkpoint=ckpt, device="cpu")
    x = torch.zeros(1, 3, 224, 224)
    assert reloaded.forward_full(x) == base.forward_full(x)
