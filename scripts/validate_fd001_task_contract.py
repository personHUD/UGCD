"""Validate the formal FD001 14-sensor -> raw-RUL task contract."""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from TSlib.lib.dataloader import real_data_loading
from src.meta7.engine import (
    MetaCondOptSampler,
    _build_model_standalone,
    _require_matching_prediction,
    inverse_minmax_torch,
    model_predict,
    split_supervised_window,
)


MODELS = [
    "DLinear", "Informer", "LSTM", "MICN",
    "PatchTST", "RLinear", "TimesNet", "TSMixer",
]


def main() -> None:
    device = torch.device("cpu")
    train, _, _, _ = real_data_loading("FD001", "MS")
    joint = torch.from_numpy(train[:2]).float()
    x, y = split_supervised_window(joint, 32, 1, "FD001")
    assert joint.shape[-1] == 15
    assert x.shape == (2, 32, 14)
    assert y.shape == (2, 1, 1)
    assert torch.equal(y, joint[:, 32:33, 14:15])
    raw_y = inverse_minmax_torch(y, "FD001")
    print(f"data: joint={tuple(joint.shape)}, X={tuple(x.shape)}, "
          f"y={tuple(y.shape)}, raw_RUL={raw_y[:, 0, 0].tolist()}")

    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = "FD001"
    sampler.device = device
    for name in MODELS:
        cfg = sampler._load_config(name)
        args = sampler._build_args(cfg, name)
        assert (args.enc_in, args.dec_in, args.c_out) == (14, 1, 1), (
            name, args.enc_in, args.dec_in, args.c_out)
        model = _build_model_standalone(args, name, device)
        model.eval()
        with torch.no_grad():
            pred = model_predict(model, x, y, device)
        _require_matching_prediction(pred, y, f"FD001 smoke test:{name}")
        print(f"{name}: enc/dec/out=14/1/1, pred={tuple(pred.shape)} OK")


if __name__ == "__main__":
    main()
