"""Regenerate the fixed ETTh2 TimesNet initialization for the 1-channel config."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from meta7.engine import MetaCondOptSampler, set_seed  # noqa: E402


def main() -> None:
    base = ROOT / "artifacts/forecasters/validated/etth2/base"
    target = base / "rand_init_TimesNet.pth"
    backup = base / "rand_init_TimesNet_7ch_backup_20261009.pth"
    temporary = base / "rand_init_TimesNet_1ch_new.pth"
    if not target.is_file():
        raise FileNotFoundError(target)
    if backup.exists() or temporary.exists():
        raise FileExistsError(
            "Backup or temporary weight file already exists; refusing to overwrite"
        )

    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = "etth2"
    sampler.device = torch.device("cpu")
    cfg = sampler._load_config("TimesNet")
    args = sampler._build_args(cfg, "TimesNet")
    if (args.enc_in, args.dec_in, args.c_out) != (1, 1, 1):
        raise ValueError("ETTh2 TimesNet config is no longer single-channel")

    set_seed(args.seed)
    model = sampler._build_model(args, "TimesNet", quiet=True)
    sampler._param_init(model, "TimesNet")
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    torch.save([state], temporary)
    try:
        saved = torch.load(temporary, map_location="cpu")
        if not isinstance(saved, list) or len(saved) != 1:
            raise ValueError("New initialization must contain exactly one state dict")
        model.load_state_dict(saved[0], strict=True)

        old = torch.load(target, map_location="cpu")
        if not isinstance(old, list) or len(old) != 1:
            raise ValueError("Original initialization must contain one state dict")
        old_state = old[0]
        token_weight = old_state["enc_embedding.value_embedding.tokenConv.weight"]
        projection_weight = old_state["projection.weight"]
        if token_weight.shape[1] != 7 or projection_weight.shape[0] != 7:
            raise ValueError(
                "Original weight file is not the expected seven-channel initialization"
            )

        target.rename(backup)
        temporary.rename(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    reloaded = torch.load(target, map_location="cpu")
    model.load_state_dict(reloaded[0], strict=True)
    new_state = reloaded[0]
    print(f"Saved: {target}")
    print(f"Original preserved: {backup}")
    print(f"Seed: {args.seed}; channels: {args.enc_in}/{args.dec_in}/{args.c_out}")
    print(
        "tokenConv/projection shapes: "
        f"{tuple(new_state['enc_embedding.value_embedding.tokenConv.weight'].shape)} / "
        f"{tuple(new_state['projection.weight'].shape)} / "
        f"{tuple(new_state['projection.bias'].shape)}"
    )


if __name__ == "__main__":
    main()
