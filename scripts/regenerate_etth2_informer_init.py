"""Regenerate the fixed ETTh2 Informer initialization for its current config."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from meta7.engine import MetaCondOptSampler, set_seed  # noqa: E402


def main() -> None:
    target = ROOT / "artifacts/forecasters/validated/etth2/base/rand_init_Informer.pth"
    backup = target.with_name("rand_init_Informer_7ch_backup_20260929.pth")
    temporary = target.with_name("rand_init_Informer_1ch_new.pth")
    if not target.is_file():
        raise FileNotFoundError(target)
    if backup.exists() or temporary.exists():
        raise FileExistsError("Backup or temporary weight file already exists; refusing to overwrite")

    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = "etth2"
    sampler.device = torch.device("cpu")
    cfg = sampler._load_config("Informer")
    args = sampler._build_args(cfg, "Informer")
    if (args.enc_in, args.dec_in, args.c_out) != (1, 1, 1):
        raise ValueError("ETTh2 Informer config is no longer single-channel")

    set_seed(args.seed)
    model = sampler._build_model(args, "Informer", quiet=True)
    sampler._param_init(model, "Informer")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    torch.save([state], temporary)
    try:
        saved = torch.load(temporary, map_location="cpu")
        model.load_state_dict(saved[0], strict=True)
        old = torch.load(target, map_location="cpu")
        if len(old) != 1 or old[0]["enc_embedding.value_embedding.tokenConv.weight"].shape[1] != 7:
            raise ValueError("Original weight file is not the expected seven-channel initialization")
        target.rename(backup)
        temporary.rename(target)
    finally:
        if temporary.exists():
            temporary.unlink()

    print(f"Saved: {target}")
    print(f"Original preserved: {backup}")
    print(f"Seed: {args.seed}; channels: {args.enc_in}/{args.dec_in}/{args.c_out}")


if __name__ == "__main__":
    main()
