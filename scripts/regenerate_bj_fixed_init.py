"""Regenerate fixed BJ inner-loop initial states for the current configs."""

from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.meta7.engine import MetaCondOptSampler, set_seed  # noqa: E402


DATASET = "AirQuality(bj)"
MODELS = ("Informer", "LSTM", "TimesNet")
SEED = 3407


def main() -> int:
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = DATASET
    sampler.device = torch.device("cpu")
    base = ROOT / "artifacts" / "forecasters" / "validated" / DATASET / "base"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for model_name in MODELS:
        config = sampler._load_config(model_name)
        args = sampler._build_args(config, model_name)
        args.seed = SEED
        args.use_gpu = False
        set_seed(SEED)
        model = sampler._build_model(args, model_name, quiet=True)
        sampler._param_init(model, model_name)
        state = {key: value.detach().cpu().clone()
                 for key, value in model.state_dict().items()}

        target = base / f"rand_init_{model_name}.pth"
        if target.exists():
            backup = target.with_name(f"{target.stem}_incompatible_{stamp}.pth")
            shutil.copy2(target, backup)
            print(f"[BACKUP] {backup}")
        torch.save([state], target)

        check = sampler._build_model(args, model_name, quiet=True)
        check.load_state_dict(torch.load(target, map_location="cpu")[0], strict=True)
        print(f"[OK] {model_name}: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
