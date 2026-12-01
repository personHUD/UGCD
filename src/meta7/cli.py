import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .registry import DATASETS, MODELS, PRESETS
from .runtime.paths import ProjectPaths
from TSlib.lib.dataloader import DEFAULT_SPLIT_METHOD, SPLIT_METHODS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Standalone Meta7 pipeline")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument(
        "--split-method", choices=SPLIT_METHODS, default=DEFAULT_SPLIT_METHOD,
        help="Data protocol: train_only_g is leakage-free; legacy reproduces the old split/scaler",
    )
    parser.add_argument(
        "--meta-inner-real-source", choices=("train", "train_g"), default="train",
        help="Real samples used by Meta7's inner predictor; train_g reproduces the old behavior",
    )
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--stage", choices=("vae", "ctd", "meta", "evaluate", "all"), default="meta")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", choices=("default", "debug", "memory-light"), default="default")
    parser.add_argument("--outer-epochs", type=int, default=200)
    parser.add_argument("--outer-early-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-scheduler", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--inner-epochs", type=int, default=1000)
    parser.add_argument(
        "--inner-diff-steps", type=int, default=-1,
        help="Keep second-order graphs for the final N inner mini-batch steps; <=0 keeps all steps",
    )
    parser.add_argument("--inner-batch-size", type=int, default=32)
    parser.add_argument(
        "--num-gen",
        type=float,
        default=1.0,
        help="Generated-sample multiplier relative to the generation training subset",
    )
    parser.add_argument(
        "--inline-evaluation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the built-in RealOnly vs Meta7 downstream evaluation after generation",
    )
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    return parser.parse_args(argv)


def _run_meta(paths, args, model, output):
    reference_noise = paths.root / "artifacts" / "reference_noise" / args.dataset / model
    run_noise = output / "meta7" / args.dataset / model / "noise"
    if reference_noise.exists() and not run_noise.exists():
        shutil.copytree(reference_noise, run_noise)
    outer_epochs = (min(args.outer_epochs, 2)
                    if args.profile == "debug" else args.outer_epochs)
    inner_epochs = (min(args.inner_epochs, 2)
                    if args.profile == "debug" else args.inner_epochs)
    save_gen_epochs = list(range(10, outer_epochs + 1, 10))
    cmd = [sys.executable, str(paths.root / "src" / "meta7" / "engine.py"),
           "--dataset", args.dataset,
           "--split_method", args.split_method,
           "--meta_inner_real_source", args.meta_inner_real_source,
           "--model_names", model, "--output_root", str(output / "meta7"),
           "--base_dir", str(paths.forecasters), "--device", args.device,
           "--outer_epoch", str(outer_epochs), "--inner_epochs", str(inner_epochs),
           "--inner_diff_steps", str(args.inner_diff_steps), "--inner_batch_size", str(args.inner_batch_size),
           "--num_gen", str(args.num_gen),
           "--evaluate_downstream", str(args.inline_evaluation).lower(),
           "--seed", str(args.seed), "--inner_reset", "false", "--fix_noise", "true",
           "--use_tsne", "false", "--grad_diag", "false", "--outer_early_stop",
           str(args.outer_early_stop).lower(), "--use_scheduler",
           str(args.use_scheduler).lower()]
    if save_gen_epochs:
        cmd.extend(("--save_gen_epochs", *(str(e) for e in save_gen_epochs)))
    if args.resume:
        cmd.extend(("--resume", str(args.resume)))
    component_ctd = output / "components" / args.dataset / "ctd" / "checkpoint" / "CTD_Mamba_best.pth"
    if component_ctd.exists():
        cmd.extend(("--ctd_checkpoint", str(component_ctd)))
    else:
        validated_ctd = paths.root / "artifacts" / "ctd" / args.dataset / "CTD_Mamba_best.pth"
        if validated_ctd.exists():
            cmd.extend(("--ctd_checkpoint", str(validated_ctd)))
    return cmd


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        print(json.dumps({"datasets": DATASETS, "models": MODELS, "presets": PRESETS}, ensure_ascii=False, indent=2))
        return 0
    if not args.dataset:
        raise SystemExit("--dataset is required")

    paths = ProjectPaths.discover()
    models = tuple(args.models or PRESETS.get(args.preset or "all", MODELS))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_slug = args.dataset.replace("(", "_").replace(")", "").replace(" ", "_")
    output_group = "scratch" if args.dry_run else "runs"
    output = (args.output or paths.outputs / output_group /
              f"{stamp}_{dataset_slug}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "layout_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "split_method": args.split_method,
        "meta_inner_real_source": args.meta_inner_real_source,
        "generation_condition_source": "train_g",
        "models": list(models),
        "stage": args.stage,
        "profile": args.profile,
        "seed": args.seed,
        "num_gen": args.num_gen,
        "inline_evaluation": args.inline_evaluation,
        "dry_run": args.dry_run,
        "directories": {"components": "components/", "meta7": "meta7/<dataset>/<model>/", "status": "status.json"},
    }
    (output / "run.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    records = []

    if args.stage in ("vae", "ctd", "all"):
        from .pipeline.components import train_component
        stages = ("vae", "ctd") if args.stage == "all" else (args.stage,)
        for stage in stages:
            if not args.dry_run:
                train_component(
                    paths.root, args.dataset, stage, output, args.seed,
                    split_method=args.split_method,
                )

    if args.stage in ("meta", "all"):
        for model in models:
            cmd = _run_meta(paths, args, model, output)
            record = {"model": model, "command": cmd, "state": "dry-run" if args.dry_run else "running"}
            records.append(record)
            print("[RUN]", subprocess.list2cmdline(cmd))
            if not args.dry_run:
                result = subprocess.run(cmd, cwd=paths.root)
                record.update(state="completed" if result.returncode == 0 else "failed", exit_code=result.returncode)
                if result.returncode and args.stop_on_error:
                    break
            (output / "status.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.stage == "evaluate":
        raise SystemExit("Use a generated Meta7 run; evaluation is included at the end of each meta stage.")
    return 0 if all(r.get("state") != "failed" for r in records) else 1
