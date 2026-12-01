"""Rebuild plots and a machine-readable recovery bundle for ETTh1/PatchTST."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "outputs" / "runs" / "20260922_etth1_patchtst_last10_steps" / "meta7" / "etth1" / "PatchTST"


def main() -> None:
    table = pd.read_excel(RESULT / "cond_opt_training_log.xlsx")
    if len(table) != 200 or int(table.iloc[-1]["Epoch"]) != 200:
        raise ValueError(f"training workbook is incomplete: rows={len(table)}")
    snapshots = []
    for epoch in range(10, 201, 10):
        gen = np.load(RESULT / f"cond_opt_gen_epoch_{epoch}.npy", allow_pickle=False)
        mu = np.load(RESULT / f"cond_opt_mu_epoch_{epoch}.npy", allow_pickle=False)
        sigma = np.load(RESULT / f"cond_opt_sigma_epoch_{epoch}.npy", allow_pickle=False)
        snapshots.append({"epoch": epoch, "mu_norm": float(np.linalg.norm(mu)),
                          "sigma_norm": float(np.linalg.norm(sigma)),
                          "generated_mean": float(gen.mean()), "generated_std": float(gen.std()),
                          "generated_min": float(gen.min()), "generated_max": float(gen.max()),
                          "finite": bool(np.isfinite(gen).all())})
    evaluation = json.loads((RESULT / "downstream_eval.json").read_text(encoding="utf-8"))
    horizons = json.loads((RESULT / "downstream_horizons_epoch200.json").read_text(encoding="utf-8"))
    payload = {"training": table.to_dict(orient="records"), "snapshots": snapshots,
               "evaluation": evaluation, "horizons": horizons,
               "notes": {"training_rows_recovered": 200, "epoch_200_snapshot_complete": True,
                         "original_exit": "0xC0000005 after outer training artifacts were finalized"}}
    (RESULT / "recovered_training_data.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    x = table["Epoch"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(x, table["U"], color="#2563EB", linewidth=1.4)
    axes[0, 0].set(title="Meta objective U", xlabel="Outer epoch", ylabel="U")
    for col, label, color in (("PatchTST_C0", "C0", "#0F766E"), ("PatchTST_C1", "C1", "#D97706"), ("PatchTST_C2", "C2", "#7C3AED")):
        axes[0, 1].plot(x, table[col], label=label, color=color, linewidth=1.2)
    axes[0, 1].set(title="Cluster validation losses", xlabel="Outer epoch", ylabel="Loss"); axes[0, 1].legend(frameon=False)
    sx = [r["epoch"] for r in snapshots]
    axes[1, 0].plot(sx, [r["mu_norm"] for r in snapshots], marker="o", color="#16A34A")
    axes[1, 0].set(title="Mu norm", xlabel="Outer epoch", ylabel="L2 norm")
    axes[1, 1].plot(sx, [r["sigma_norm"] for r in snapshots], marker="o", color="#EA580C")
    axes[1, 1].set(title="Sigma norm", xlabel="Outer epoch", ylabel="L2 norm")
    for ax in axes.flat: ax.grid(True, alpha=.25)
    fig.suptitle("ETTh1 PatchTST - last 10 inner steps second-order", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(RESULT / "cond_opt_training_history.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
