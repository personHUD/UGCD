"""Extract recoverable training history and rebuild the interrupted run plot."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "runs" / "20260922_etth1_lstm_last10_steps"
RESULT = RUN / "meta7" / "etth1" / "LSTM"
LOG = RUN / "runner.stdout.log"

META_RE = re.compile(
    r"\[Meta\] Epoch (\d+)/200: U=([0-9.eE+-]+) \| LR=([0-9.eE+-]+) "
    r"\| ValLoss .*?LSTM=([0-9.eE+-]+) \| C0=([0-9.eE+-]+) "
    r"C1=([0-9.eE+-]+) C2=([0-9.eE+-]+)"
)


def main() -> None:
    text = LOG.read_text(encoding="utf-8", errors="replace")
    training = []
    for match in META_RE.finditer(text):
        epoch, u, lr, val, c0, c1, c2 = match.groups()
        training.append({
            "epoch": int(epoch), "u": float(u), "lr": float(lr),
            "val_loss": float(val), "c0": float(c0),
            "c1": float(c1), "c2": float(c2),
        })
    if not training or training[-1]["epoch"] != 160:
        raise ValueError(f"unexpected recoverable log range: {len(training)} rows")

    snapshots = []
    for epoch in range(10, 201, 10):
        generated = np.load(RESULT / f"cond_opt_gen_epoch_{epoch}.npy", allow_pickle=False)
        mu = np.load(RESULT / f"cond_opt_mu_epoch_{epoch}.npy", allow_pickle=False)
        sigma = np.load(RESULT / f"cond_opt_sigma_epoch_{epoch}.npy", allow_pickle=False)
        snapshots.append({
            "epoch": epoch,
            "mu_norm": float(np.linalg.norm(mu)),
            "sigma_norm": float(np.linalg.norm(sigma)),
            "generated_mean": float(generated.mean()),
            "generated_std": float(generated.std()),
            "generated_min": float(generated.min()),
            "generated_max": float(generated.max()),
            "finite": bool(np.isfinite(generated).all()),
        })

    evaluation = json.loads((RESULT / "downstream_eval.json").read_text(encoding="utf-8"))
    horizons = json.loads(
        (RESULT / "downstream_horizons_epoch200.json").read_text(encoding="utf-8")
    )
    payload = {
        "training": training,
        "snapshots": snapshots,
        "evaluation": evaluation,
        "horizons": horizons,
        "notes": {
            "training_rows_recovered": 160,
            "training_rows_unavailable": "161-200",
            "reason": "Windows native access violation before buffered stdout and workbook were finalized",
            "epoch_200_snapshot_complete": True,
        },
    }
    (RESULT / "recovered_training_data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    epochs = [row["epoch"] for row in training]
    snapshot_epochs = [row["epoch"] for row in snapshots]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(epochs, [row["u"] for row in training], color="#2563EB", linewidth=1.4)
    axes[0, 0].axvspan(160, 200, color="#CBD5E1", alpha=0.35, label="log unavailable")
    axes[0, 0].set(xlim=(1, 200), title="Meta objective U", xlabel="Outer epoch", ylabel="U")
    axes[0, 0].legend(frameon=False)

    for key, label, color in (("c0", "C0", "#0F766E"), ("c1", "C1", "#D97706"), ("c2", "C2", "#7C3AED")):
        axes[0, 1].plot(epochs, [row[key] for row in training], label=label, color=color, linewidth=1.2)
    axes[0, 1].axvspan(160, 200, color="#CBD5E1", alpha=0.35)
    axes[0, 1].set(xlim=(1, 200), title="Cluster validation losses", xlabel="Outer epoch", ylabel="Loss")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].plot(snapshot_epochs, [row["mu_norm"] for row in snapshots], marker="o", color="#16A34A")
    axes[1, 0].set(title="Mu norm (saved snapshots)", xlabel="Outer epoch", ylabel="L2 norm")

    axes[1, 1].plot(snapshot_epochs, [row["sigma_norm"] for row in snapshots], marker="o", color="#EA580C")
    axes[1, 1].set(title="Sigma norm (saved snapshots)", xlabel="Outer epoch", ylabel="L2 norm")

    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    fig.suptitle("ETTh1 LSTM - last 10 inner steps second-order", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.01, "Per-epoch log is recoverable through epoch 160; saved snapshots are complete through epoch 200.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(RESULT / "cond_opt_training_history.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
