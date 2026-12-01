from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


METRICS = ("test_mae", "test_rmse", "test_mape")
HEADERS = ("MAE", "RMSE", "MAPE")
METHOD_ORDER = ("RealOnly", "Meta7", "Diffusion-TS", "TimeGAN", "TimeVAE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Format generator-comparison results with best/second-best marks."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--latex", type=Path)
    parser.add_argument("--digits", type=int, default=4)
    return parser.parse_args()


def ranks(rows: list[dict[str, str]]) -> dict[tuple[str, str], int]:
    result: dict[tuple[str, str], int] = {}
    for metric in METRICS:
        ordered = sorted(rows, key=lambda row: float(row[metric]))
        for rank, row in enumerate(ordered[:2], start=1):
            result[(row["generation_method"], metric)] = rank
    return result


def marked(value: str, rank: int | None, digits: int, kind: str) -> str:
    rendered = f"{float(value):.{digits}f}"
    if rank == 1:
        return f"**{rendered}**" if kind == "md" else rf"\textbf{{{rendered}}}"
    if rank == 2:
        return f"<u>{rendered}</u>" if kind == "md" else rf"\underline{{{rendered}}}"
    return rendered


def main() -> int:
    args = parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        source = [row for row in csv.DictReader(stream) if row["status"] == "OK"]

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in source:
        grouped[row["downstream_model"]].append(row)

    md = [
        "# ETTh1 generator comparison",
        "",
        "All metrics are lower-is-better. **Bold** is best and <u>underlined</u> is second best within each downstream model.",
        "",
        "| Downstream model | Generation method | MAE | RMSE | MAPE |",
        "|---|---|---:|---:|---:|",
    ]
    tex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Generator comparison on ETTh1. Lower is better. Best results are in bold and second-best results are underlined.}",
        r"\label{tab:etth1_generator_comparison}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Downstream model & Generation method & MAE & RMSE & MAPE \\",
        r"\midrule",
    ]

    models = sorted(grouped)
    for model_index, model in enumerate(models):
        rows = sorted(
            grouped[model],
            key=lambda row: METHOD_ORDER.index(row["generation_method"]),
        )
        row_ranks = ranks(rows)
        for row_index, row in enumerate(rows):
            method = row["generation_method"]
            md_values = [
                marked(row[metric], row_ranks.get((method, metric)), args.digits, "md")
                for metric in METRICS
            ]
            tex_values = [
                marked(row[metric], row_ranks.get((method, metric)), args.digits, "tex")
                for metric in METRICS
            ]
            md.append(f"| {model} | {method} | " + " | ".join(md_values) + " |")
            tex_model = model if row_index == 0 else ""
            tex.append(f"{tex_model} & {method} & " + " & ".join(tex_values) + r" \\")
        if model_index != len(models) - 1:
            tex.append(r"\midrule")

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    markdown_path = args.markdown or args.input.with_name("comparison_table.md")
    latex_path = args.latex or args.input.with_name("comparison_table.tex")
    markdown_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    latex_path.write_text("\n".join(tex), encoding="utf-8")
    print(markdown_path)
    print(latex_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
