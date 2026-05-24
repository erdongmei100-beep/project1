from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_VARIANTS = ("low_anchor", "mid_anchor", "high_anchor")
DEFAULT_SEEDS = ("20260515", "20260516", "20260517", "20260518", "20260519")
METRICS = ("mask_iou", "boundary_iou", "hd95")


def _read_variant_metrics(results_root: Path, seed: str, variant: str) -> pd.DataFrame:
    path = results_root / f"kitti_granularity_seed{seed}" / f"{variant}_test_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    required = {"image_id", *METRICS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    data = data[["image_id", *METRICS]].copy()
    data["seed"] = str(seed)
    data["variant"] = variant
    return data


def load_multiseed_metrics(results_root: Path, seeds: Iterable[str], variants: Iterable[str]) -> pd.DataFrame:
    frames = [_read_variant_metrics(Path(results_root), str(seed), variant) for seed in seeds for variant in variants]
    if not frames:
        raise ValueError("no seed metrics were loaded")
    return pd.concat(frames, ignore_index=True)


def summarize_mean_std(metrics: pd.DataFrame) -> pd.DataFrame:
    seed_means = metrics.groupby(["seed", "variant"], as_index=False)[list(METRICS)].mean()
    rows: list[dict[str, float | int | str]] = []
    for variant, group in seed_means.groupby("variant", sort=True):
        row: dict[str, float | int | str] = {
            "variant": variant,
            "seed_count": int(group["seed"].nunique()),
        }
        for metric in METRICS:
            values = group[metric].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _wide_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    wide = metrics.pivot_table(index=["seed", "image_id"], columns="variant", values=list(METRICS), aggfunc="first")
    wide.columns = [f"{variant}_{metric}" for metric, variant in wide.columns]
    return wide.reset_index()


def paired_deltas(metrics: pd.DataFrame, pairs: tuple[tuple[str, str], ...] | None = None) -> pd.DataFrame:
    variants = sorted(metrics["variant"].unique())
    if pairs is None:
        pairs = tuple((left, right) for left in variants for right in variants if left > right)
    wide = _wide_metrics(metrics)
    rows: list[dict[str, float | int | str]] = []
    for left, right in pairs:
        for metric in METRICS:
            left_col = f"{left}_{metric}"
            right_col = f"{right}_{metric}"
            if left_col not in wide.columns or right_col not in wide.columns:
                continue
            if metric == "hd95":
                values = wide[right_col] - wide[left_col]
                direction = "positive_means_left_lower_hd95"
            else:
                values = wide[left_col] - wide[right_col]
                direction = "positive_means_left_higher"
            finite = values.replace([math.inf, -math.inf], np.nan).dropna().astype(float)
            rows.append(
                {
                    "pair": f"{left}-{right}",
                    "metric": metric,
                    "direction": direction,
                    "count": int(len(finite)),
                    "mean_delta": float(finite.mean()) if len(finite) else float("nan"),
                    "std_delta": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
                    "median_delta": float(finite.median()) if len(finite) else float("nan"),
                    "positive_count": int((finite > 0).sum()),
                    "negative_count": int((finite < 0).sum()),
                    "zero_count": int((finite == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_ci(
    metrics: pd.DataFrame,
    pairs: tuple[tuple[str, str], ...] | None = None,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260519,
) -> pd.DataFrame:
    deltas = paired_deltas(metrics, pairs=pairs)
    wide = _wide_metrics(metrics)
    rng = np.random.default_rng(bootstrap_seed)
    rows: list[dict[str, float | str | int]] = []
    for _, delta_row in deltas.iterrows():
        left, right = str(delta_row["pair"]).split("-", 1)
        metric = str(delta_row["metric"])
        if metric == "hd95":
            values = wide[f"{right}_{metric}"] - wide[f"{left}_{metric}"]
            direction = "positive_means_left_lower_hd95"
        else:
            values = wide[f"{left}_{metric}"] - wide[f"{right}_{metric}"]
            direction = "positive_means_left_higher"
        finite = values.replace([math.inf, -math.inf], np.nan).dropna().to_numpy(dtype=float)
        if finite.size == 0:
            low = median = high = float("nan")
        else:
            indices = rng.integers(0, finite.size, size=(bootstrap_samples, finite.size))
            means = finite[indices].mean(axis=1)
            low, median, high = np.percentile(means, [2.5, 50.0, 97.5])
        rows.append(
            {
                "pair": delta_row["pair"],
                "metric": metric,
                "direction": direction,
                "bootstrap_samples": bootstrap_samples,
                "ci_low": float(low),
                "ci_median": float(median),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(rows)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _format_mean_std(row: pd.Series, metric: str) -> str:
    if metric == "hd95":
        return f"{row[f'{metric}_mean']:.2f} ± {row[f'{metric}_std']:.2f}"
    return f"{row[f'{metric}_mean']:.4f} ± {row[f'{metric}_std']:.4f}"


def write_summary_markdown(output_dir: Path, mean_std: pd.DataFrame, deltas: pd.DataFrame, ci: pd.DataFrame) -> None:
    lines = [
        "# KITTI Granularity Multi-Seed Summary",
        "",
        "## Mean ± Std Across Seeds",
        "",
        "| variant | seeds | Mask IoU | Boundary IoU | HD95 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in mean_std.sort_values("variant").iterrows():
        lines.append(
            f"| {row['variant']} | {int(row['seed_count'])} | "
            f"{_format_mean_std(row, 'mask_iou')} | "
            f"{_format_mean_std(row, 'boundary_iou')} | "
            f"{_format_mean_std(row, 'hd95')} |"
        )

    lines.extend(
        [
            "",
            "## Paired Delta Direction",
            "",
            "For Mask IoU and Boundary IoU, positive delta means the left variant is higher. "
            "For HD95 improvement, positive delta means the left variant has lower HD95.",
            "",
            "| pair | metric | mean delta | median delta | positive/total | 95% CI |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    ci_index = {(row["pair"], row["metric"]): row for _, row in ci.iterrows()}
    for _, row in deltas.iterrows():
        metric = str(row["metric"])
        label = "HD95 improvement" if metric == "hd95" else metric
        ci_row = ci_index[(row["pair"], row["metric"])]
        lines.append(
            f"| {row['pair']} | {label} | {float(row['mean_delta']):.4f} | "
            f"{float(row['median_delta']):.4f} | {int(row['positive_count'])}/{int(row['count'])} | "
            f"[{float(ci_row['ci_low']):.4f}, {float(ci_row['ci_high']):.4f}] |"
        )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_multiseed_results(
    results_root: Path,
    seeds: list[str],
    variants: list[str],
    output_dir: Path,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260519,
) -> None:
    metrics = load_multiseed_metrics(results_root=results_root, seeds=seeds, variants=variants)
    mean_std = summarize_mean_std(metrics)
    pairs = (("high_anchor", "low_anchor"), ("high_anchor", "mid_anchor"), ("mid_anchor", "low_anchor"))
    available_pairs = tuple(pair for pair in pairs if pair[0] in variants and pair[1] in variants)
    deltas = paired_deltas(metrics, pairs=available_pairs or None)
    ci = bootstrap_ci(metrics, pairs=available_pairs or None, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "all_frame_metrics.csv", metrics)
    _write_csv(output_dir / "summary_mean_std.csv", mean_std)
    _write_csv(output_dir / "paired_deltas.csv", deltas)
    _write_csv(output_dir / "bootstrap_ci.csv", ci)
    write_summary_markdown(output_dir, mean_std=mean_std, deltas=deltas, ci=ci)


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize KITTI granularity evaluation results across multiple seeds.")
    parser.add_argument("--results-root", type=Path, default=Path("docs/推论实验设计/results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_multiseed"),
    )
    parser.add_argument("--seeds", type=str, default=",".join(DEFAULT_SEEDS))
    parser.add_argument("--variants", type=str, default=",".join(DEFAULT_VARIANTS))
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260519)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = _split_csv(args.seeds)
    variants = _split_csv(args.variants)
    summarize_multiseed_results(
        results_root=args.results_root,
        seeds=seeds,
        variants=variants,
        output_dir=args.output_dir,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Multi-seed summary written to {args.output_dir}")


if __name__ == "__main__":
    main()
