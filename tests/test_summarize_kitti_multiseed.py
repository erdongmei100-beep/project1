import csv
import sys
import tempfile
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.summarize_kitti_multiseed import summarize_multiseed_results  # noqa: E402


class SummarizeKittiMultiseedTests(unittest.TestCase):
    def _write_metrics(self, root: Path, seed: str, variant: str, rows: list[dict[str, float | str]]) -> None:
        seed_dir = root / f"kitti_granularity_seed{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        with (seed_dir / f"{variant}_test_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["variant", "image_id", "mask_iou", "boundary_iou", "hd95", "pred_pixels", "gt_pixels"],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow({"variant": variant, "pred_pixels": 10, "gt_pixels": 10, **row})

    def test_summarize_multiseed_results_writes_mean_std_and_paired_deltas(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "results"
            output = root / "multiseed"
            for seed in ["1", "2"]:
                self._write_metrics(
                    root,
                    seed,
                    "low_anchor",
                    [
                        {"image_id": "a", "mask_iou": 0.60, "boundary_iou": 0.20, "hd95": 30.0},
                        {"image_id": "b", "mask_iou": 0.70, "boundary_iou": 0.30, "hd95": 20.0},
                    ],
                )
                self._write_metrics(
                    root,
                    seed,
                    "high_anchor",
                    [
                        {"image_id": "a", "mask_iou": 0.70, "boundary_iou": 0.30, "hd95": 20.0},
                        {"image_id": "b", "mask_iou": 0.80, "boundary_iou": 0.40, "hd95": 10.0},
                    ],
                )

            summarize_multiseed_results(
                results_root=root,
                seeds=["1", "2"],
                variants=["low_anchor", "high_anchor"],
                output_dir=output,
                bootstrap_samples=100,
                bootstrap_seed=123,
            )

            summary = (output / "summary_mean_std.csv").read_text(encoding="utf-8-sig")
            deltas = (output / "paired_deltas.csv").read_text(encoding="utf-8-sig")
            ci = (output / "bootstrap_ci.csv").read_text(encoding="utf-8-sig")
            markdown = (output / "summary.md").read_text(encoding="utf-8")

            self.assertIn("high_anchor", summary)
            self.assertIn("high_anchor-low_anchor", deltas)
            self.assertIn("boundary_iou", ci)
            self.assertIn("HD95 improvement", markdown)


if __name__ == "__main__":
    unittest.main()
