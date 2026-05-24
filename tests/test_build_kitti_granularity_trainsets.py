import sys
import tempfile
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.build_kitti_granularity_trainsets import (  # noqa: E402
    build_split,
    copy_split_dataset,
)


class BuildKittiGranularityTrainsetsTests(unittest.TestCase):
    def test_build_split_is_deterministic_and_uses_requested_counts(self):
        stems = [f"sample_{idx:03d}" for idx in range(20)]

        first = build_split(stems, train_count=12, val_count=4, seed=123)
        second = build_split(stems, train_count=12, val_count=4, seed=123)

        self.assertEqual(first, second)
        self.assertEqual(sum(1 for split in first.values() if split == "train"), 12)
        self.assertEqual(sum(1 for split in first.values() if split == "val"), 4)
        self.assertEqual(sum(1 for split in first.values() if split == "test"), 4)
        self.assertEqual(set(first), set(stems))

    def test_copy_split_dataset_uses_variant_train_labels_and_master_eval_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            master = root / "master"
            variant = root / "variant"
            output = root / "output"
            for directory in [master / "images", master / "labels", variant / "labels"]:
                directory.mkdir(parents=True)

            for stem in ["a", "b", "c"]:
                (master / "images" / f"{stem}.png").write_bytes(b"image")
                (master / "labels" / f"{stem}.txt").write_text(f"master-{stem}\n", encoding="utf-8")
                (variant / "labels" / f"{stem}.txt").write_text(f"variant-{stem}\n", encoding="utf-8")

            copy_split_dataset(
                master_dataset=master,
                variant_labels=variant / "labels",
                output_dataset=output,
                split_map={"a": "train", "b": "val", "c": "test"},
                variant_name="low_anchor",
                overwrite=True,
            )

            self.assertEqual((output / "labels" / "train" / "a.txt").read_text(encoding="utf-8").strip(), "variant-a")
            self.assertEqual((output / "labels" / "val" / "b.txt").read_text(encoding="utf-8").strip(), "master-b")
            self.assertEqual((output / "labels" / "test" / "c.txt").read_text(encoding="utf-8").strip(), "master-c")
            self.assertTrue((output / "data.yaml").exists())


if __name__ == "__main__":
    unittest.main()
