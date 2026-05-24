import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from run import _resolve_config_path, _resolve_fixed_roi_path, _resolve_output_dir  # noqa: E402


class RunConfigTests(unittest.TestCase):
    def test_output_root_from_config_is_used_for_experiment_runs(self):
        source = PROJECT_ROOT / "data" / "videos" / "0140100.mp4"
        output_dir = _resolve_output_dir({"root": "data/experiment_outputs/m3"}, source)

        self.assertEqual(output_dir, PROJECT_ROOT / "data" / "experiment_outputs" / "m3" / "0140100")

    def test_default_output_root_preserves_existing_behavior(self):
        source = PROJECT_ROOT / "data" / "videos" / "0140100.mp4"
        output_dir = _resolve_output_dir({}, source)

        self.assertEqual(output_dir, PROJECT_ROOT / "data" / "outputs" / "0140100")

    def test_fixed_roi_path_can_be_resolved_from_config(self):
        roi_path = _resolve_fixed_roi_path({"fixed": {"path": "data/rois/ec.json"}})

        self.assertEqual(roi_path, PROJECT_ROOT / "data" / "rois" / "ec.json")

    def test_config_path_without_yaml_suffix_resolves_existing_yaml_file(self):
        config_path = _resolve_config_path("configs/experiments/m2_dynamic_roi_stable_no_reconnect")

        self.assertEqual(
            config_path,
            PROJECT_ROOT / "configs" / "experiments" / "m2_dynamic_roi_stable_no_reconnect.yaml",
        )


if __name__ == "__main__":
    unittest.main()
