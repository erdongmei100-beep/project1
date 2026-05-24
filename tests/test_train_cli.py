import sys
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.train import parse_args  # noqa: E402


class TrainCliTests(unittest.TestCase):
    def test_parse_args_has_default_seed(self):
        args = parse_args(["--data", "data.yaml"])

        self.assertEqual(args.seed, 0)

    def test_parse_args_accepts_custom_seed(self):
        args = parse_args(["--data", "data.yaml", "--seed", "20260515"])

        self.assertEqual(args.seed, 20260515)


if __name__ == "__main__":
    unittest.main()
