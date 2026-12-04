import unittest
import json
from pathlib import Path

from phase10_analyze import DELAYS, SIZES, VALIDATION_SEEDS, checkpoint_rank, development_workloads


class Phase10ValidationTests(unittest.TestCase):
    def test_completion_has_priority_over_makespan(self):
        complete = [{"completed": True, "makespan": 100}, {"completed": True, "makespan": 100}]
        incomplete = [{"completed": True, "makespan": 1}, {"completed": False, "makespan": 1}]
        self.assertGreater(checkpoint_rank(complete), checkpoint_rank(incomplete))
        faster = [{"completed": True, "makespan": 90}, {"completed": True, "makespan": 90}]
        self.assertGreater(checkpoint_rank(faster), checkpoint_rank(complete))

    def test_development_grid_is_fixed_and_excludes_held_out_sources(self):
        workloads = development_workloads()
        self.assertEqual(len(workloads), len(SIZES) * (2 * len(VALIDATION_SEEDS) + 1))
        self.assertEqual({w[1] for w in workloads}, {"synthetic", "montage_dev"})
        self.assertEqual(len({w[0] for w in workloads}), len(workloads))

    def test_documented_grid_matches_implementation(self):
        config = json.loads(Path("configs/phase10_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(config["synthetic"]["sizes"], list(SIZES))
        self.assertEqual(config["synthetic"]["seeds"], list(VALIDATION_SEEDS))
        self.assertEqual(config["observation_delays_seconds"], list(DELAYS))
        self.assertEqual(config["cases_per_policy"],
                         len(development_workloads()) * len(DELAYS))


if __name__ == "__main__":
    unittest.main()
