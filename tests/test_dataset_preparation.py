"""Phase 9 dataset-preparation regression tests.

Covers, with actual execution (no mocks of the import/extraction logic):

  1. Importer compatibility for all 9 newly acquired WfCommons instances.
  2. Full-training curriculum: distinct-DAG generation, fingerprint
     uniqueness, and disjoint training/validation seed enforcement.
  3. Sub-workflow extraction reproducibility (same seed -> identical
     selected task IDs) for one of the new held-out datasets.
  4. Held-out test manifest consistency: every manifest entry marked
     "extracted" has a corresponding JSON file on disk, and within-instance
     size-pair overlaps are non-empty (since all sizes grow from the same
     connected region, overlap is structurally guaranteed and must be
     documented, not just claimed).

These tests do not touch Phase 1-7 datasets or results; they operate only on
the artifacts introduced by the Phase 9 dataset-preparation pass.
"""

import json
import unittest
from pathlib import Path

from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import extract_connected_subgraph
from train_full_ppo import build_curriculum, canonical_fingerprint, FULL_CONFIG_PATH


ACQUISITION_MANIFEST = Path("datasets/pegasus/additional/acquisition_manifest.json")
HELD_OUT_MANIFEST = Path("datasets/pegasus/held_out_test/held_out_test_manifest.json")
FULL_TRAINING_CONFIG = json.loads(FULL_CONFIG_PATH.read_text(encoding="utf-8"))


class TestAdditionalDatasetImportability(unittest.TestCase):
    """Task 2/3: every newly acquired dataset must import cleanly through
    the existing, unmodified WfCommons importer."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(ACQUISITION_MANIFEST.read_text(encoding="utf-8"))

    def test_manifest_has_nine_datasets_across_three_families(self):
        datasets = self.manifest["datasets"]
        self.assertEqual(len(datasets), 9)
        families = {d["family"] for d in datasets}
        self.assertEqual(families, {"montage", "epigenomics", "1000genome"})
        for family in families:
            count = sum(1 for d in datasets if d["family"] == family)
            self.assertGreaterEqual(count, 3, f"expected >=3 {family} instances")

    def test_all_additional_datasets_import_without_modification(self):
        for entry in self.manifest["datasets"]:
            path = Path(entry["local_path"])
            self.assertTrue(path.exists(), f"missing dataset file: {path}")
            imported = import_montage_workflow(path, resource_seed=7)
            self.assertGreater(len(imported.tasks), 0)

    def test_dataset_hashes_match_recorded_sha256(self):
        import hashlib
        for entry in self.manifest["datasets"]:
            path = Path(entry["local_path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"], f"hash mismatch for {path}")


class TestCurriculumUniquenessAndSeedSeparation(unittest.TestCase):
    """Task 1: the full-training curriculum must generate genuinely
    distinct workloads per episode and never collide with the reserved
    validation seed range."""

    def test_curriculum_consumes_full_training_config_stage_sizes(self):
        stages = FULL_TRAINING_CONFIG["curriculum"]["machine_readable_stages"]
        self.assertEqual(len(stages), 3)
        total_episodes = sum(s["episodes"] for s in stages)
        self.assertEqual(total_episodes, FULL_TRAINING_CONFIG["curriculum"]["total_episodes_per_seed"])

    def test_single_seed_curriculum_has_unique_fingerprints(self):
        episodes = build_curriculum(1234, config=FULL_TRAINING_CONFIG)
        self.assertEqual(len(episodes), FULL_TRAINING_CONFIG["curriculum"]["total_episodes_per_seed"])
        fingerprints = {canonical_fingerprint(tasks, deps) for (_, tasks, deps, _) in episodes}
        self.assertEqual(len(fingerprints), len(episodes), "duplicate workload detected within one seed")

    def test_cross_seed_curricula_have_unique_fingerprints(self):
        seeds = FULL_TRAINING_CONFIG["training_seeds"]
        all_fingerprints = []
        for seed in seeds:
            episodes = build_curriculum(seed, config=FULL_TRAINING_CONFIG)
            all_fingerprints.extend(
                canonical_fingerprint(tasks, deps) for (_, tasks, deps, _) in episodes
            )
        self.assertEqual(len(all_fingerprints), len(set(all_fingerprints)),
                          "duplicate workload detected across independent training seeds")

    def test_episode_seeds_never_collide_with_reserved_validation_range(self):
        lo, hi = FULL_TRAINING_CONFIG["curriculum"]["reserved_validation_seed_range"]
        for seed in FULL_TRAINING_CONFIG["training_seeds"]:
            episodes = build_curriculum(seed, config=FULL_TRAINING_CONFIG)
            for (name, _tasks, _deps, _delay) in episodes:
                episode_seed = int(name.rsplit("-", 1)[-1])
                self.assertFalse(lo <= episode_seed <= hi,
                                  f"episode seed {episode_seed} collides with reserved validation range")


class TestHeldOutExtractionReproducibility(unittest.TestCase):
    """Task 4: extraction must be reproducible (same source + seed + target
    size -> identical selected task IDs) and sub-workflow sizes from the
    same source instance must be documented as non-independent."""

    @classmethod
    def setUpClass(cls):
        cls.dataset_path = Path(
            "datasets/pegasus/additional/montage/montage-chameleon-2mass-005d-001.json"
        )
        cls.imported = import_montage_workflow(cls.dataset_path, resource_seed=7)

    def test_same_seed_and_size_reproduce_identical_selection(self):
        first = extract_connected_subgraph(self.imported, self.dataset_path, 20, seed=1)
        second = extract_connected_subgraph(self.imported, self.dataset_path, 20, seed=1)
        self.assertEqual(
            first.provenance.selected_task_ids, second.provenance.selected_task_ids
        )

    def test_held_out_manifest_entries_exist_on_disk(self):
        manifest = json.loads(HELD_OUT_MANIFEST.read_text(encoding="utf-8"))
        extracted_entries = [e for e in manifest["entries"] if e["status"] == "extracted"]
        self.assertGreater(len(extracted_entries), 0)
        for entry in extracted_entries:
            self.assertTrue(Path(entry["manifest_path"]).exists())

    def test_insufficient_task_instances_are_skipped_not_padded(self):
        manifest = json.loads(HELD_OUT_MANIFEST.read_text(encoding="utf-8"))
        skipped = [e for e in manifest["entries"] if e["status"] == "skipped_insufficient_tasks"]
        self.assertTrue(
            any(e["instance"] == "epigenomics-chameleon-hep-1seq-100k-001.json" and e["target_size"] == 50
                for e in skipped),
            "expected the 41-task Epigenomics instance to honestly skip the 50-task extraction",
        )

    def test_within_instance_size_overlap_is_documented(self):
        manifest = json.loads(HELD_OUT_MANIFEST.read_text(encoding="utf-8"))
        self.assertGreater(len(manifest["overlap_within_instance"]), 0,
                            "expected documented overlap between sub-workflow sizes of the same instance")


if __name__ == "__main__":
    unittest.main()
