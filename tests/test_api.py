"""Unit tests for the public AsymSparse high-level API and self-contained imports."""
import json
from pathlib import Path
import unittest

import asymsparse
from asymsparse import AsymSparseSession, preset_config
from asymsparse.backends import _clustering
from asymsparse.engine.runtime import validate_config
from asymsparse.paths import cache_root


class PublicAPITests(unittest.TestCase):
    def test_standard_and_turbo_presets_validate(self):
        std = preset_config("standard", budget=0.15, dense_steps=10, prefix=512)
        validate_config(std)
        self.assertEqual(std["mask_refresh_every"], 1)
        self.assertEqual(std["q_regroup_every"], 1)
        self.assertEqual(std["grouping_algorithm"], "v5")
        self.assertEqual(std["compensation_algorithm"], "shared")

        turbo = preset_config("turbo", budget=0.15, dense_steps=10, prefix=512)
        validate_config(turbo)
        self.assertEqual(turbo["mask_refresh_every"], 0)
        self.assertEqual(turbo["mask_refresh_steps"], [10, 11, 12])
        self.assertEqual(turbo["q_regroup_steps"], [10, 11, 12])

    def test_invalid_preset_and_prefix_rejected(self):
        with self.assertRaises(ValueError):
            preset_config("invalid")
        with self.assertRaises(ValueError):
            preset_config("standard", prefix=100)

    def test_session_construction_and_reset(self):
        session = AsymSparseSession(preset="turbo", budget=0.15, dense_steps=10, prefix=512)
        self.assertEqual(session.prefix, 512)
        session.reset()

    def test_self_contained_clustering_plan(self):
        levels = _clustering.plan_splits(1024, 128)
        self.assertTrue(len(levels) >= 3)
        offs, szs, lefts = levels[-1]
        self.assertEqual(int(szs.sum()), 1024)
        self.assertTrue((lefts <= szs).all())

    def test_shipped_json_configs_parse_and_validate(self):
        cfg_dir = Path(__file__).resolve().parents[1] / "configs"
        for path in sorted(cfg_dir.glob("*.json")):
            data = json.loads(path.read_text())
            if data.get("model") != "ltx25":
                validate_config(dict(data))

    def test_cache_root_creatable(self):
        root = cache_root()
        self.assertTrue(root.exists())
        self.assertTrue(asymsparse.__version__)


if __name__ == "__main__":
    unittest.main()
