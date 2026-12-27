#!/usr/bin/env python3
"""Unit tests for the CPU-only spatial patch-swap builder."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from analyze_spatial_bbox_sizes import quantile
from build_spatial_patch_swap import (
    _overlay_pair_from_source,
    build,
    evaluator_cache_key,
    matched_targets,
    stable_rng,
)


def make_args(root: Path, limit, extend_existing=False, reuse_existing=False):
    return type("Args", (), {
        "ref_dir": str(root / "assets" / "data" / "amzn"),
        "rubrics_dir": str(root / "assets" / "rubrics" / "amzn-fine"),
        "bbox_cache": str(root / "cache.json"),
        "output_dir": str(root / "spatial-patch-swap_2026-11-15"),
        "max_area_fraction": 0.1, "seed": 42, "categories": None, "asins": None,
        "limit": limit, "reuse_existing": reuse_existing, "extend_existing": extend_existing,
    })()


def make_fixture(root: Path, asins=("ITEM1", "ITEM2")) -> dict:
    """Creates one eligible reference per ASIN (two small disjoint targets each)."""
    ref_dir = root / "assets" / "data" / "amzn"
    rubric_dir = root / "assets" / "rubrics" / "amzn-fine"
    cache = {}
    for index, asin in enumerate(asins):
        ref_path = ref_dir / "raw_meta_Test" / asin / "reference.jpg"
        rubric_path = rubric_dir / "raw_meta_Test" / f"{asin}.json"
        ref_path.parent.mkdir(parents=True)
        rubric_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (20, 10), "gray")
        image.paste("red", (1, 1, 5, 5))
        image.paste("blue", (12, 1, 16, 5))
        image.save(ref_path)
        titles = ["red detail", "blue detail"]
        rubric_path.write_text(json.dumps([{"title": t} for t in titles]), encoding="utf-8")
        key = evaluator_cache_key(f"assets/data/amzn/raw_meta_Test/{asin}/reference.jpg", titles)
        cache[key] = [
            {"bbox": [1, 1, 5, 5], "label": titles[0]},
            {"bbox": [1, 12, 5, 16], "label": titles[1]},
        ]
    cache_path = root / "cache.json"
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return {"cache_path": cache_path, "asins": list(asins)}


class PatchSwapTests(unittest.TestCase):
    def test_quantile_uses_linear_interpolation(self):
        self.assertAlmostEqual(quantile([0.0, 0.1, 0.2, 0.3], 0.75), 0.225)

    def test_cache_key_uses_evaluator_portable_key(self):
        rel = "assets/data/amzn/raw_meta_Test/ITEM/reference.jpg"
        self.assertEqual(
            evaluator_cache_key(rel, ["second", "first"]),
            evaluator_cache_key(rel, ["first", "second"]),
        )

    def test_matches_small_rubric_boxes_and_rejects_large_or_overlapping(self):
        rubrics = [{"title": "small A"}, {"title": "small B"}, {"title": "whole object"}]
        boxes = [
            {"bbox": [1, 1, 4, 4], "label": "small A"},
            {"bbox": [5, 5, 8, 8], "description": "small B: component"},
            {"bbox": [0, 0, 10, 10], "label": "whole object"},
        ]
        targets = matched_targets(rubrics, boxes, 10, 10, 0.2)
        self.assertEqual([t["title"] for t in targets], ["small A", "small B"])

    def test_overlay_keeps_native_size_and_replaces_destination_pixels(self):
        image = Image.new("RGB", (10, 8), "black")
        for x in range(2):
            for y in range(2):
                image.putpixel((x, y), (255, 0, 0))
        for x in range(5, 9):
            for y in range(2, 6):
                image.putpixel((x, y), (0, 0, 255))
        result = image.copy()
        _overlay_pair_from_source(image, result, (0, 0, 2, 2), (5, 2, 9, 6))
        self.assertEqual(result.getpixel((6, 3)), (255, 0, 0))  # 2x2 patch centered on B
        self.assertEqual(result.getpixel((5, 2)), (0, 0, 255))  # no resize to fill B's 4x4 bbox
        self.assertEqual(result.getpixel((0, 0)), (0, 0, 255))  # B patch overlays destination A
        self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))  # clean source remains unchanged

    def test_rng_is_stable_per_seed_and_sample(self):
        self.assertEqual(stable_rng(42, "a").random(), stable_rng(42, "a").random())
        self.assertNotEqual(stable_rng(42, "a").random(), stable_rng(42, "b").random())

    def test_build_writes_evaluator_pair_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root, asins=("ITEM1",))
            pairs, manifest = build(make_args(root, limit=None))
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["category"], "raw_meta_Test")
            self.assertEqual(pairs[0]["rubric_key"], "ITEM1")
            self.assertEqual(manifest[0]["status"], "created")
            self.assertTrue(Path(pairs[0]["sdg_image"]).is_file())
            out_dir = Path(pairs[0]["sdg_image"]).parents[2]
            self.assertTrue((out_dir / "pairs.json").is_file())
            self.assertTrue((out_dir / "run_config.json").is_file())
            reused_pairs, _ = build(make_args(root, limit=None, reuse_existing=True))
            self.assertEqual(reused_pairs, pairs)

    def test_build_extends_existing_artifacts_without_resaving(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            first_pairs, _ = build(make_args(root, limit=1))
            self.assertEqual(len(first_pairs), 1)
            first_image = Path(first_pairs[0]["sdg_image"])
            first_bytes = first_image.read_bytes()

            extended_pairs, extended_manifest = build(make_args(root, limit=10, extend_existing=True))
            self.assertEqual(len(extended_pairs), 2)
            self.assertEqual(extended_pairs[0], first_pairs[0])
            self.assertEqual(first_image.read_bytes(), first_bytes)  # prefix kept byte-identical
            self.assertTrue(Path(extended_pairs[1]["sdg_image"]).is_file())
            created = [m for m in extended_manifest if m.get("status") == "created"]
            self.assertEqual(len(created), 2)
            run_config = json.loads((root / "spatial-patch-swap_2026-11-15" / "run_config.json").read_text())
            self.assertEqual(run_config["limit"], 10)

            with self.assertRaises(ValueError):
                build(make_args(root, limit=10, extend_existing=True))  # limit must strictly grow

    def test_reuse_and_extend_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            build(make_args(root, limit=1))
            with self.assertRaises(ValueError):
                build(make_args(root, limit=10, reuse_existing=True, extend_existing=True))

    def test_build_extends_to_unlimited_covers_every_eligible_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fixture(root)
            first_pairs, _ = build(make_args(root, limit=1))
            extended_pairs, _ = build(make_args(root, limit=None, extend_existing=True))
            self.assertEqual(len(extended_pairs), 2)  # every eligible reference in the fixture
            self.assertEqual(extended_pairs[0], first_pairs[0])
            run_config = json.loads((root / "spatial-patch-swap_2026-11-15" / "run_config.json").read_text())
            self.assertIsNone(run_config["limit"])
            with self.assertRaises(ValueError):  # an unlimited set cannot be extended further
                build(make_args(root, limit=10, extend_existing=True))


if __name__ == "__main__":
    unittest.main()
