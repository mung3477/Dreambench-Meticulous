import unittest

from PIL import Image, ImageChops

import post_verifier_fullpool_ladders as runner


class FullPoolLadderTest(unittest.TestCase):
    def test_normalizes_include_key(self):
        self.assertEqual(
            runner.normalize_include_key("All_Beauty/B000BBPSFA/variation_2"),
            "raw_meta_All_Beauty_B000BBPSFA_variation_2",
        )
        with self.assertRaises(ValueError):
            runner.normalize_include_key("bad/key")

    def test_pair_reconstruction_matches_evaluator_perturbation(self):
        ref = Image.new("RGB", (120, 80), (220, 230, 240))
        sdg = Image.new("RGB", (180, 100), (240, 230, 220))
        ref_bbox = [10, 15, 65, 105]
        sdg_bbox = [15, 30, 80, 155]
        for percent in (10, 20, 30):
            ref_crop, changed, full, meta = runner.reconstruct_pair(
                ref, sdg, ref_bbox, sdg_bbox, "variation.jpg", "product label", percent
            )
            sdg_geometry = runner.pilot.crop_eval.crop_expansion_geometry(sdg, sdg_bbox)
            clean_sdg = runner.pilot.crop_eval.extract_context_crop(sdg, sdg_bbox)
            expected = runner.pilot.crop_eval.apply_crop_perturbation(
                clean_sdg,
                runner.pilot.crop_eval.parse_crop_perturb_spec(f"occl-side-{percent}"),
                sdg_bbox,
                sdg_geometry,
                "variation.jpg",
                "product label",
            )
            self.assertIsNone(ImageChops.difference(expected, changed).getbbox())
            self.assertEqual(
                ImageChops.difference(sdg, full).getbbox(),
                (meta["full_rect"][0], meta["full_rect"][1], meta["full_rect"][2] + 1, meta["full_rect"][3] + 1),
            )
            self.assertEqual(ref_crop.size, runner.pilot.crop_eval.extract_context_crop(ref, ref_bbox).size)

    def test_missing_reference_box_uses_full_image_fallback(self):
        image = Image.new("RGB", (180, 100))
        self.assertEqual(runner.effective_ref_bbox(image, None), [0, 0, 100, 180])
        self.assertEqual(runner.effective_ref_bbox(image, [2, 3, 40, 50]), [2, 3, 40, 50])

    def test_three_rung_metrics_count_ties_in_denominator(self):
        scores = {
            "original": {"a": 0.9, "b": 0.5},
            "noised-0.625x": {"a": 0.6, "b": 0.5},
            "noised-0.25x": {"a": 0.3, "b": 0.1},
        }
        result = runner.ladder_metrics(scores)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["comparisons"], 6)
        self.assertAlmostEqual(result["pairwise_accuracy_pct"], 100 * 5 / 6)
        self.assertAlmostEqual(result["tie_rate_pct"], 100 / 6)
        self.assertEqual(result["zscore_curve"][0][0], 0.0)
        self.assertEqual(result["zscore_curve"][-1][0], 1.0)
        self.assertGreaterEqual(result["auc_z"], 0)
        self.assertLessEqual(result["auc_z"], 100)


if __name__ == "__main__":
    unittest.main()
