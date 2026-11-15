import importlib.util
import unittest
from pathlib import Path

from PIL import Image, ImageChops

spec = importlib.util.spec_from_file_location("pilot", Path(__file__).with_name("pilot_post_verifier.py"))
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


class PilotTest(unittest.TestCase):
    def test_reconstruction_uses_exact_evaluator_crop_and_mask(self):
        for size, bbox in [((120, 80), [5, 8, 60, 110]), ((640, 480), [0, 0, 400, 600])]:
            image = Image.new("RGB", size, "white")
            for pct in (10, 20, 30):
                clean, occluded, full, meta = pilot.reconstruct(image, bbox, "image.jpg", "label", pct)
                expected = pilot.crop_eval.apply_crop_perturbation(
                    clean, pilot.crop_eval.parse_crop_perturb_spec(f"occl-side-{pct}"), bbox,
                    pilot.crop_eval.crop_expansion_geometry(image, bbox), "image.jpg", "label")
                self.assertIsNone(ImageChops.difference(expected, occluded).getbbox())
                self.assertEqual(ImageChops.difference(image, full).getbbox(),
                                 (meta["full_rect"][0], meta["full_rect"][1], meta["full_rect"][2]+1, meta["full_rect"][3]+1))
                ox, oy, _, _ = meta["geometry"]["box"]
                scale = meta["geometry"]["scale"]
                cr, fr = meta["crop_rect"], meta["full_rect"]
                self.assertLessEqual(abs((ox + cr[0]/scale) - fr[0]), 1)
                self.assertLessEqual(abs((oy + cr[1]/scale) - fr[1]), 1)
                self.assertLessEqual(abs((ox + (cr[2]+1)/scale) - (fr[2]+1)), 1)
                self.assertLessEqual(abs((oy + (cr[3]+1)/scale) - (fr[3]+1)), 1)

    def response(self, finding, status):
        return '[{"title":"test part","findings":[{"detail":"part","verdict":"' + finding + '","evidence":"supported"}],"status":"' + status + '","visual_evidence":"supported"}]'

    def test_uncertain_preserves_original_score(self):
        result = pilot.parse_response(self.response("uncertain", "Uncertain"), .25, "Fair", "test part")
        self.assertTrue(result["uncertain"])
        self.assertEqual(result["revised_score"], .25)

    def test_textual_grade_is_rule_mapped(self):
        result = pilot.parse_response(self.response("generation_error", "Good"), .25, "Poor", "test part")
        self.assertEqual(result["revised_score"], .75)
        self.assertEqual(result["score_source"], "rule_mapped_textual_status")

    def test_numeric_grade_response_fails(self):
        with self.assertRaises(ValueError):
            pilot.parse_response('[{"title":"x","findings":[],"status":0.75,"visual_evidence":"x"}]', .5, "Fair", "x")

    def test_invalid_finding_fails(self):
        with self.assertRaises(ValueError):
            pilot.parse_response(self.response("visible_mismatch", "Good"), .5, "Fair", "test part")


if __name__ == "__main__":
    unittest.main()
