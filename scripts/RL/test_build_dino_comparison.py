import tempfile
import unittest
from pathlib import Path

from build_dino_comparison import rerank
from build_metmag_pairs import RUNGS


class DinoComparisonTest(unittest.TestCase):
    def test_reranking_preserves_split_and_rejects_ties(self):
        with tempfile.TemporaryDirectory() as temp:
            samples = Path(temp)
            row = {"id": "cat/A/variation_1", "subject_id": "cat/A", "split": "train",
                   "prompt": "hello", "original_reference": "/original"}
            tables = []
            for i, rung in enumerate(RUNGS):
                path = samples / rung / "raw_meta_cat" / "A"
                path.mkdir(parents=True)
                (path / "reference.jpg").touch()
                (path / "variation_1.jpg").touch()
                tables.append({"raw_meta_cat_A_variation_1": float(i)})
            result = rerank([row], samples, tables)[0]
            self.assertEqual(result["split"], "train")
            self.assertEqual(result["original_reference"], "/original")
            self.assertEqual(result["winner"]["rung"], RUNGS[2])
            self.assertEqual(result["loser"]["rung"], RUNGS[0])
            tables[1]["raw_meta_cat_A_variation_1"] = 2.0
            with self.assertRaisesRegex(ValueError, "tied DINO"):
                rerank([row], samples, tables)


if __name__ == "__main__":
    unittest.main()
