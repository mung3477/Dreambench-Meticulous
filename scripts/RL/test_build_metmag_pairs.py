import json
import tempfile
import unittest
from pathlib import Path

from build_metmag_pairs import RUNGS, RATING, build


class PairBuilderTest(unittest.TestCase):
    def test_group_split_and_tie_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            samples, ratings, data = (root / x for x in ("samples", "ratings", "data"))
            ids = [f"cat/A{i}/variation_1" for i in range(5)] + ["cat/A0/variation_2"]
            include = root / "include.json"
            include.write_text(json.dumps(ids))
            tables = [{} for _ in RUNGS]
            for item in ids:
                cat, asin, variation = item.split("/")
                ref = data / f"raw_meta_{cat}" / asin / "reference.jpg"
                ref.parent.mkdir(parents=True, exist_ok=True)
                ref.touch()
                key = f"raw_meta_{cat}_{asin}_{variation}"
                for i, rung in enumerate(RUNGS):
                    directory = samples / rung / f"raw_meta_{cat}" / asin
                    directory.mkdir(parents=True, exist_ok=True)
                    (directory / "reference.jpg").touch()
                    (directory / f"{variation}.jpg").touch()
                    (directory / f"{variation}.txt").write_text("prompt")
                    tables[i][key] = 1.0 if asin == "A4" else float(i)
            for rung, table in zip(RUNGS, tables):
                path = ratings / rung / RATING
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(table))
            records, excluded, assignment = build(include, samples, ratings, data, 42)
            self.assertEqual(len(excluded), 1)
            self.assertEqual(len(records), 5)
            self.assertEqual(len(assignment), 4)
            self.assertEqual(len({r["split"] for r in records if r["subject_id"] == "cat/A0"}), 1)
            self.assertTrue(all(r["winner"]["score"] > r["loser"]["score"] for r in records))
            self.assertEqual(build(include, samples, ratings, data, 42), (records, excluded, assignment))
            (samples / RUNGS[0] / "raw_meta_cat" / "A0" / "variation_1.txt").unlink()
            with self.assertRaisesRegex(ValueError, "cat/A0/variation_1"):
                build(include, samples, ratings, data, 42)


if __name__ == "__main__":
    unittest.main()
