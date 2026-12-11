import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from evaluation.mot_predictions import convert
from evaluation.run_trackeval import evaluate, ground_truth_rows


class TrackingEvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.csv"
        self.predictions = self.root / "predictions.txt"
        self.gt = self.root / "gt.txt"
        self.source.write_text(
            "frame_id,track_id,class_name,confidence,x1,y1,x2,y2\n"
            "0,7,person,0.9,0,10,20,40\n"
            "1,7,person,0.8,1,10,21,40\n"
            "1,,person,0.7,40,9,65,41\n"
            "1,9,sports ball,0.6,4,8,7,11\n",
            encoding="utf-8",
        )
        self.gt.write_text("1,42,0,10,20,30,1,1,1\n2,42,1,10,20,30,1,1,1\n", encoding="utf-8")

    def test_export_keeps_original_ids_and_uses_one_based_mot_coordinates(self):
        self.assertEqual(convert(self.source, self.predictions, 2), 2)
        with self.predictions.open(newline="") as file:
            rows = [list(map(float, row)) for row in csv.reader(file)]
        self.assertEqual(rows, [[1, 7, 1, 11, 20, 30, .9, -1, -1, -1],
                                [2, 7, 2, 11, 20, 30, .8, -1, -1, -1]])

    def test_duplicate_ids_are_rejected(self):
        with self.source.open("a", encoding="utf-8") as file:
            file.write("0,7,person,0.9,2,10,20,40\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            convert(self.source, self.predictions, 2)

    def test_ignored_gt_is_rejected(self):
        self.gt.write_text("1,1,0,10,20,30,0,1,1\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no ignores"):
            list(ground_truth_rows(self.gt, 2, 0))

    def test_perfect_synthetic_track(self):
        convert(self.source, self.predictions, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(self.gt, self.predictions, self.root / "work", 2, gt_origin=0)
        for name in ("HOTA", "DetA", "AssA"):
            self.assertTrue((result["HOTA"][name] == 1).all())
        self.assertEqual(result["CLEAR"]["MOTA"], 1)
        self.assertEqual(result["CLEAR"]["IDSW"], 0)
        self.assertEqual(result["Identity"]["IDF1"], 1)
        self.assertTrue((self.root / "work/results/baseline/pedestrian_summary.txt").is_file())

    def test_synthetic_identity_change(self):
        source = self.source.read_text(encoding="utf-8").replace("1,7,person", "1,8,person")
        self.source.write_text(source, encoding="utf-8")
        convert(self.source, self.predictions, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(self.gt, self.predictions, self.root / "work", 2, gt_origin=0)
        self.assertEqual(result["CLEAR"]["IDSW"], 1)
        self.assertLess(result["Identity"]["IDF1"], 1)
        self.assertTrue((result["HOTA"]["AssA"] < 1).all())


if __name__ == "__main__":
    unittest.main()
