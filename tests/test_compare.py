import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ui.compare import differences, match_annotations


class ComparisonTests(unittest.TestCase):
    def test_same_id_in_two_splits_does_not_transfer_marks(self):
        with TemporaryDirectory() as root:
            train, test, mask_source = [Path(root) / v for v in ("train", "test", "source")]
            train.write_bytes(b"abc")
            test.write_bytes(b"def")
            mask_source.write_bytes(b"abc")
            entries = [dict(id="IDRiD_001", image_path=p) for p in (train, test)]
            ann = dict(id="IDRiD_03", image_path=mask_source)
            self.assertEqual(match_annotations(entries, [ann]), {train: ann})

    def test_percentage_point_direction(self):
        fields = [("Diện tích", "x", "%", "")]
        for a, b, expected in [(10, 12, "cao hơn 2 điểm phần trăm"),
                               (12, 10, "thấp hơn 2 điểm phần trăm"),
                               (10, 10, "Bằng nhau")]:
            self.assertIn(expected, differences(fields, {"x": a}, {"x": b})[0][3])
