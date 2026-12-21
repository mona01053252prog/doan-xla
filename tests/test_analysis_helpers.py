import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from retina.data.prep import list_refuge2, load_refuge2_item
from retina.vessels.quality import assess_image_quality, image_quality_indicators
from retina.idrid.models import (
    extract_grading_features,
    grade_metrics,
    grading_paths,
    lesion_pixel_features,
)
from retina.idrid.outputs import save_idrid_visualizations
from retina.idrid.lesion_model import predict_lesion_mask
from retina.vessels.report import render_skeleton_topology, vessel_measurements
from retina.vessels.pipeline import (
    evaluate_baselines, evaluate_single_image_baselines,
    create_error_map,
    metrics,
    remove_small_components,
    segment_with_steps,
)
from retina.optic_disc.pipeline import compute_cdr_metrics, segment_od_oc_with_steps
from sklearn.ensemble import RandomForestClassifier


class AnalysisHelperTests(unittest.TestCase):
    def test_baseline_auc_and_precision(self):
        gt = np.zeros((64, 64), bool)
        gt[:, 29:34] = True
        rgb = np.repeat(np.where(gt, 20, 170).astype(np.uint8)[..., None], 3, axis=2)
        item = dict(rgb=rgb, gt=gt, fov=np.ones_like(gt))
        single = evaluate_single_image_baselines(**item)[0]
        batch = evaluate_baselines([item])["Green + CLAHE + Otsu"][0]
        self.assertEqual(single["AUC"], 1.0)
        self.assertEqual(batch["AUC"], single["AUC"])
        self.assertAlmostEqual(metrics(item["fov"], gt, gt, item["fov"])["Precision"], gt.mean())

    def test_metrics_for_perfect_prediction(self):
        target = np.array([[True, False], [False, True]])
        result = metrics(
            target,
            target,
            target.astype(float),
            np.ones(target.shape, dtype=bool),
        )
        self.assertEqual(result["Dice"], 1.0)
        self.assertEqual(result["IoU"], 1.0)
        self.assertEqual(result["AUC"], 1.0)

    def test_metrics_marks_undefined_rates_as_nan(self):
        empty = np.zeros((2, 2), dtype=bool)
        result = metrics(empty, empty, empty.astype(float), np.ones_like(empty))
        self.assertTrue(np.isnan(result["Sens"]))
        self.assertTrue(np.isnan(result["AUC"]))
        self.assertTrue(np.isnan(result["Dice"]))

    def test_metrics_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            metrics(
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.ones((3, 3)),
            )

    def test_small_component_removal_preserves_minimum_size(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[0, :3] = True
        mask[5, 5:10] = True
        mask[3, :4] = True
        mask[0, 5] = True
        mask[1, 6] = True
        result = remove_small_components(mask, min_size=4)
        self.assertEqual(int(result.sum()), 5)
        self.assertFalse(result[0, 0])
        self.assertFalse(result[3, 0])
        self.assertFalse(result[0, 5])
        self.assertFalse(result[1, 6])
        self.assertTrue(result[5, 5])

    def test_quality_indicators_use_only_valid_fov_pixels(self):
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        rgb[2:6, 2:6] = 100
        fov = np.zeros((8, 8), dtype=bool)
        fov[2:6, 2:6] = True
        result = image_quality_indicators(rgb, fov)
        self.assertEqual(result["brightness_mean"], 100.0)
        self.assertEqual(result["dark_pixel_percent"], 0.0)

    def test_saves_ground_truth_visualizations_without_changing_source(self):
        rgb = np.zeros((24, 36, 3), dtype=np.uint8)
        rgb[:, :, 1] = 100
        mask = np.zeros((24, 36), dtype=bool)
        mask[8:16, 10:20] = True

        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.jpg"
            Image.fromarray(rgb).save(source)
            original_bytes = source.read_bytes()
            item = {
                "id": "IDRiD_01",
                "image_path": source,
                "rgb": rgb,
                "masks": {"EX": mask},
            }
            saved = save_idrid_visualizations(
                item, "EX", "Hard exudates", Path(temp_dir) / "output"
            )

            self.assertEqual(source.read_bytes(), original_bytes)
            image_paths = [
                path for path in saved.values() if isinstance(path, Path)
            ]
            self.assertTrue(all(path.is_file() for path in image_paths))
            with Image.open(saved["ground_truth"]) as ground_truth:
                np.testing.assert_array_equal(
                    np.asarray(ground_truth), mask.astype(np.uint8) * 255
                )
            with Image.open(saved["figure"]) as figure:
                self.assertGreater(figure.width, rgb.shape[1])

    def test_grade_metrics_and_idrid_paths_use_official_splits(self):
        root = Path(__file__).resolve().parents[1] / "archive" / "Idrid2"
        training = grading_paths(root, "training")
        test = grading_paths(root, "test")
        self.assertEqual(len(training), 413)
        self.assertEqual(len(test), 103)
        self.assertEqual(grade_metrics([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])["macro_f1"], 1.0)

    def test_grading_features_are_finite(self):
        root = Path(__file__).resolve().parents[1] / "archive" / "Idrid2"
        item = grading_paths(root, "training")[0]
        features = extract_grading_features(item["image_path"])
        self.assertEqual(features.ndim, 1)
        self.assertTrue(np.all(np.isfinite(features)))

    def test_lesion_features_and_prediction_keep_image_geometry(self):
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rgb[4:20, 5:27] = [150, 100, 80]
        features = lesion_pixel_features(rgb)
        self.assertEqual(features.shape, (24, 32, 9))
        model = RandomForestClassifier(n_estimators=2, random_state=0)
        model.fit(
            np.array([
                np.zeros(9),
                np.ones(9),
                np.full(9, 0.2),
                np.full(9, 0.8),
            ]),
            np.array([0, 1, 0, 1]),
        )
        prediction = predict_lesion_mask(
            model, rgb, max_side=16, threshold=0.5
        )
        self.assertEqual(prediction.shape, (12, 16))
        self.assertFalse(prediction[0, 0])

    def test_segment_with_steps_and_error_map_preserve_shapes(self):
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        rgb[8:56, 8:56, 1] = 140
        rgb[20:44, 30:33, 1] = 40
        fov = np.zeros((64, 64), dtype=bool)
        fov[8:56, 8:56] = True
        gt = np.zeros((64, 64), dtype=bool)
        gt[20:44, 30:33] = True

        steps = segment_with_steps(rgb, fov, min_size=5, factor=0.4, normalize_scale=True)
        self.assertEqual(steps["final_mask"].shape, (64, 64))
        self.assertEqual(steps["vesselness"].shape, (64, 64))
        err = create_error_map(steps["final_mask"], gt, fov)
        self.assertEqual(err.shape, (64, 64, 3))

        meas, skel = vessel_measurements(gt, fov)
        self.assertIn("max_vessel_width_px", meas)
        self.assertIn("endpoint_count", meas)
        topo = render_skeleton_topology(skel, fov)
        self.assertEqual(topo.shape, (64, 64, 3))

        qa = assess_image_quality(rgb, fov)
        self.assertEqual(len(qa["assessments"]), 5)

    def test_refuge2_loader_and_od_oc_pipeline(self):
        root = Path(__file__).resolve().parents[1] / "archive" / "refuge2"
        items = list_refuge2(root, "train")
        self.assertEqual(len(items), 400)
        item = load_refuge2_item(items[0])
        self.assertTrue(item["gt_disc"].any())
        self.assertTrue(item["gt_cup"].any())
        res = segment_od_oc_with_steps(item["rgb"], item["fov"])
        self.assertEqual(res["pred_disc"].shape, item["rgb"].shape[:2])
        self.assertEqual(res["pred_cup"].shape, item["rgb"].shape[:2])
        cdr = compute_cdr_metrics(res["pred_disc"], res["pred_cup"])
        self.assertGreater(cdr["vCDR"], 0.0)
        self.assertLessEqual(cdr["vCDR"], 1.0)


if __name__ == "__main__":
    unittest.main()
