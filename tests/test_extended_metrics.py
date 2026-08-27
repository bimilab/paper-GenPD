"""CPU-side tests for extended GenPD metrics."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from scripts.compute_extended_metrics import (
    CONDITIONING_LENGTH,
    PREDICTION_HORIZON,
    farneback_constant_motion_rollout,
    farneback_history_baseline,
    farneback_two_frame_baseline,
    load_clip_manifest,
    median_velocity_from_transported_stack,
    persistence_rollout,
    transport_flow_to_final_coordinates,
    transported_median_velocity,
    warp_constant_flow,
)
from src.benchmark.metrics import (
    align_rollout_frames,
    compute_rollout_quality_metrics,
    read_video_frames_rgb,
)


class ExtendedMetricsTests(unittest.TestCase):
    """Validate frame alignment, baseline isolation, and flow direction."""

    def test_align_rollout_frames_uses_generated_frames_after_conditioning(self) -> None:
        generated = np.zeros((17, 4, 5, 3), dtype=np.uint8)
        ground_truth = np.zeros((8, 4, 5, 3), dtype=np.uint8)
        for index in range(17):
            generated[index] = index
        for index in range(8):
            ground_truth[index] = 100 + index

        predicted, aligned_gt = align_rollout_frames(
            generated,
            ground_truth,
            conditioning_length=9,
            prediction_horizon=8,
        )

        self.assertEqual(predicted.shape[0], 8)
        self.assertTrue(np.all(predicted[0] == 9))
        self.assertTrue(np.all(predicted[-1] == 16))
        self.assertTrue(np.all(aligned_gt[0] == 100))
        self.assertTrue(np.all(aligned_gt[-1] == 107))

    def test_persistence_repeats_only_final_conditioning_frame(self) -> None:
        conditioning = np.zeros((9, 3, 4, 3), dtype=np.uint8)
        conditioning[-2] = 17
        conditioning[-1] = 93
        predicted = persistence_rollout(conditioning, PREDICTION_HORIZON)
        self.assertEqual(predicted.shape[0], PREDICTION_HORIZON)
        self.assertTrue(np.all(predicted == 93))

    def test_warp_constant_flow_moves_image_in_expected_direction(self) -> None:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.rectangle(image, (18, 24), (30, 36), (255, 255, 255), -1)
        flow = np.zeros((64, 64, 2), dtype=np.float32)
        flow[..., 0] = 5.0
        predicted = warp_constant_flow(image, flow, 1)[0]

        before_x = np.argwhere(image[..., 0] > 128)[:, 1].mean()
        after_x = np.argwhere(predicted[..., 0] > 128)[:, 1].mean()
        self.assertGreater(after_x - before_x, 3.5)

    def test_farneback_translation_sanity_direction(self) -> None:
        previous = np.zeros((96, 96, 3), dtype=np.uint8)
        cv2.circle(previous, (34, 48), 12, (255, 255, 255), -1)
        transform = np.float32([[1, 0, 4], [0, 1, 0]])
        current = cv2.warpAffine(previous, transform, (96, 96), borderMode=cv2.BORDER_REPLICATE)
        conditioning = np.stack([previous, current], axis=0)

        predicted = farneback_constant_motion_rollout(conditioning, 1)[0]
        current_x = np.argwhere(current[..., 0] > 128)[:, 1].mean()
        predicted_x = np.argwhere(predicted[..., 0] > 128)[:, 1].mean()
        self.assertGreater(predicted_x - current_x, 2.0)

    def test_history_farneback_constant_translation_magnitude(self) -> None:
        frames = []
        base = np.zeros((96, 96, 3), dtype=np.uint8)
        cv2.rectangle(base, (24, 34), (45, 55), (255, 255, 255), -1)
        for index in range(CONDITIONING_LENGTH):
            transform = np.float32([[1, 0, index * 3], [0, 1, index]])
            frames.append(cv2.warpAffine(base, transform, (96, 96), borderMode=cv2.BORDER_REPLICATE))
        conditioning = np.stack(frames, axis=0)

        output = farneback_history_baseline(conditioning, 3).frames
        current_center = np.argwhere(conditioning[-1, ..., 0] > 128).mean(axis=0)[::-1]
        step_one_center = np.argwhere(output[0, ..., 0] > 128).mean(axis=0)[::-1]
        step_three_center = np.argwhere(output[2, ..., 0] > 128).mean(axis=0)[::-1]
        self.assertGreater(step_one_center[0] - current_center[0], 2.0)
        self.assertGreater(step_one_center[1] - current_center[1], 0.4)
        self.assertGreater(step_three_center[0] - step_one_center[0], 3.0)

    def test_history_aggregation_accelerating_translation_uses_documented_median(self) -> None:
        flows = []
        for displacement in range(1, CONDITIONING_LENGTH):
            flow = np.zeros((64, 64, 2), dtype=np.float32)
            flow[..., 0] = float(displacement)
            flows.append(flow)
        velocity, valid_counts = transported_median_velocity(flows)
        # For constant spatial fields, transport preserves the scalar history and
        # pixels with all eight valid candidates use the median of displacements 1..8.
        full_history = valid_counts == 8
        self.assertTrue(np.any(full_history))
        self.assertAlmostEqual(float(np.nanmedian(velocity[..., 0][full_history])), 4.5, places=5)

    def test_affine_expansion_sanity_does_not_invert_direction(self) -> None:
        frames = []
        base = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.circle(base, (64, 64), 14, (255, 255, 255), -1)
        for index in range(CONDITIONING_LENGTH):
            scale = 1.0 + index * 0.01
            matrix = cv2.getRotationMatrix2D((64, 64), index * 1.0, scale)
            matrix[:, 2] += (index * 1.5, 0)
            frames.append(cv2.warpAffine(base, matrix, (128, 128), borderMode=cv2.BORDER_REPLICATE))
        conditioning = np.stack(frames, axis=0)
        output = farneback_history_baseline(conditioning, 1).frames[0]
        current_x = np.argwhere(conditioning[-1, ..., 0] > 128)[:, 1].mean()
        predicted_x = np.argwhere(output[..., 0] > 128)[:, 1].mean()
        self.assertGreater(predicted_x - current_x, 0.5)

    def test_border_replicate_policy_is_deterministic(self) -> None:
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[:, 0] = (123, 123, 123)
        flow = np.zeros((16, 16, 2), dtype=np.float32)
        flow[..., 0] = 4.0
        output = warp_constant_flow(image, flow, 1)[0]
        self.assertTrue(np.all(output[:, 0] == (123, 123, 123)))
        self.assertTrue(np.all(output[:, -1] == (0, 0, 0)))

    def test_transport_represents_earlier_flow_in_final_coordinates(self) -> None:
        flows = []
        for _ in range(8):
            flow = np.zeros((16, 16, 2), dtype=np.float32)
            flow[..., 0] = 1.0
            flows.append(flow)
        transported, valid = transport_flow_to_final_coordinates(flows, 0)
        self.assertTrue(np.all(valid[:, 8:16]))
        self.assertAlmostEqual(float(np.nanmedian(transported[..., 0])), 1.0, places=5)

    def test_spatially_varying_transport_is_not_inverse_forward_sampling(self) -> None:
        height, width = 12, 20
        grid_x = np.arange(width, dtype=np.float32)[None, :]
        flow0 = np.zeros((height, width, 2), dtype=np.float32)
        flow0[..., 0] = 0.5 * grid_x
        flow1 = np.zeros_like(flow0)

        transported, valid = transport_flow_to_final_coordinates([flow0, flow1], 0)

        # Source x=4 advects to final x=6 and carries velocity 2.0.
        # The invalid inverse-forward approximation would sample F0 at x=6
        # instead, producing 3.0 for this same final pixel.
        self.assertTrue(bool(valid[6, 6]))
        self.assertAlmostEqual(float(transported[6, 6, 0]), 2.0, places=5)
        self.assertNotAlmostEqual(float(transported[6, 6, 0]), 3.0, places=3)

    def test_transport_marks_out_of_bounds_trajectories_as_holes(self) -> None:
        flow = np.zeros((8, 8, 2), dtype=np.float32)
        flow[..., 0] = 10.0
        transported, valid = transport_flow_to_final_coordinates([flow], 0)
        self.assertFalse(np.any(valid))
        self.assertTrue(np.all(np.isnan(transported)))

    def test_median_velocity_uses_zero_for_unassigned_holes(self) -> None:
        stack = np.full((2, 4, 4, 2), np.nan, dtype=np.float32)
        valid = np.zeros((2, 4, 4), dtype=bool)
        fallback = np.ones((4, 4, 2), dtype=np.float32) * 99.0
        velocity, valid_counts = median_velocity_from_transported_stack(stack, valid, fallback)
        self.assertTrue(np.all(valid_counts == 0))
        self.assertTrue(np.all(velocity == 0.0))

    def test_history_baseline_requires_conditioning_only(self) -> None:
        conditioning = np.zeros((CONDITIONING_LENGTH, 24, 24, 3), dtype=np.uint8)
        output = farneback_history_baseline(conditioning, PREDICTION_HORIZON)
        self.assertEqual(output.frames.shape, (PREDICTION_HORIZON, 24, 24, 3))

    def test_two_frame_farneback_regression_wrapper_matches_legacy_function(self) -> None:
        previous = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.rectangle(previous, (18, 22), (34, 38), (255, 255, 255), -1)
        current = cv2.warpAffine(previous, np.float32([[1, 0, 3], [0, 1, 0]]), (64, 64))
        conditioning = np.stack([previous, current], axis=0)
        legacy = farneback_constant_motion_rollout(conditioning, PREDICTION_HORIZON)
        wrapped = farneback_two_frame_baseline(conditioning, PREDICTION_HORIZON).frames
        self.assertTrue(np.allclose(legacy, wrapped))

    def test_quality_metrics_ssim_range_and_zero_mad_for_identical_frames(self) -> None:
        frames = np.full((8, 16, 16, 3), 128, dtype=np.uint8)
        metrics = compute_rollout_quality_metrics(frames, frames.copy())
        self.assertEqual(metrics["aggregate_rollout_mad"], 0.0)
        self.assertAlmostEqual(metrics["rollout_ssim"], 1.0, places=6)
        for item in metrics["mean_absolute_difference_by_step"]:
            self.assertGreaterEqual(item["ssim"], -1.0)
            self.assertLessEqual(item["ssim"], 1.0)

    def test_read_video_frames_rgb_roundtrip_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tiny.mp4"
            frames = [np.full((12, 14, 3), index * 20, dtype=np.uint8) for index in range(3)]
            imageio.mimsave(path, frames, fps=5, macro_block_size=1)
            decoded = read_video_frames_rgb(path)
        self.assertEqual(decoded.shape, (3, 12, 14, 3))
        self.assertEqual(decoded.dtype, np.uint8)

    def test_clip_manifest_loader_preserves_exact_clip_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            csv_path = root / "manifest.csv"
            fields = [
                "clip_id",
                "town",
                "source_image_dir",
                "fps",
                "sequence_start",
                "sequence_end",
                "resize_width",
                "resize_height",
                "clip_resolution",
                "cond_start",
                "cond_end",
                "cond_num_frames",
                "gt_start",
                "gt_end",
                "gt_num_frames",
                "conditioning_video",
                "ground_truth_video",
                "conditioning_frames_txt",
                "ground_truth_frames_txt",
                "meta_json",
            ]
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "clip_id": "clip_Town01_1_17_fps15_cond9_gt8_res256x160",
                        "town": "Town01",
                        "source_image_dir": str(root),
                        "fps": 15,
                        "sequence_start": 1,
                        "sequence_end": 17,
                        "resize_width": 256,
                        "resize_height": 160,
                        "clip_resolution": "256x160",
                        "cond_start": 1,
                        "cond_end": 9,
                        "cond_num_frames": 9,
                        "gt_start": 10,
                        "gt_end": 17,
                        "gt_num_frames": 8,
                        "conditioning_video": str(root / "conditioning.mp4"),
                        "ground_truth_video": str(root / "ground_truth.mp4"),
                        "conditioning_frames_txt": str(root / "conditioning.txt"),
                        "ground_truth_frames_txt": str(root / "gt.txt"),
                        "meta_json": str(root / "meta.json"),
                    }
                )
            records = load_clip_manifest(csv_path)
        self.assertIn("clip_Town01_1_17_fps15_cond9_gt8_res256x160", records)
        self.assertEqual(
            records["clip_Town01_1_17_fps15_cond9_gt8_res256x160"].logical_clip_id,
            "clip_Town01_1_17_fps15_cond9_gt8",
        )


if __name__ == "__main__":
    unittest.main()
