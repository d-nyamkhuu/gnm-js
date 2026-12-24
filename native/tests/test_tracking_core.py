"""Face ROI, engines, fitter, post-processing and the headless SDK."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _support as S  # noqa: I001  (must come first: installs the TensorRT stand-ins)
import cv2
import numpy as np

import gnm_tracker.tracker as sdk
from gnm_tracker.app import face_roi, paths
from gnm_tracker.app.gnm_fitter import GnmLandmarkFitter, GnmLandmarkModel
from gnm_tracker.app.imageio import read_image_bgr
from gnm_tracker.app.openxr_mapper import OpenXRIdx, OpenXRSignalPostprocessor
from gnm_tracker.app.trt_glr import GlrTrtEngine
from gnm_tracker.app.trt_gmr import GmrTrtEngine

DATA_DIR = S.REPO_ROOT / "public/data"


def make_engine(cls, *args):
    """Build an engine class on top of `FakeRunner` instead of TensorRT."""
    fake = type(cls.__name__, (cls,), {k: v for k, v in S.FakeRunner.__dict__.items() if not k.startswith("__")})
    with mock.patch("gnm_tracker.app.trt_runtime.TrtBaseRunner.__init__", S.FakeRunner.__init__):
        return fake(*args)


class FaceRoiTests(unittest.TestCase):
    def make(self, boxes, **kw):
        with mock.patch.object(face_roi.FaceRoiTracker, "_init_yunet", lambda s, *_: setattr(s, "_yunet", object())):
            roi = face_roi.FaceRoiTracker(**kw)
        self.calls = 0

        def detect(_img):
            self.calls += 1
            return boxes[min(self.calls - 1, len(boxes) - 1)]

        roi._detect_largest_face = detect
        return roi

    IMG = np.full((400, 600, 3), 90, np.uint8)
    BOX = (100.0, 100.0, 100.0, 100.0)

    def test_no_face_gives_no_crop(self):
        for static in (False, True):
            self.assertEqual(self.make([None]).crop(self.IMG, static_image=static), (None, None))

    def test_lost_face_is_dropped_quickly_and_found_again_at_once(self):
        roi = self.make([self.BOX] + [None] * 4 + [(400.0, 200.0, 100.0, 100.0)])
        boxes = [roi.crop(self.IMG)[1] for _ in range(12)]
        first = boxes[0]
        held = [b for b in boxes if b == first]
        self.assertLessEqual(len(held), 2 + face_roi.MAX_MISSES)
        self.assertIn(None, boxes)
        # Detected on the very next frame, exactly on the new face (no gliding across).
        self.assertEqual(boxes[boxes.index(None) + 1][:2], (380, 180))

    def test_static_images_do_not_touch_stream_state(self):
        roi = self.make([self.BOX, (120.0, 100.0, 100.0, 100.0), (400.0, 200.0, 80.0, 80.0)])
        roi.crop(self.IMG)
        before = roi._smooth, roi._frame_idx, roi._miss_count
        self.assertEqual(roi.crop(self.IMG, static_image=True)[1][:2], (100, 80))
        self.assertEqual(roi.crop(self.IMG, static_image=True)[1][2], 112)
        self.assertEqual((roi._smooth, roi._frame_idx, roi._miss_count), before)

    def test_missing_detector_is_a_clear_error(self):
        with mock.patch.object(face_roi.FaceRoiTracker, "_init_haar", lambda s, p: p.append("no Haar cascade")):
            with self.assertRaisesRegex(face_roi.FaceDetectorUnavailable, "gnm-tracker setup"):
                face_roi.FaceRoiTracker(yunet_path=Path("missing.onnx"))

    @unittest.skipIf(hasattr(cv2, "CascadeClassifier"), "OpenCV 4 still has Haar")
    def test_opencv5_without_yunet_does_not_crash_on_haar(self):
        with self.assertRaisesRegex(face_roi.FaceDetectorUnavailable, "no Haar cascade"):
            face_roi.FaceRoiTracker(yunet_path=Path("missing.onnx"))


class PathTests(unittest.TestCase):
    def test_non_ascii_image_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "тест_зураг.png"
            p.write_bytes(cv2.imencode(".png", np.full((8, 9, 3), 7, np.uint8))[1].tobytes())
            self.assertEqual(read_image_bgr(p).shape, (8, 9, 3))
            bad = Path(d) / "bad.jpg"
            bad.write_bytes(b"not an image")
            with self.assertRaises(ValueError):
                read_image_bgr(bad)
        with self.assertRaises(FileNotFoundError):
            read_image_bgr("nope.jpg")

    def test_data_dir_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            for name in paths.GNM_DATA_FILES:
                (Path(d) / name).write_bytes(b"x")
            self.assertEqual(paths.resolve_gnm_data_dir(d), Path(d))
            with mock.patch.dict(os.environ, {paths.GNM_DATA_DIR_ENV: d}):
                self.assertEqual(paths.resolve_gnm_data_dir(), Path(d))
            with mock.patch.dict(os.environ, {paths.GNM_DATA_DIR_ENV: str(Path(d) / "wrong")}):
                with self.assertRaisesRegex(FileNotFoundError, "wrong"):
                    paths.resolve_gnm_data_dir()


class PostprocessorTests(unittest.TestCase):
    def test_stills_are_independent(self):
        z = np.zeros(3, np.float32)

        def weights(jaw, tongue):
            w = np.zeros(68, np.float32)
            w[OpenXRIdx.JAW_DROP], w[OpenXRIdx.TONGUE_OUT] = jaw, tongue
            return w

        alone = OpenXRSignalPostprocessor().process(weights(0.6, 0.9), z, z, static_image=True)
        post = OpenXRSignalPostprocessor()
        for _ in range(3):
            post.process(weights(0.4, 0.0), z, z)  # stream frames
        post.process(weights(0.1, 0.0), z, z, static_image=True)
        np.testing.assert_array_equal(post.process(weights(0.6, 0.9), z, z, static_image=True), alone)


def project(model, yaw_deg=0.0, eye_yaw_deg=0.0, w=640, h=480, x=0.0, identity=None, expression=None, depth=None):
    """Landmarks of the head (template unless given coefficients) at 0.7 m, in w x h pixels."""
    joints, verts = model.template_joints.copy(), model.template_vertices.copy()
    if identity is not None:
        verts += np.tensordot(identity, model.identity_basis, axes=(0, 0))
        joints += np.tensordot(identity, model.joint_identity_basis, axes=(0, 0))
    if depth is not None:
        verts[:, 2] += depth
    if expression is not None:
        verts += np.tensordot(expression, model.expression_basis, axes=(0, 0))
    for eye, j in ((model.left_eye, 2), (model.right_eye, 3)):
        verts[eye] = (verts[eye] - joints[j]) @ S.rot_y(eye_yaw_deg).T + joints[j]
    p = (verts - joints[1]) @ S.rot_y(yaw_deg).T
    f, z = 1.15 * max(w, h), 0.7 - p[:, 2]
    return np.stack([w / 2 + f * (p[:, 0] + x) / z, h / 2 - f * p[:, 1] / z], axis=1).astype(np.float32)


@unittest.skipUnless((DATA_DIR / "gnm_v4_landmarks.bin").exists(), "landmark basis not present")
class FitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = GnmLandmarkModel(DATA_DIR)
        cls.sig = np.full(729, 1.0, np.float32)

    def fit(self, fitter, lm, static, w=640, h=480):
        return fitter.fit(lm, self.sig, w, h, static_refine=static, temporal_smoothness=0.0 if static else 0.25)

    def test_photo_result_does_not_depend_on_earlier_images(self):
        a, b = project(self.model, 25), project(self.model, -10, 8)
        alone = self.fit(GnmLandmarkFitter(self.model), b, True)
        fitter = GnmLandmarkFitter(self.model)
        for _ in range(4):
            self.fit(fitter, a, False)
        self.fit(fitter, a, True)
        after = self.fit(fitter, b, True)
        np.testing.assert_array_equal(after.pca_expression_383, alone.pca_expression_383)
        np.testing.assert_array_equal(after.head_rotvec, alone.head_rotvec)
        np.testing.assert_array_equal(after.left_eye_rotvec, alone.left_eye_rotvec)

    def test_zero_pose_survives_photos(self):
        fitter = GnmLandmarkFitter(self.model)
        self.assertFalse(fitter.calibrate_neutral())  # nothing tracked yet
        lm = project(self.model, 20, 6)
        self.assertGreater(abs(np.degrees(self.fit(fitter, lm, True).head_rotvec[1])), 15)
        self.assertTrue(fitter.calibrate_neutral())
        for _ in range(2):
            r = self.fit(fitter, lm, True)
            np.testing.assert_allclose(r.head_rotvec, 0, atol=1e-3)
            np.testing.assert_allclose(r.left_eye_rotvec, 0, atol=1e-3)
        fitter.reset(keep_neutral=True)
        np.testing.assert_allclose(self.fit(fitter, lm, True).head_rotvec, 0, atol=1e-3)
        fitter.reset()
        self.assertGreater(abs(np.degrees(self.fit(fitter, lm, True).head_rotvec[1])), 15)

    def test_new_person_is_detected_without_a_gap(self):
        rng = np.random.default_rng(3)
        k_id, k_ex = self.model.k_identity, self.model.k_expression
        person_a, person_b = rng.normal(0, 1.0, (2, k_id)).astype(np.float32)
        # Real faces are not exactly in the model. Depth errors like these hardly show from the
        # front, but raise the fit error of the same person once the head is turned.
        depth = rng.normal(0, 0.004, self.model.num_landmarks).astype(np.float32)
        resets = []

        def run(fitter, frames, identity, yaw=0.0, expression=0.0):
            """Fit noisy frames with changing expressions; return the frame of the first reset."""
            first = None
            for i in range(frames):
                # A new random expression every 10 frames, eased in and out
                if i % 10 == 0:
                    target = rng.normal(0, expression, k_ex).astype(np.float32) if expression else None
                ex = target * np.sin(np.pi * (i % 10) / 10) if target is not None else None
                lm = project(self.model, yaw, identity=identity, expression=ex, depth=depth)
                before = len(resets)
                self.fit(fitter, lm + rng.normal(0, 0.4, lm.shape).astype(np.float32), False)
                if len(resets) > before and first is None:
                    first = i
            return first

        def calibrated():
            fitter = GnmLandmarkFitter(self.model)
            original = fitter.reset
            fitter.reset = lambda **kw: (resets.append(kw), original(**kw))
            self.assertIsNone(run(fitter, 100, person_a, expression=0.5))
            fitter.calibrate_neutral()
            return fitter

        self.assertIsNone(run(calibrated(), 200, person_a, expression=1.0))  # strong expressions
        self.assertIsNone(run(calibrated(), 200, person_a, yaw=40, expression=0.5))  # head turned

        fitter = calibrated()
        self.assertEqual(run(fitter, 60, person_b), 45)  # applied by the fit after 45 bad frames
        self.assertEqual(resets[-1], {"keep_neutral": True})
        self.assertIsNotNone(fitter.export_neutral())
        self.assertIsNone(run(fitter, 150, person_b, expression=0.5))  # settles on the new person

        fitter = calibrated()
        fitter.notify_tracking_lost()
        self.assertEqual(run(fitter, 30, person_b), 12)

    def test_glr_fits_in_full_image_pixels(self):
        """A frontal face at the image edge stays frontal; fitted in its crop it looks turned."""
        eng = make_engine(GlrTrtEngine, Path("glr.engine"), DATA_DIR)
        w, h = 1280, 720
        lm = project(self.model, 0, w=w, h=h, x=0.3)
        side = 300
        x0, y0 = (int(v) for v in lm.mean(axis=0) - side / 2)
        eng._outputs = {
            "landmarks_pixel": (0, ((lm - [x0, y0]) * 448 / side)[None]),
            "landmarks_variances": (0, np.ones((1, 729, 1), np.float32)),
        }
        placed = eng.infer(None, True, (x0, y0, side, side), (w, h))
        crop_only = eng.infer(None, True)
        self.assertLess(np.degrees(np.linalg.norm(placed.head_rotvec)), 3)
        self.assertGreater(np.degrees(np.linalg.norm(crop_only.head_rotvec)), 10)


class GmrEngineTests(unittest.TestCase):
    def test_gaze_baseline_applies_to_streams_only(self):
        eng = make_engine(GmrTrtEngine, Path("gmr.engine"))
        eng._outputs = S.gmr_outputs(head_yaw_deg=0, gaze_yaw_deg=10)
        photo = eng.infer(None, static_image=True)
        for _ in range(8):
            live = eng.infer(None)
        again = eng.infer(None, static_image=True)
        self.assertAlmostEqual(float(np.degrees(photo.left_eye_rotvec[1])), 10, places=3)
        self.assertAlmostEqual(float(live.left_eye_rotvec[1]), 0, places=5)
        np.testing.assert_allclose(again.left_eye_rotvec, photo.left_eye_rotvec, atol=1e-6)

    def test_zero_pose_applies_to_photos(self):
        eng = make_engine(GmrTrtEngine, Path("gmr.engine"))
        self.assertFalse(eng.calibrate_neutral())
        eng._outputs = S.gmr_outputs(20, 10)
        eng.infer(None, static_image=True)
        self.assertTrue(eng.calibrate_neutral())
        eng.reset_tracker(keep_neutral=True)
        r = eng.infer(None, static_image=True)
        np.testing.assert_allclose(r.head_rotvec, 0, atol=1e-3)
        np.testing.assert_allclose(r.left_eye_rotvec, 0, atol=1e-5)


class SdkTests(unittest.TestCase):
    def setUp(self):
        S.FakeRunner.fail_names = set()
        S.FakeRunner.created = []

        class Gmr(S.FakeRunner):
            infer_calls = 0

            def infer(self, _crop, static_image=False, crop_rect=None, image_size=None):
                type(self).infer_calls += 1
                self._outputs = S.gmr_outputs()
                z = np.zeros(3, np.float32)
                return mock.Mock(expression_383=np.zeros(383), identity_253=np.zeros(253), head_rotvec=z,
                                 left_eye_rotvec=z, right_eye_rotvec=z, translation=z, infer_ms=1.0,
                                 vram_used_mb=1.0, vram_total_mb=2.0)

            losses = 0

            def notify_tracking_lost(self):
                self.losses += 1

            def calibrate_neutral(self):
                return True

            def export_neutral(self):
                return "neutral"

            def import_neutral(self, n):
                self.imported = n

        self.Gmr = Gmr
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        for name in ("gmr_a.engine", "gmr_bad.engine", "gmr_b.engine", "mapper"):
            (Path(self.dir.name) / name).write_bytes(b"x")
        for p in (
            mock.patch.object(sdk, "GmrTrtEngine", Gmr),
            mock.patch.object(sdk, "FaceRoiTracker", S.FakeRoi),
            mock.patch.object(sdk, "OpenXRExpressionMapper", S.fake_mapper()),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.tracker = sdk.GnmTrtTracker(engine=self.path("gmr_a.engine"), mapper_path=self.path("mapper"))

    def path(self, name):
        return Path(self.dir.name) / name

    def test_no_face_skips_inference(self):
        face, empty = np.full((64, 64, 3), 9, np.uint8), np.zeros((64, 64, 3), np.uint8)
        self.assertTrue(self.tracker.predict(face).valid)
        frame = self.tracker.predict(empty)
        self.assertFalse(frame.valid)
        self.assertEqual(self.Gmr.infer_calls, 1)
        self.assertEqual(float(np.abs(frame.openxr_weights).max()), 0.0)
        self.assertIsNone(frame.bbox_xywh)
        self.tracker.predict(empty)
        self.assertEqual(self.tracker._engine.losses, 1)  # once per loss

    def test_failed_swap_restores_previous_engine(self):
        S.FakeRunner.fail_names = {"gmr_bad.engine"}
        with self.assertRaisesRegex(RuntimeError, "Still using gmr_a.engine"):
            self.tracker.set_engine(self.path("gmr_bad.engine"))
        self.assertEqual(self.tracker.engine_path.name, "gmr_a.engine")
        self.assertEqual(self.tracker._engine.imported, "neutral")
        self.assertTrue(self.tracker.predict(np.full((64, 64, 3), 9, np.uint8)).valid)
        self.tracker.set_engine(self.path("gmr_b.engine"))
        self.assertEqual(self.tracker.engine_path.name, "gmr_b.engine")

    def test_closed_tracker_raises(self):
        self.tracker.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.tracker.predict(np.zeros((4, 4, 3), np.uint8))


if __name__ == "__main__":
    unittest.main()
