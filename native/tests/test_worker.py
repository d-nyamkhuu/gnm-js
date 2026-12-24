"""TrackerWorker and MainWindow with a fake engine, detector and camera."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import _support as S  # noqa: I001  (must come first: installs the TensorRT stand-ins)
import cv2
import numpy as np

try:
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication, QWidget
except ImportError as exc:  # pragma: no cover
    raise unittest.SkipTest(f"PySide6 not installed: {exc}") from exc

from gnm_tracker.app import tracker_worker as tw

FACE = np.full((48, 64, 3), 9, np.uint8)
EMPTY = np.zeros((48, 64, 3), np.uint8)


class FakeEngine(S.FakeRunner):
    load_sec = 0.0
    fail_infer = False
    infer_calls = 0

    def __init__(self, path, *_a) -> None:
        time.sleep(FakeEngine.load_sec)
        super().__init__(path)
        self.neutral = None

    def infer(self, _crop, static_image=False, crop_rect=None, image_size=None):
        FakeEngine.infer_calls += 1
        if FakeEngine.fail_infer:
            raise RuntimeError("CUDA error")
        z = np.zeros(3, np.float32)
        return mock.Mock(expression_383=np.zeros(383, np.float32), identity_253=np.zeros(253, np.float32),
                         head_rotvec=z, left_eye_rotvec=z, right_eye_rotvec=z, infer_ms=1.0,
                         vram_used_mb=1.0, vram_total_mb=2.0)

    def calibrate_neutral(self):
        self.neutral = "zero"
        return True

    def clear_neutral(self):
        self.neutral = None

    def export_neutral(self):
        return self.neutral

    def import_neutral(self, n):
        self.neutral = n

    def notify_tracking_lost(self):
        pass

    def reset_tracker(self, keep_neutral=False):
        if not keep_neutral:
            self.neutral = None


class FakeCapture:
    """cv2.VideoCapture stand-in: `cameras[i]` is None when unplugged."""

    cameras: dict[int, np.ndarray | None] = {}
    opened = 0

    def __init__(self, src, *_a) -> None:
        self.src = src
        FakeCapture.opened += 1

    def isOpened(self):
        return isinstance(self.src, str) or FakeCapture.cameras.get(self.src) is not None

    def read(self):
        time.sleep(0.005)
        img = FakeCapture.cameras.get(self.src) if isinstance(self.src, int) else None
        return img is not None, img

    def get(self, _p):
        return 0.0

    def set(self, *_a):
        return True

    def release(self):
        pass


class WorkerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QCoreApplication.instance() or QApplication([])

    def setUp(self):
        FakeEngine.load_sec, FakeEngine.fail_infer, FakeEngine.infer_calls = 0.0, False, 0
        S.FakeRunner.fail_names, S.FakeRunner.created = set(), []
        FakeCapture.cameras, FakeCapture.opened = {}, 0
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("gmr_a.engine", "gmr_b.engine", "gmr_bad.engine", "mapper", "broken.mp4"):
            (self.dir / name).write_bytes(b"x")
        for name, img in (("face.png", FACE), ("face2.png", FACE), ("empty.png", EMPTY)):
            (self.dir / name).write_bytes(cv2.imencode(".png", img)[1].tobytes())
        for p in (
            mock.patch.object(tw, "GmrTrtEngine", FakeEngine),
            mock.patch.object(tw, "FaceRoiTracker", S.FakeRoi),
            mock.patch.object(tw, "OpenXRExpressionMapper", S.fake_mapper()),
            mock.patch.object(tw.cv2, "VideoCapture", FakeCapture),
            mock.patch.object(tw, "default_mapper_path", lambda: self.dir / "mapper"),
            mock.patch.object(tw, "CAMERA_STALL_SEC", 0.2),
            mock.patch.object(tw, "CAMERA_FIRST_FRAME_SEC", 0.2),
            mock.patch.object(tw, "CAMERA_RETRY_DELAYS_SEC", (0.05, 0.05)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def file(self, name) -> str:
        return str(self.dir / name)

    def start(self, source, engine="gmr_a.engine"):
        w = tw.TrackerWorker(self.dir / engine, source)
        self.log: list[tuple[str, object]] = []
        w.status_changed.connect(lambda m: self.log.append(("status", m)))
        w.error_occurred.connect(lambda m: self.log.append(("error", m)))
        w.frame_ready.connect(lambda p: self.log.append(("frame", p)))
        w.engine_active.connect(lambda p: self.log.append(("engine", Path(p).name if p else "")))
        w.source_active.connect(lambda s: self.log.append(("source", s)))
        self.addCleanup(lambda: (w.request_stop(), self.assertTrue(w.wait(5000))))
        w.start()
        return w

    def wait_for(self, kind, check=lambda _v: True, timeout=4.0):
        end = time.time() + timeout
        while time.time() < end:
            self.app.processEvents()
            for i, (k, v) in enumerate(self.log):
                if k == kind and check(v):
                    del self.log[: i + 1]
                    return v
            time.sleep(0.005)
        self.fail(f"no {kind} event; log: {[(k, v if k != 'frame' else v.valid) for k, v in self.log][-8:]}")

    def wait_running(self):
        return self.wait_for("status", lambda s: s.startswith("Running"))

    def wait_face(self, valid=True):
        return self.wait_for("frame", lambda p: p.valid == valid)


class TrackerWorkerTests(WorkerCase):
    def test_missing_camera_then_another_source_then_retry(self):
        w = self.start(0)
        self.wait_for("status", lambda s: s.startswith("Loading"))
        # Still shown once the engine is ready, instead of a stale "Loading".
        self.assertIn("Failed to open webcam", self.wait_for("error"))
        w.request_source(self.file("face.png"))
        self.wait_face()
        w.request_source(0)  # still missing: the photo stays
        self.wait_for("error", lambda m: "keeping the current input" in m)
        self.assertEqual(self.wait_for("source"), self.file("face.png"))

    def test_retry_opens_a_camera_plugged_in_later(self):
        w = self.start(0)
        self.wait_for("engine")
        FakeCapture.cameras[0] = FACE
        w.request_retry()
        self.wait_face()

    def test_unplugged_camera_reconnects(self):
        FakeCapture.cameras[0] = FACE
        self.start(0)
        self.wait_face()
        FakeCapture.cameras[0] = None
        self.wait_for("status", lambda s: "reconnecting" in s)
        FakeCapture.cameras[0] = FACE
        self.wait_running()
        self.wait_face()

    def test_unplugged_camera_retries_are_bounded(self):
        FakeCapture.cameras[0] = FACE
        self.start(0)
        self.wait_face()
        FakeCapture.cameras[0] = None
        self.wait_for("frame", lambda p: not p.valid)
        self.assertIn("press Retry", self.wait_for("error"))
        opened = FakeCapture.opened
        time.sleep(0.3)
        self.assertEqual(FakeCapture.opened, opened)

    def test_failed_swap_keeps_previous_engine_and_neutral(self):
        S.FakeRunner.fail_names = {"gmr_bad.engine"}
        w = self.start(self.file("face.png"))
        self.wait_face()
        w.zero_pose()
        self.wait_face()
        w.request_engine_swap(self.dir / "gmr_bad.engine")
        self.assertIn("still using gmr_a.engine", self.wait_for("error"))
        self.assertEqual(self.wait_for("engine"), "gmr_a.engine")
        self.wait_face()
        self.assertEqual(w._engine.neutral, "zero")
        w.request_engine_swap(self.dir / "gmr_b.engine")
        self.assertEqual(self.wait_for("engine"), "gmr_b.engine")
        self.wait_face()

    def test_failed_first_engine_can_be_replaced(self):
        S.FakeRunner.fail_names = {"gmr_bad.engine"}
        w = self.start(self.file("face.png"), "gmr_bad.engine")
        self.assertIn("out of memory", self.wait_for("error"))
        w.request_engine_swap(self.dir / "gmr_a.engine")
        self.wait_face()

    def test_inference_error_recovers_on_retry(self):
        FakeEngine.fail_infer = True
        w = self.start(self.file("face.png"))
        self.assertIn("CUDA error", self.wait_for("error"))
        FakeEngine.fail_infer = False
        w.request_retry()
        self.wait_face()

    def test_missing_detector_is_reported_not_fatal(self):
        with mock.patch.object(tw, "FaceRoiTracker", side_effect=RuntimeError("no detector")):
            w = self.start(self.file("face.png"))
            self.assertIn("no detector", self.wait_for("error"))
        w.request_retry()
        self.wait_face()

    def test_unreadable_video_keeps_the_engine(self):
        w = self.start(self.file("broken.mp4"))
        self.assertIn("No readable frames", self.wait_for("error"))
        w.request_source(self.file("face.png"))
        self.wait_face()
        self.assertEqual(S.FakeRunner.created, ["gmr_a.engine"])

    def test_no_face_runs_no_inference(self):
        self.start(self.file("empty.png"))
        pkt = self.wait_face(valid=False)
        self.assertEqual(FakeEngine.infer_calls, 0)
        self.assertEqual(float(np.abs(pkt.openxr_weights).max()), 0.0)

    def test_zero_pose_is_kept_between_photos_but_not_for_a_camera(self):
        FakeCapture.cameras[0] = FACE
        w = self.start(self.file("face.png"))
        self.wait_face()
        w.zero_pose()
        self.wait_face()
        w.request_source(self.file("face2.png"))
        self.wait_face()
        self.assertEqual(w._engine.neutral, "zero")
        w.request_source(0)
        self.wait_for("frame", lambda p: p.valid and not p.static_image)
        self.assertIsNone(w._engine.neutral)


class MainWindowTests(WorkerCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not isinstance(cls.app, QApplication):
            raise unittest.SkipTest("needs a QApplication")

    def make_window(self, source="face.png", engine="gmr_a.engine"):
        from PySide6.QtCore import Signal

        from gnm_tracker.app import main_window as mw

        class FakeViewport(QWidget):
            avatar_loaded = Signal(str, str)
            avatar_failed = Signal(str, str)
            render_fps, frames_rendered, avatar_stats_text = 0.0, 0, ""

            def __init__(self, *_a):
                super().__init__()
                self.packets, self.loads, self.released = [], [], False

            def apply_tracking_packet(self, p):
                self.packets.append(p)

            def load_avatar(self, p):
                self.loads.append(p)

            def release_gl(self):
                self.released = True

            def reset_camera(self):
                pass

        engines = [self.dir / n for n in ("gmr_a.engine", "gmr_b.engine", "gmr_bad.engine")]
        with mock.patch.object(mw, "AvatarGLWidget", FakeViewport), \
                mock.patch.object(mw, "discover_engines", lambda: list(engines)):
            win = mw.MainWindow(self.dir, self.file(source), self.dir / "public/avatars/avatar1.glb", self.dir / engine)
        self.addCleanup(lambda: (win.worker.request_stop(), win.worker.wait(5000)))
        return win

    def pump(self, check, timeout=4.0):
        end = time.time() + timeout
        while not check():
            self.assertLess(time.time(), end, "timed out")
            self.app.processEvents()
            time.sleep(0.005)

    def test_failed_swap_restores_selection_and_offers_retry(self):
        S.FakeRunner.fail_names = {"gmr_bad.engine"}
        win = self.make_window()
        win.show()
        self.pump(lambda: win.viewport.packets)
        win.engine_combo.setCurrentIndex(2)
        self.pump(lambda: "still using" in win.status_label.text() and win.engine_combo.currentIndex() == 0)
        self.assertTrue(win.btn_retry.isVisible())

    def test_failed_avatar_restores_selection(self):
        win = self.make_window()
        win.avatar_combo.setCurrentIndex(1)
        win.viewport.avatar_failed.emit("avatar2.glb", "broken")
        self.assertEqual(win.avatar_combo.currentIndex(), 0)
        self.assertIn("broken", win.status_label.text())

    def test_close_during_engine_load(self):
        FakeEngine.load_sec = 0.6
        win = self.make_window()
        win.show()
        self.pump(lambda: "Loading" in win.status_label.text())
        quits = []
        with mock.patch.object(QApplication, "quit", lambda *_: quits.append(1)):
            t0 = time.time()
            win.close()
            self.assertLess(time.time() - t0, 0.3)  # does not freeze
            self.assertFalse(win.isVisible())
            self.assertTrue(win.worker.isRunning())
            self.pump(lambda: quits)
        self.assertFalse(win.worker.isRunning())
        self.assertTrue(win.viewport.released)


if __name__ == "__main__":
    unittest.main()
