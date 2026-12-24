"""
Qt QOpenGLWidget viewport (display refresh rate, up to 120 Hz) hosting
`ModernGLAvatarRenderer` with mouse orbit/zoom,
high-DPI framebuffer handling, and hot-swappable `.glb` avatars.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import moderngl
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .gl_renderer import ModernGLAvatarRenderer
from .glb_avatar import GlbAvatar, OpenXRAvatarDriver
from .gnm_head_mesh import GnmHeadMeshDriver, GnmHeadMeshModel, default_gnm_head_npz_path
from .gnm_head_santa import SANTA_CARTOON, SANTAS, SantaHeadModel
from .tracker_worker import TrackingPacket


MAX_RENDER_HZ = 120.0


class AvatarGLWidget(QOpenGLWidget):
    avatar_loaded = Signal(str, str)  # path, warnings about unsupported features ("" if none)
    avatar_failed = Signal(str, str)  # path, reason

    def __init__(self, initial_avatar_path: Path, parent=None) -> None:
        super().__init__(parent)
        self._initial_avatar_path = Path(initial_avatar_path)
        self._ctx: moderngl.Context | None = None
        self._renderer: ModernGLAvatarRenderer | None = None
        self._avatar: GlbAvatar | None = None
        self._driver: OpenXRAvatarDriver | None = None
        self._gnm_model: GnmHeadMeshModel | None = None
        self._gnm_driver: GnmHeadMeshDriver | None = None
        self._pending_avatar: Path | str | None = None
        self._santas: dict[Path, Future[SantaHeadModel]] = {}

        self._mirror = True
        self._smoothing = 0.25
        self._expression_gain = 1.0
        self._use_identity = True

        self._dragging = False
        self._last_pos = QPointF()

        self._last_tick = time.perf_counter()
        self._render_fps = 0.0
        self.frames_rendered = 0

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(self._frame_interval_ms())

        self.setMinimumSize(540, 420)
        self.setMouseTracking(True)

    def _frame_interval_ms(self) -> int:
        screen = self.screen()
        hz = float(screen.refreshRate()) if screen is not None else 60.0
        return max(1, int(1000.0 / min(MAX_RENDER_HZ, max(30.0, hz))))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # The final screen is only known once the window is shown.
        self._timer.setInterval(self._frame_interval_ms())

    @property
    def render_fps(self) -> float:
        return self._render_fps

    @property
    def avatar_stats_text(self) -> str:
        if self._gnm_driver is not None:
            return f"{self._gnm_driver.model.name} · {self._gnm_driver.model.num_verts} verts"
        if self._avatar is None or self._driver is None:
            return "No avatar loaded"
        return f"{self._avatar.name} · {self._driver.matched_morphs} morphs · {self._driver.matched_bones} bones"

    def load_avatar(self, glb_path: Path) -> None:
        self._pending_avatar = Path(glb_path)
        self.update()

    def load_gnm_head(self, npz_path: Path | None = None) -> None:
        self._pending_avatar = str(npz_path or default_gnm_head_npz_path())
        self.update()

    def apply_tracking_packet(self, pkt: TrackingPacket) -> None:
        if not pkt.valid:
            # Live: hold the last pose until the face is back. Photo: do not show the previous one's.
            if pkt.static_image:
                self.reset_pose()
            elif self._gnm_driver is not None:
                self._gnm_driver.forget_identity()
            return
        if self._gnm_driver is not None:
            self._gnm_driver.apply_frame(
                pkt.expression_383,
                pkt.identity_253,
                pkt.head_rotvec,
                pkt.left_eye_rotvec,
                pkt.right_eye_rotvec,
                immediate=pkt.static_image,
            )
            return
        if self._driver is None:
            return
        self._driver.apply_frame(
            pkt.openxr_weights,
            pkt.head_rotvec,
            pkt.left_eye_rotvec,
            pkt.right_eye_rotvec,
            immediate=pkt.static_image,
        )

    def set_mirror(self, mirror: bool) -> None:
        self._mirror = bool(mirror)
        if self._driver is not None:
            self._driver.set_mirror(self._mirror)
        if self._gnm_driver is not None:
            self._gnm_driver.set_mirror(self._mirror)

    def set_smoothing(self, alpha: float) -> None:
        self._smoothing = float(alpha)
        if self._driver is not None:
            self._driver.set_smoothing(self._smoothing)
        if self._gnm_driver is not None:
            self._gnm_driver.set_smoothing(self._smoothing)

    def set_expression_gain(self, gain: float) -> None:
        self._expression_gain = float(gain)
        if self._driver is not None:
            self._driver.set_expression_gain(self._expression_gain)
        if self._gnm_driver is not None:
            self._gnm_driver.set_expression_gain(self._expression_gain)

    def set_use_identity(self, enabled: bool) -> None:
        self._use_identity = bool(enabled)
        if self._gnm_driver is not None:
            self._gnm_driver.set_use_identity(self._use_identity)

    def reset_pose(self) -> None:
        if self._driver is not None:
            self._driver.reset_pose()
        if self._gnm_driver is not None:
            self._gnm_driver.reset_pose()

    def reset_camera(self) -> None:
        if self._renderer is not None:
            self._renderer.reset_camera()
            self.update()

    def initializeGL(self) -> None:
        self._ctx = moderngl.create_context(require=330)
        self._renderer = ModernGLAvatarRenderer(self._ctx)
        self._pending_avatar = self._initial_avatar_path

    def _is_ready(self, path: Path) -> bool:
        """Santa takes a few seconds to prepare, so that runs in the background while the old avatar stays."""
        if path not in SANTAS:
            return True
        if path not in self._santas:
            pool = ThreadPoolExecutor(1)
            self._santas[path] = pool.submit(SantaHeadModel, cartoon=path == SANTA_CARTOON)
            pool.shutdown(wait=False)
        return self._santas[path].done()

    def _swap_now(self, path: Path) -> None:
        """Load an avatar, keeping the current one if that fails."""
        try:
            if path not in SANTAS and not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            if path in SANTAS or path.suffix.lower() == ".npz":
                self._swap_gnm_head_now(path)
                notes = ""
            else:
                self._swap_avatar_now(path)
                notes = "; ".join(self._avatar.warnings) if self._avatar is not None else ""
        except Exception as exc:
            self.avatar_failed.emit(str(path), str(exc))
        else:
            self.avatar_loaded.emit(str(path), notes)

    def _swap_avatar_now(self, path: Path) -> None:
        if self._renderer is None:
            return
        avatar = GlbAvatar.load(path)
        driver = OpenXRAvatarDriver(
            avatar,
            mirror=self._mirror,
            smoothing=self._smoothing,
            expression_gain=self._expression_gain,
        )
        self._avatar = avatar
        self._driver = driver
        self._gnm_driver = None
        self._renderer.set_avatar(avatar, driver)

    def _swap_gnm_head_now(self, path: Path) -> None:
        if self._renderer is None:
            return
        if path in SANTAS:
            santa = self._santas.pop(path)  # try again next time if it failed
            model = santa.result()
            self._santas[path] = santa
        else:
            if self._gnm_model is None or self._gnm_model.path.resolve() != path.resolve():
                self._gnm_model = GnmHeadMeshModel(path)
            model = self._gnm_model
        driver = GnmHeadMeshDriver(
            model,
            mirror=self._mirror,
            smoothing=self._smoothing,
            expression_gain=self._expression_gain,
            use_identity=self._use_identity,
        )
        self._avatar = None
        self._driver = None
        self._gnm_driver = driver
        self._renderer.set_gnm_head(driver)

    def _on_tick(self) -> None:
        now = time.perf_counter()
        dt = max(1e-4, min(0.1, now - self._last_tick))
        self._last_tick = now
        inst_fps = 1.0 / dt
        self._render_fps = inst_fps if self._render_fps == 0.0 else (self._render_fps * 0.9 + inst_fps * 0.1)
        if self._gnm_driver is not None:
            self._gnm_driver.update(dt)
        elif self._driver is not None:
            self._driver.update(dt)
        self.update()

    def paintGL(self) -> None:
        if self._ctx is None or self._renderer is None:
            return
        if self._pending_avatar is not None and self._is_ready(Path(self._pending_avatar)):
            pending = self._pending_avatar
            self._pending_avatar = None
            self._swap_now(Path(pending))

        fbo = self._ctx.detect_framebuffer()
        dpr = max(1.0, float(self.devicePixelRatioF()))
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        self._renderer.render(w, h, fbo=fbo)
        self.frames_rendered += 1

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_pos = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._renderer is not None:
            delta = event.position() - self._last_pos
            self._last_pos = event.position()
            self._renderer.cam_yaw -= float(delta.x()) * 0.008
            self._renderer.cam_pitch = max(-0.85, min(0.95, self._renderer.cam_pitch + float(delta.y()) * 0.007))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._renderer is not None:
            step = event.angleDelta().y() / 120.0
            self._renderer.cam_distance = max(0.38, min(2.4, self._renderer.cam_distance - step * 0.07))
            self.update()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)

    def release_gl(self) -> None:
        self._timer.stop()
        if self._renderer is not None:
            self.makeCurrent()
            self._renderer.release()
            self.doneCurrent()
            self._renderer = None
