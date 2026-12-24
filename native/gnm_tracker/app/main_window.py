"""Dark-themed native PySide6 desktop window for GNM Tracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .gl_viewport import AvatarGLWidget
from .gnm_head_mesh import default_gnm_head_npz_path
from .gnm_head_santa import SANTAS
from .openxr_mapper import OPENXR_EXPRESSION_NAMES
from .paths import asset_path
from .tracker_worker import TrackerWorker, TrackingPacket
from .trt_gmr import discover_engines

_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0e1117;
    color: #e6edf3;
    font-family: "Segoe UI", system-ui, sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #262c36;
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 10px 8px 10px;
    font-weight: 600;
    color: #a9b8cf;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QComboBox, QPushButton {
    background-color: #181d27;
    border: 1px solid #2f3847;
    border-radius: 6px;
    padding: 6px 10px;
    color: #e6edf3;
}
QComboBox:hover, QPushButton:hover {
    background-color: #212836;
    border-color: #465570;
}
QPushButton#primary {
    background-color: #1f6f5f;
    border-color: #2b947f;
    font-weight: 600;
}
QPushButton#primary:hover {
    background-color: #268773;
}
QProgressBar {
    background-color: #161b24;
    border: 1px solid #262c36;
    border-radius: 4px;
    height: 10px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #3dd5b0;
    border-radius: 3px;
}
QLabel#metric {
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 12px;
    color: #7ee7cf;
}
QLabel#status {
    color: #8b9bb4;
    font-size: 11px;
}
QSlider::groove:horizontal {
    height: 4px;
    background: #262c36;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px;
    height: 14px;
    margin: -5px 0;
    background: #3dd5b0;
    border-radius: 7px;
}
"""


class MainWindow(QMainWindow):
    def __init__(
        self,
        initial_source: str | int,
        initial_avatar: Path,
        initial_engine: Path,
        smoke_test_sec: float = 0.0,
    ) -> None:
        super().__init__()
        self.setWindowTitle("GNM Tracker · TensorRT 11.5")
        self.resize(1240, 780)
        self.setStyleSheet(_DARK_QSS)

        self._engines = discover_engines()
        if initial_engine not in self._engines and initial_engine.exists():
            self._engines.insert(0, initial_engine)

        self._avatars: list[tuple[str, Path]] = [
            ("Bloop (Monster)", asset_path("avatars/avatar1.glb")),
            ("Ribbit (Frog)", asset_path("avatars/avatar2.glb")),
            ("Mochi (Cat)", asset_path("avatars/avatar3.glb")),
            ("Zorp (Alien)", asset_path("avatars/avatar4.glb")),
        ]
        self._last_packet: TrackingPacket | None = None
        self._smoke_test_sec = smoke_test_sec
        self._closing = False

        # Central layout: 3D viewport + right control sidebar
        central = QWidget()
        root_lay = QHBoxLayout(central)
        root_lay.setContentsMargins(10, 10, 10, 10)
        root_lay.setSpacing(10)
        self.setCentralWidget(central)

        # Left column: 3D viewport with PIP overlay anchored top-left
        vp_wrap = QWidget()
        vp_lay = QVBoxLayout(vp_wrap)
        vp_lay.setContentsMargins(0, 0, 0, 0)
        vp_lay.setSpacing(4)

        self.viewport = AvatarGLWidget(initial_avatar)
        self.viewport.avatar_loaded.connect(self._on_avatar_loaded)
        self.viewport.avatar_failed.connect(self._on_avatar_failed)
        self.viewport_container = QFrame()
        self.viewport_container.setStyleSheet("QFrame { border: 1px solid #262c36; border-radius: 8px; }")
        vc_lay = QVBoxLayout(self.viewport_container)
        vc_lay.setContentsMargins(0, 0, 0, 0)
        vc_lay.addWidget(self.viewport)
        vp_lay.addWidget(self.viewport_container, 1)

        # Floating PIP label inside viewport
        self.pip_label = QLabel(self.viewport)
        self.pip_label.setFixedSize(220, 165)
        self.pip_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pip_label.setStyleSheet(
            "background-color: rgba(14,17,23,210); border: 1px solid #30394a; border-radius: 6px; color: #7d8da6;"
        )
        self.pip_label.setText("Starting input…")
        self.pip_label.move(14, 14)

        self.status_label = QLabel("Initializing…")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        self.btn_retry = QPushButton("Retry")
        self.btn_retry.setVisible(False)
        self.btn_retry.clicked.connect(self._on_retry)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.btn_retry)
        vp_lay.addLayout(status_row)
        root_lay.addWidget(vp_wrap, 1)

        # Right sidebar
        sidebar = QWidget()
        sidebar.setFixedWidth(310)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(8)
        root_lay.addWidget(sidebar)

        # 1. Input Source
        src_box = QGroupBox("Input Source")
        src_lay = QVBoxLayout(src_box)
        self.src_combo = QComboBox()
        self.src_combo.addItem("Webcam 0", 0)
        self.src_combo.addItem("Sample Video (clip_01.mp4)", str(asset_path("samples/clip_01.mp4")))
        self.src_combo.addItem("Sample Photo 1 (image_01.jpg)", str(asset_path("samples/image_01.jpg")))
        self.src_combo.addItem("Sample Photo 3 (image_03.jpg)", str(asset_path("samples/image_03.jpg")))
        self.src_combo.addItem("Open File…", "__file__")
        self._select_source_combo(initial_source)
        self._last_src_idx = self.src_combo.currentIndex()
        self.src_combo.currentIndexChanged.connect(self._on_source_changed)
        src_lay.addWidget(self.src_combo)
        sb.addWidget(src_box)

        # 2. Avatar & Engine
        cfg_box = QGroupBox("Avatar && TensorRT Engine")  # "&&" shows one "&"
        cfg_lay = QGridLayout(cfg_box)
        cfg_lay.addWidget(QLabel("Avatar:"), 0, 0)
        self.avatar_combo = QComboBox()
        for label, path in self._avatars:
            self.avatar_combo.addItem(label, str(path))
        gnm_npz = default_gnm_head_npz_path()
        if gnm_npz.exists():
            for key, name in SANTAS.items():
                self.avatar_combo.addItem(name, str(key))
            self.avatar_combo.addItem("GNM Head (383-PCA)", "__gnm_head__")
        self.avatar_combo.addItem("Open .glb…", "__glb__")
        if initial_avatar.suffix.lower() == ".npz" and gnm_npz.exists():
            idx = self.avatar_combo.findData("__gnm_head__")
            if idx >= 0:
                self.avatar_combo.setCurrentIndex(idx)
        else:
            for i in range(self.avatar_combo.count()):
                if Path(self.avatar_combo.itemData(i)).resolve() == initial_avatar.resolve():
                    self.avatar_combo.setCurrentIndex(i)
                    break
        self._last_avatar_idx = self.avatar_combo.currentIndex()
        self.avatar_combo.currentIndexChanged.connect(self._on_avatar_changed)
        cfg_lay.addWidget(self.avatar_combo, 0, 1)

        cfg_lay.addWidget(QLabel("Engine:"), 1, 0)
        self.engine_combo = QComboBox()
        for ep in self._engines:
            sz_mb = ep.stat().st_size / (1024 * 1024)
            self.engine_combo.addItem(f"{ep.name} ({sz_mb:.0f} MB)", str(ep))
        for i in range(self.engine_combo.count()):
            if Path(self.engine_combo.itemData(i)).resolve() == initial_engine.resolve():
                self.engine_combo.setCurrentIndex(i)
                break
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        cfg_lay.addWidget(self.engine_combo, 1, 1)

        self.chk_identity = QCheckBox("Use Tracked Identity (GNM Head / GMR)")
        self.chk_identity.setChecked(True)
        self.chk_identity.setEnabled(initial_avatar.suffix.lower() == ".npz")
        self.chk_identity.toggled.connect(self._on_identity_toggled)
        cfg_lay.addWidget(self.chk_identity, 2, 0, 1, 2)
        sb.addWidget(cfg_box)

        # 3. Tracking controls
        ctrl_box = QGroupBox("Tracking && Calibration")
        ctrl_lay = QVBoxLayout(ctrl_box)
        toggles = QHBoxLayout()
        self.chk_mirror = QCheckBox("Mirror")
        self.chk_mirror.setChecked(True)
        self.chk_mirror.toggled.connect(self._on_mirror_toggled)
        self.chk_pp = QCheckBox("OpenXR Filter")
        self.chk_pp.setChecked(True)
        self.chk_pp.toggled.connect(self._on_pp_toggled)
        self.chk_pip = QCheckBox("Show PIP")
        self.chk_pip.setChecked(True)
        self.chk_pip.toggled.connect(self._on_pip_toggled)
        toggles.addWidget(self.chk_mirror)
        toggles.addWidget(self.chk_pp)
        toggles.addWidget(self.chk_pip)
        ctrl_lay.addLayout(toggles)

        sm_row = QHBoxLayout()
        sm_row.addWidget(QLabel("Smoothing:"))
        self.slider_smooth = QSlider(Qt.Orientation.Horizontal)
        self.slider_smooth.setRange(0, 80)
        self.slider_smooth.setValue(25)
        self.lbl_smooth = QLabel("0.25")
        self.lbl_smooth.setFixedWidth(32)
        self.slider_smooth.valueChanged.connect(self._on_smooth_changed)
        sm_row.addWidget(self.slider_smooth, 1)
        sm_row.addWidget(self.lbl_smooth)
        ctrl_lay.addLayout(sm_row)

        gain_row = QHBoxLayout()
        gain_row.addWidget(QLabel("Expr Gain:"))
        self.slider_gain = QSlider(Qt.Orientation.Horizontal)
        self.slider_gain.setRange(100, 200)
        self.slider_gain.setValue(100)
        self.lbl_gain = QLabel("1.00×")
        self.lbl_gain.setFixedWidth(40)
        self.slider_gain.valueChanged.connect(self._on_gain_changed)
        gain_row.addWidget(self.slider_gain, 1)
        gain_row.addWidget(self.lbl_gain)
        ctrl_lay.addLayout(gain_row)

        btn_row = QHBoxLayout()
        self.btn_zero = QPushButton("Zero Pose")
        self.btn_zero.setObjectName("primary")
        self.btn_zero.clicked.connect(self._on_zero_pose)
        self.btn_reset_pose = QPushButton("Reset Pose")
        self.btn_reset_pose.clicked.connect(self._on_reset_pose)
        self.btn_reset_cam = QPushButton("Reset Cam")
        self.btn_reset_cam.clicked.connect(self.viewport.reset_camera)
        btn_row.addWidget(self.btn_zero)
        btn_row.addWidget(self.btn_reset_pose)
        btn_row.addWidget(self.btn_reset_cam)
        ctrl_lay.addLayout(btn_row)
        sb.addWidget(ctrl_box)

        # 4. Telemetry
        tel_box = QGroupBox("Telemetry (GPU)")
        tel_lay = QGridLayout(tel_box)
        tel_lay.addWidget(QLabel("TRT Latency:"), 0, 0)
        self.lbl_trt_ms = QLabel("— ms")
        self.lbl_trt_ms.setObjectName("metric")
        tel_lay.addWidget(self.lbl_trt_ms, 0, 1)

        tel_lay.addWidget(QLabel("Tracker FPS:"), 1, 0)
        self.lbl_trt_fps = QLabel("—")
        self.lbl_trt_fps.setObjectName("metric")
        tel_lay.addWidget(self.lbl_trt_fps, 1, 1)

        tel_lay.addWidget(QLabel("Render FPS:"), 2, 0)
        self.lbl_gl_fps = QLabel("—")
        self.lbl_gl_fps.setObjectName("metric")
        tel_lay.addWidget(self.lbl_gl_fps, 2, 1)

        tel_lay.addWidget(QLabel("GPU VRAM:"), 3, 0)
        self.lbl_vram = QLabel("—")
        self.lbl_vram.setObjectName("metric")
        tel_lay.addWidget(self.lbl_vram, 3, 1)

        tel_lay.addWidget(QLabel("Cam Wait:"), 4, 0)
        self.lbl_cam = QLabel("—")
        self.lbl_cam.setObjectName("metric")
        tel_lay.addWidget(self.lbl_cam, 4, 1)

        tel_lay.addWidget(QLabel("ROI / Map:"), 5, 0)
        self.lbl_misc = QLabel("—")
        self.lbl_misc.setObjectName("metric")
        tel_lay.addWidget(self.lbl_misc, 5, 1)
        sb.addWidget(tel_box)

        # 5. Top-5 Active OpenXR Blendshapes
        bs_box = QGroupBox("Top Active OpenXR Channels")
        bs_lay = QGridLayout(bs_box)
        self._bs_rows: list[tuple[QLabel, QProgressBar]] = []
        for i in range(5):
            lbl = QLabel("—")
            lbl.setFixedWidth(135)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bs_lay.addWidget(lbl, i, 0)
            bs_lay.addWidget(bar, i, 1)
            self._bs_rows.append((lbl, bar))
        sb.addWidget(bs_box)
        sb.addStretch(1)

        # Start dedicated CUDA/TensorRT inference worker thread
        self.worker = TrackerWorker(
            engine_path=initial_engine,
            source=initial_source,
        )
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.preview_ready.connect(self._on_preview_ready)
        self.worker.status_changed.connect(self._on_status)
        self.worker.error_occurred.connect(self._on_error)
        self.worker.engine_active.connect(self._on_engine_active)
        self.worker.source_active.connect(self._on_source_active)
        self.worker.start()

        # Telemetry refresh timer (~10 Hz)
        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._refresh_telemetry)
        self._ui_timer.start(100)

        if smoke_test_sec > 0:
            QTimer.singleShot(int(smoke_test_sec * 1000), self._finish_smoke_test)

    def _select_source_combo(self, src: str | int) -> None:
        if isinstance(src, int):
            if src == 0:
                self.src_combo.setCurrentIndex(0)
            else:
                self.src_combo.insertItem(0, f"Webcam {src}", src)
                self.src_combo.setCurrentIndex(0)
            return
        for i in range(self.src_combo.count()):
            data = self.src_combo.itemData(i)
            if isinstance(data, str) and data not in ("__file__",) and Path(data).resolve() == Path(src).resolve():
                self.src_combo.setCurrentIndex(i)
                return
        self.src_combo.insertItem(0, Path(src).name, src)
        self.src_combo.setCurrentIndex(0)

    def _on_source_changed(self) -> None:
        data = self.src_combo.currentData()
        if data == "__file__":
            fname, _ = QFileDialog.getOpenFileName(
                self, "Open Video or Image", "", "Media (*.mp4 *.avi *.mov *.mkv *.jpg *.jpeg *.png *.webp)"
            )
            if fname:
                self.src_combo.blockSignals(True)
                self.src_combo.insertItem(0, Path(fname).name, fname)
                self.src_combo.setCurrentIndex(0)
                self.src_combo.blockSignals(False)
                self._last_src_idx = 0
                self.worker.request_source(fname)
            else:
                self.src_combo.blockSignals(True)
                self.src_combo.setCurrentIndex(self._last_src_idx)
                self.src_combo.blockSignals(False)
            return
        self._last_src_idx = self.src_combo.currentIndex()
        self.worker.request_source(data)

    def _on_status(self, text: str) -> None:
        self.status_label.setText(text)
        self.btn_retry.setVisible(False)

    def _on_error(self, msg: str) -> None:
        self.status_label.setText(f"ERROR: {msg}")
        self.btn_retry.setVisible(True)

    def _on_retry(self) -> None:
        self.btn_retry.setVisible(False)
        self.worker.request_retry()

    @staticmethod
    def _show_combo_item(combo: QComboBox, index: int) -> None:
        """Select an item to match what is really active, without triggering a new request."""
        if index >= 0:
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def _on_engine_active(self, path: str) -> None:
        # With no engine loaded, the selection stays on the one that Retry will load.
        for i in range(self.engine_combo.count() if path else 0):
            if Path(self.engine_combo.itemData(i)).resolve() == Path(path).resolve():
                self._show_combo_item(self.engine_combo, i)
                return

    def _on_source_active(self, src: str | int | None) -> None:
        for i in range(self.src_combo.count() if src is not None else 0):
            data = self.src_combo.itemData(i)
            if type(data) is type(src) and data == src:
                self._show_combo_item(self.src_combo, i)
                self._last_src_idx = i
                return

    def _on_avatar_loaded(self, path: str, notes: str) -> None:
        self._last_avatar_idx = self.avatar_combo.currentIndex()
        self.chk_identity.setEnabled(Path(path) in SANTAS or path.lower().endswith(".npz"))
        if notes:
            self.status_label.setText(f"{Path(path).name}: {notes}")
        elif Path(path) in SANTAS:
            self.status_label.setText("Santa is ready")
        # A photo is processed once, so a newly loaded avatar needs its result again.
        if self._last_packet is not None:
            self.viewport.apply_tracking_packet(self._last_packet)

    def _on_avatar_failed(self, path: str, reason: str) -> None:
        self.status_label.setText(f"ERROR: Could not load {Path(path).name}: {reason}")
        self._show_combo_item(self.avatar_combo, self._last_avatar_idx)

    def _on_avatar_changed(self) -> None:
        data = self.avatar_combo.currentData()
        if data == "__gnm_head__":
            self.viewport.load_gnm_head(default_gnm_head_npz_path())
            return
        if data == "__glb__":
            fname, _ = QFileDialog.getOpenFileName(self, "Open OpenXR .glb Avatar", "", "glTF Binary (*.glb)")
            if fname:
                self.avatar_combo.blockSignals(True)
                self.avatar_combo.insertItem(0, Path(fname).stem, fname)
                self.avatar_combo.setCurrentIndex(0)
                self.avatar_combo.blockSignals(False)
                self._last_avatar_idx += 1  # still the loaded one until this file is
                self.viewport.load_avatar(Path(fname))
            else:
                self.avatar_combo.blockSignals(True)
                self.avatar_combo.setCurrentIndex(self._last_avatar_idx)
                self.avatar_combo.blockSignals(False)
            return
        if data in map(str, SANTAS):
            self.status_label.setText("Getting Santa ready…")
        self.viewport.load_avatar(Path(data))

    def _on_identity_toggled(self, checked: bool) -> None:
        self.viewport.set_use_identity(checked)

    def _on_engine_changed(self) -> None:
        data = self.engine_combo.currentData()
        if data:
            self.worker.request_engine_swap(Path(data))

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.viewport.set_mirror(checked)
        self.worker.set_mirror_preview(checked)

    def _on_pp_toggled(self, checked: bool) -> None:
        self.worker.set_postprocess(checked)

    def _on_pip_toggled(self, checked: bool) -> None:
        self.pip_label.setVisible(checked)
        self.worker.set_emit_preview(checked)

    def _on_smooth_changed(self, value: int) -> None:
        alpha = value / 100.0
        self.lbl_smooth.setText(f"{alpha:.2f}")
        self.worker.set_smoothing(alpha)
        self.viewport.set_smoothing(alpha)

    def _on_gain_changed(self, value: int) -> None:
        gain = value / 100.0
        self.lbl_gain.setText(f"{gain:.2f}×")
        self.viewport.set_expression_gain(gain)

    def _on_zero_pose(self) -> None:
        self.worker.zero_pose()

    def _on_reset_pose(self) -> None:
        self.worker.clear_zero_pose()
        self.viewport.reset_pose()

    def _on_frame_ready(self, pkt: TrackingPacket) -> None:
        self._last_packet = pkt
        self.viewport.apply_tracking_packet(pkt)

    def _on_preview_ready(self, rgb: np.ndarray) -> None:
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.pip_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.pip_label.setPixmap(pix)

    def _refresh_telemetry(self) -> None:
        self.lbl_gl_fps.setText(f"{self.viewport.render_fps:.1f} FPS")
        pkt = self._last_packet
        if pkt is None:
            return
        self.lbl_trt_ms.setText(f"{pkt.infer_ms:.2f} ms" if pkt.valid else "No face")
        self.lbl_trt_fps.setText(f"{pkt.tracker_fps:.1f} FPS")
        self.lbl_vram.setText(f"{pkt.vram_used_mb:.0f} / {pkt.vram_total_mb:.0f} MB")
        if pkt.cam_fps > 0.0:
            self.lbl_cam.setText(f"{pkt.cap_ms:.1f} ms ({pkt.cam_fps:.0f} FPS)")
        else:
            self.lbl_cam.setText(f"{pkt.cap_ms:.1f} ms")
        if pkt.is_glr:
            self.lbl_misc.setText(f"{pkt.roi_ms:.1f} / {pkt.fit_ms:.1f} / {pkt.map_ms:.2f} ms")
        else:
            self.lbl_misc.setText(f"{pkt.roi_ms:.1f} ms / {pkt.map_ms:.2f} ms")

        w = pkt.openxr_weights
        top_idx = np.argsort(w)[::-1][:5]
        for row_i, idx in enumerate(top_idx):
            lbl, bar = self._bs_rows[row_i]
            val = float(w[idx])
            lbl.setText(f"{OPENXR_EXPRESSION_NAMES[idx]}")
            bar.setValue(int(round(val * 100)))

    def _finish_smoke_test(self) -> None:
        pkt = self._last_packet
        trt_fps = pkt.tracker_fps if pkt else 0.0
        trt_ms = pkt.infer_ms if pkt else 0.0
        vram = f"{pkt.vram_used_mb:.0f}/{pkt.vram_total_mb:.0f} MB" if pkt else "n/a"
        print(
            f"[SMOKE TEST] duration={self._smoke_test_sec:.1f}s | "
            f"trt_frames={self.worker.frames_processed} ({trt_fps:.1f} FPS, {trt_ms:.2f} ms) | "
            f"face={'yes' if pkt is not None and pkt.valid else 'no'} | "
            f"gl_frames={self.viewport.frames_rendered} ({self.viewport.render_fps:.1f} FPS) | "
            f"vram={vram} | avatar={self.viewport.avatar_stats_text}"
        )
        self.close()

    def closeEvent(self, event) -> None:
        if not self._closing:
            self._closing = True
            self._ui_timer.stop()
            self.worker.request_stop()
            self.viewport.release_gl()
            self.worker.finished.connect(self._quit_after_worker)
        if self.worker.isRunning():
            # Loading an engine cannot be interrupted. Hide now and quit once the worker is done:
            # destroying a running QThread would abort the process.
            event.ignore()
            self.hide()
            return
        super().closeEvent(event)

    def _quit_after_worker(self) -> None:
        self.worker.wait()
        app = QApplication.instance()
        if app is not None:
            app.quit()
