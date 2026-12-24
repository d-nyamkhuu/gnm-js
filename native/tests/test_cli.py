"""The `gnm-tracker` command. No model is downloaded and no engine is built."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _support as S  # noqa: F401  (stands in for TensorRT)

from gnm_tracker import cli
from gnm_tracker.app import launch, paths


class BundledAssetTests(unittest.TestCase):
    def test_every_asset_the_app_and_setup_use_is_there(self):
        for raw in ("1", "2", "3", "4"):
            self.assertTrue(launch.resolve_avatar(raw).is_file(), raw)
        for raw in launch.SAMPLES:
            self.assertTrue(Path(launch.resolve_source(raw)).is_file(), raw)
        for name in paths.GNM_DATA_FILES:
            self.assertTrue((paths.asset_path("data") / name).is_file(), name)


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.steps: list[tuple[str, ...]] = []
        for p in (
            mock.patch.dict(os.environ, {"LOCALAPPDATA": tmp.name}),
            mock.patch.object(cli, "require"),
            mock.patch.object(cli, "require_gpu"),
            mock.patch.object(cli, "run_tool", lambda name, *args: self.steps.append((name, *map(str, args)))),
            mock.patch("builtins.print"),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.cache = paths.default_cache_root()

    def names(self) -> list[str]:
        return [s[0] for s in self.steps]

    def test_default_builds_gmr_only(self):
        self.assertEqual(cli.main(["setup"]), 0)
        self.assertEqual(
            self.names(),
            [
                "download_assets",
                "download_gmr",
                "convert_gmr_to_onnx",
                "build_trt_gmr",
                "fuse_flash_attention",
                "build_smoothquant_int8",
            ],
        )

    def test_glr_and_options(self):
        cli.main(["setup", "--model", "glr", "--gnm-head", "--workspace-mb", "768"])
        self.assertEqual(self.steps[0], ("download_assets", "--gnm-head"))
        self.assertIn("convert_and_build_glr_large", self.names())
        self.assertNotIn("download_gmr", self.names())
        self.assertEqual(self.steps[-1][-2:], ("--workspace-mb", "768"))

    def test_built_engine_is_kept_unless_forced(self):
        engine = self.cache / "gmr_head" / "gmr_head_sq_int8_flash.engine"
        engine.parent.mkdir(parents=True)
        engine.write_bytes(b"x")
        cli.main(["setup"])
        self.assertEqual(self.names(), ["download_assets"])
        cli.main(["setup", "--force"])
        self.assertIn("build_smoothquant_int8", self.names())


class CommandTests(unittest.TestCase):
    def test_missing_extra_names_the_install_command(self):
        with self.assertRaisesRegex(SystemExit, r"gnm-tracker\[build\]"):
            cli.require("build", "no_such_module")

    def test_failed_step_stops_setup(self):
        with mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=1)), mock.patch("builtins.print"):
            with self.assertRaisesRegex(SystemExit, "download_gmr failed"):
                cli.run_tool("download_gmr")

    def test_app_without_engine_points_to_setup(self):
        with mock.patch.object(cli, "require"), mock.patch.object(launch, "discover_engines", return_value=[]):
            with mock.patch("sys.stderr") as err:
                self.assertEqual(cli.main(["app"]), 2)
        self.assertIn("gnm-tracker setup", "".join(c.args[0] for c in err.write.call_args_list))


if __name__ == "__main__":
    unittest.main()
