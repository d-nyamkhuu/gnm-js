"""GLB loading (node matrices, skins, unsupported features) and avatar bone driving."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import _support as S  # noqa: I001  (must come first: installs the TensorRT stand-ins)
import numpy as np

from gnm_tracker.app.glb_avatar import GlbAvatar, OpenXRAvatarDriver, _bone_slot

TRI = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
SQRT_HALF = float(np.sqrt(0.5))


def build_glb(path: Path, nodes, arrays=(), attributes=None, **extra) -> Path:
    """Write a GLB with one triangle mesh. `arrays` are (numpy array, accessor type, extra accessor keys)."""
    blob, views, accessors = b"", [], []
    comp = {np.dtype("f4"): 5126, np.dtype("u1"): 5121, np.dtype("u2"): 5123}
    for arr, kind, more in [(TRI, "VEC3", {}), *arrays]:
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": arr.nbytes})
        accessors.append({"bufferView": len(views) - 1, "componentType": comp[arr.dtype], "count": len(arr),
                          "type": kind, **more})
        blob += arr.tobytes() + b"\0" * (-arr.nbytes % 4)
    children = {c for n in nodes for c in n.get("children", [])}
    gltf = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [i for i in range(len(nodes)) if i not in children]}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, **(attributes or {})}}]}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(blob)}],
        **extra,
    }
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob))
        + struct.pack("<II", len(js), 0x4E4F534A) + js
        + struct.pack("<II", len(blob), 0x004E4942) + blob
    )
    return path


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "a.glb"

    def load(self, nodes, *args, **kw) -> GlbAvatar:
        return GlbAvatar.load(build_glb(self.path, nodes, *args, **kw))


class LoaderTests(Case):
    def test_node_matrix(self):
        m = np.eye(4)
        m[:3, :3] = S.rot_y(35) @ S.rot_x(170) @ np.diag([2, 3, 0.5])
        m[:3, 3] = (1, 2, 3)
        av = self.load([{"mesh": 0, "matrix": m.T.reshape(-1).tolist()}])
        np.testing.assert_allclose(av.nodes[0].world_matrix, m, atol=1e-5)
        self.assertEqual(av.warnings, [])

    def test_sheared_matrix_warns(self):
        m = np.eye(4)
        m[0, 1] = 0.8
        self.assertIn("shear", self.load([{"mesh": 0, "matrix": m.T.reshape(-1).tolist()}]).warnings[0])

    def test_required_extension_is_rejected_by_name(self):
        with self.assertRaisesRegex(ValueError, "KHR_draco_mesh_compression"):
            self.load([{"mesh": 0}], extensionsRequired=["KHR_draco_mesh_compression"])

    def test_normalized_uv(self):
        uv = np.array([[0, 65535], [32768, 0], [65535, 65535]], np.uint16)
        av = self.load([{"mesh": 0}], [(uv, "VEC2", {"normalized": True})], {"TEXCOORD_0": 1})
        np.testing.assert_allclose(av.meshes[0].primitives[0].uvs, uv / 65535.0, atol=1e-6)

    def skinned(self):
        # Hips (0) -> Head (1) bound 2 m up; the mesh node (2) has a transform that must be ignored.
        ibm = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        ibm[1, 3, 1] = -2.0  # column-major translation y
        joints = np.array([[0, 1, 0, 0]] * 3, np.uint8)
        weights = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0.5, 0.5, 0, 0]], np.float32)
        return self.load(
            [
                {"name": "Hips", "children": [1]},
                {"name": "Head", "translation": [0, 2, 0]},
                {"name": "Wolf3D_Head", "mesh": 0, "skin": 0, "translation": [9, 9, 9]},
            ],
            [(joints, "VEC4", {}), (weights, "VEC4", {}), (ibm.reshape(2, 16), "MAT4", {})],
            {"JOINTS_0": 1, "WEIGHTS_0": 2},
            skins=[{"joints": [0, 1], "inverseBindMatrices": 3}],
        )

    def test_skin_follows_joints(self):
        av = self.skinned()
        node, prim = av.nodes[2], av.meshes[0].primitives[0]
        self.assertTrue(av.is_skinned(node, prim))
        np.testing.assert_allclose(av.skin_vertices(node, prim)[0], TRI, atol=1e-6)  # bind pose
        av.nodes[1].quat = np.array([0, 0, SQRT_HALF, SQRT_HALF], np.float32)  # Head +90 deg about Z
        av.update_world_matrices()
        rot = lambda v: np.array([-(v[1] - 2), v[0] + 2, v[2]])  # noqa: E731  (about (0, 2, 0))
        want = [TRI[0], rot(TRI[1]), 0.5 * (TRI[2] + rot(TRI[2]))]
        np.testing.assert_allclose(av.skin_vertices(node, prim)[0], want, atol=1e-6)

    def test_head_bone_is_the_joint_not_the_mesh(self):
        self.assertEqual(OpenXRAvatarDriver(self.skinned()).bone_slots[2].name, "Head")


class DriverTests(Case):
    def test_bone_names(self):
        cases = {
            "cn_neckBase_jnt": 0, "neck_01": 0, "mixamorig:Neck": 1, "mixamorigHead": 2, "Head": 2,
            "mixamorig:LeftEye": 3, "eye_R": 4, "CC_Base_L_Eye": 3, "righteye": 4,
            "LeftEyebrow": None, "HeadTop_End": None, "eyelid_L": None, "Headphones": None,
        }
        self.assertEqual({n: _bone_slot(n) for n in cases}, cases)

    def head_yaw(self, nodes, yaw_deg=30.0) -> tuple[float, np.ndarray]:
        av = self.load(nodes)
        drv = OpenXRAvatarDriver(av, mirror=False)
        head = drv.bone_slots[2]
        rest = head.world_matrix[:3, :3].copy()
        z = np.zeros(3, np.float32)
        drv.apply_frame(np.zeros(68, np.float32), np.array([0, np.radians(yaw_deg), 0]), z, z, immediate=True)
        turn = head.world_matrix[:3, :3] @ rest.T
        return float(np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))), turn

    def test_full_head_turn_for_any_neck(self):
        rigs = {
            "bundled": ["cn_neckBase_jnt", "cn_neckMid_jnt", "cn_head_jnt"],
            "mixamo": ["mixamorig:Neck", "mixamorig:Head"],
            "head only": ["Head"],
        }
        for label, names in rigs.items():
            with self.subTest(label):
                nodes = [{"name": n, "children": [i + 1]} for i, n in enumerate(names)] + [{"mesh": 0}]
                self.assertAlmostEqual(self.head_yaw(nodes)[0], 30.0, places=2)

    def test_rest_rotation_does_not_change_the_turn_axis(self):
        q = [SQRT_HALF, 0, 0, SQRT_HALF]  # 90 deg about X
        nodes = [
            {"name": "Armature", "rotation": q, "children": [1]},
            {"name": "Neck", "rotation": q, "children": [2]},
            {"name": "Head", "rotation": q, "children": [3]},
            {"mesh": 0},
        ]
        np.testing.assert_allclose(self.head_yaw(nodes)[1], S.rot_y(30), atol=1e-5)

    def test_bundled_avatars(self):
        for i in range(1, 5):
            path = S.REPO_ROOT / f"public/avatars/avatar{i}.glb"
            if not path.exists():
                self.skipTest("avatars not present")
            av = GlbAvatar.load(path)
            drv = OpenXRAvatarDriver(av)
            self.assertEqual((drv.matched_bones, drv.matched_morphs, av.warnings), (5, 68, []))
            self.assertEqual([n.name for n in drv.bone_slots],
                             ["cn_neckBase_jnt", "cn_neckMid_jnt", "cn_head_jnt", "lf_eye_jnt", "rt_eye_jnt"])


if __name__ == "__main__":
    unittest.main()
