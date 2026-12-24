"""The GNM head and Santa. They need `gnm_head.npz` (`gnm-tracker setup --gnm-head`), so CI skips most of this."""

from __future__ import annotations

import unittest

import numpy as np

import _support as S  # noqa: F401  (stands in for TensorRT)

from gnm_tracker.app import gnm_head_santa as santa
from gnm_tracker.app import launch
from gnm_tracker.app.gnm_head_mesh import GnmHeadMeshDriver, GnmHeadMeshModel, default_gnm_head_npz_path


class SantaPartsTests(unittest.TestCase):
    def test_avatar_option(self):
        self.assertEqual(launch.resolve_avatar("Santa"), santa.SANTA)
        self.assertEqual(launch.resolve_avatar("santa-cartoon"), santa.SANTA_CARTOON)

    def test_closed_shapes_face_outwards(self):
        u = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        ring = np.stack([np.sin(u), 0 * u, np.cos(u)], axis=1)
        for v, f in (santa._ellipsoid((1, 2, 3), (1, 2, 1)), santa._tube(ring, np.full(20, 0.2), closed=True)[:2]):
            f = santa._outward(v, f)
            a, b, c = (v[f[:, k]] - v.mean(0) for k in range(3))
            self.assertGreater(np.einsum("ij,ij->", a, np.cross(b, c)), 0)


@unittest.skipUnless(default_gnm_head_npz_path().exists(), "gnm_head.npz is not downloaded")
class HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = [GnmHeadMeshModel(), santa.SantaHeadModel(), santa.SantaHeadModel(cartoon=True)]

    def pose(self, model, mirror=False, seed=0):
        rng = np.random.default_rng(seed)
        d = GnmHeadMeshDriver(model, mirror=mirror)
        d.apply_frame(rng.normal(size=383), rng.normal(size=253), np.array([0.2, 0.4, -0.1]),
                      np.array([0.1, 0.2, 0]), np.array([0.1, 0.2, 0]), immediate=True)
        return d

    def test_random_faces_give_a_usable_mesh(self):
        for model in self.models:
            d = self.pose(model)
            self.assertEqual(d.cur_positions.shape, (model.num_verts, 3))
            self.assertEqual(d.cur_normals.shape, model.colors.shape)
            self.assertLess(int(d.indices_flat.max()), model.num_verts)
            self.assertTrue(np.isfinite(d.cur_positions).all() and np.isfinite(d.cur_normals).all())
            self.assertLess(np.abs(d.cur_positions).max(), 1.0)

    def test_mirror_flips_positions_and_normals(self):
        for model in self.models:
            a, b = self.pose(model), self.pose(model, mirror=True)
            flip = np.array([-1.0, 1.0, 1.0])
            np.testing.assert_allclose(a.cur_positions * flip, b.cur_positions, atol=1e-6)
            np.testing.assert_allclose(a.cur_normals * flip, b.cur_normals, atol=1e-6)

    def test_plain_santa_stays_close_to_googles_face(self):
        n = self.models[1].num_source_verts
        plain, dressed = (self.pose(m).cur_positions for m in self.models[:2])
        face = dressed[:n:50][dressed[:n:50, 1] > 0.18]  # below it, the neck is narrowed to fit the collar
        gap = np.linalg.norm(face[:, None] - plain[None], axis=2).min(axis=1)
        self.assertLess(gap.max(), 0.006)

    def test_head_keeps_its_size_through_a_big_smile(self):
        driver = GnmHeadMeshDriver(self.models[0])
        rng = np.random.default_rng(1)
        calm = rng.normal(size=253).astype(np.float32)
        zero = np.zeros(3, dtype=np.float32)
        widths = []
        for i in range(90):
            shape = calm if i < 30 or i >= 60 else calm * 7.0  # what the model returns for a smile
            driver.apply_frame(np.zeros(383, dtype=np.float32), shape, zero, zero, zero)
            for _ in range(4):
                driver.update(1 / 60)
            widths.append(float(np.ptp(driver.cur_positions[:, 0])))
        self.assertLess(max(widths[25:]) / min(widths[25:]), 1.01)
        self.assertGreater(float(np.abs(driver.current_id).max()), 1.0)  # still this person's shape

    def test_switching_the_mirror_moves_every_part(self):
        for model in self.models:
            a, b = self.pose(model), self.pose(model, mirror=True)
            a.set_mirror(True)
            np.testing.assert_allclose(a.cur_positions, b.cur_positions, atol=1e-6)
            np.testing.assert_allclose(a.cur_normals, b.cur_normals, atol=1e-6)

    def test_nothing_covers_the_cartoons_open_eyes(self):
        model = self.models[2]
        v = GnmHeadMeshDriver(model, mirror=False).cur_positions
        for ball, _ in model._eye_parts:
            pupil = v[ball][np.argmax(v[ball][:, 2])]
            other = np.delete(v, np.r_[ball], axis=0)
            close = np.linalg.norm(other[:, :2] - pupil[:2], axis=1) < 0.012
            self.assertTrue((other[close, 2] < pupil[2]).all())

    def test_clothes_stay_still_and_the_hat_follows_the_head(self):
        for model in self.models[1:]:
            rest, posed = GnmHeadMeshDriver(model, mirror=False).cur_positions, self.pose(model).cur_positions
            moved = np.linalg.norm(posed - rest, axis=1)
            for joint, part in model.parts:
                if joint is None:
                    self.assertEqual(moved[part].max(), 0.0)
                else:
                    self.assertGreater(moved[part].max(), 0.005)


if __name__ == "__main__":
    unittest.main()
