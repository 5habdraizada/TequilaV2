"""Does a wall seen several times end up as one wall?

Each simulated view gets the depth errors measured on the robot (its own scale,
some bending, noise) and a slightly wrong pose. Stacking such views shows one
copy of the wall per view.

    python -m unittest tests.test_map_fusion -v
"""

import contextlib
import io
import math
import time
import unittest
from unittest import mock

import cv2
import numpy as np

from tests.synthetic import cam_pose            # first: stubs torch when missing
import tequila.config as cfg
import tequila.threads as th
from tequila.depth import depth_edge_mask, frame_to_nav_pts
from tequila.tsdf import MapFusion
from tests.test_visual_displacement import VisualTest, running, wait_for

WALL = -2.4                                     # the far wall of the test room


def misjudge(rng, depth, scale=None, bend=0.04, noise=0.01):
    """The depth model's view of a true depth map."""
    h, w = depth.shape
    big  = rng.normal(0, 1, (3, 4)).astype(np.float32)
    fine = rng.normal(0, 1, (h // 8, w // 8)).astype(np.float32)
    s    = rng.normal(0, 0.10) if scale is None else scale
    d    = depth * np.exp(s + bend * cv2.resize(big, (w, h), interpolation=cv2.INTER_CUBIC))
    d    = d * (1 + noise * cv2.resize(fine, (w, h), interpolation=cv2.INTER_CUBIC))
    d    = d.astype(np.float32)
    return np.where(depth_edge_mask(d), d, 0)


class MapFusionTest(VisualTest):
    def fuse(self, views, **settings):
        """views: (pose believed, image, depth). Returns the settled map."""
        m = MapFusion(cfg.TSDF_VOXEL_M, cfg.TSDF_TRUNC_M, cfg.NAV_MAX_DEPTH_M)
        for k, v in settings.items():
            setattr(m, k, v)
        for T, img, depth in views:
            m.add(img, depth, self.cam.focal, self.cam.cx, self.cam.cy, T)
        while m.settle(4):
            pass
        return m

    def stack(self, views):
        """The map without fusion."""
        out = []
        for T, img, depth in views:
            p = frame_to_nav_pts(img, depth, self.cam.focal)[0]
            out.append(p @ T[:3, :3].T + T[:3, 3])
        return np.concatenate(out)

    def wall(self, pts):
        """z of the points on a clear patch of the far wall, however far off."""
        on = ((pts[:, 2] < -1.6) & (np.abs(pts[:, 0]) < 0.6)
              & (pts[:, 1] > 0.2) & (pts[:, 1] < 1.0))
        return pts[on, 2]

    def thickness(self, pts):
        z = self.wall(pts)
        self.assertGreater(len(z), 50, "the wall is missing from the map")
        return float(np.subtract(*np.percentile(z, [95, 5])))

    def views(self, places, scales=None, yaw=0.0, pos=0.0, **errors):
        rng = np.random.default_rng(3)
        out = []
        for k, (x, z, a) in enumerate(places):
            img, d = self.cam.rectified(cam_pose(x, z, a))
            d      = misjudge(rng, d, None if scales is None else scales[k], **errors)
            out.append((cam_pose(x + rng.normal(0, pos), z + rng.normal(0, pos),
                                 a + rng.normal(0, yaw)), img, d))
        return out

    FOUR = [(0, -0.6, 0), (0.15, -0.5, 8), (-0.2, -0.7, -10), (0.1, -0.9, 5)]

    def test_four_views_of_a_wall_give_one_wall(self):
        """Depth 10 % short to 10 % long: copies up to 35 cm apart."""
        views = self.views(self.FOUR, scales=(-0.10, 0.10, 0.03, -0.04), yaw=1.0, pos=0.015)
        pts   = self.fuse(views).surface()[0]
        self.assertGreater(self.thickness(self.stack(views)), 0.25)
        self.assertLess(self.thickness(pts), 0.10)
        # No view is right, so the wall belongs at their average, not at the first.
        self.assertAlmostEqual(float(np.median(self.wall(pts))), WALL, delta=0.10)

    def test_good_depth_is_left_alone(self):
        m = self.fuse(self.views(self.FOUR, scales=(0,) * 4, bend=0, noise=0.01))
        for v in m.views.values():
            self.assertLess(np.abs(v["x"]).max(), 0.02)
        self.assertAlmostEqual(float(np.median(self.wall(m.surface()[0]))), WALL, delta=0.02)

    def test_noise_does_not_shrink_the_map(self):
        """Measured in metres, the mismatch is smallest for a map of size zero."""
        m = self.fuse(self.views(self.FOUR, scales=(0,) * 4, bend=0, noise=0.03))
        mean = np.mean([v["x"][:12].mean() for v in m.views.values()])
        self.assertLess(abs(mean), 0.02)

    def test_drive_round_the_room(self):
        turns  = [2 * math.pi * k / 14 for k in range(16)]
        places = [(0.7 * math.sin(a), 0.7 * math.cos(a), math.degrees(a) + 90) for a in turns]
        views  = self.views(places, yaw=1.5, pos=0.02)

        def off(pts):
            true = np.full(len(pts), np.inf)
            for axis, v in self.room.planes:
                true = np.minimum(true, np.abs(pts[:, axis] - v))
            for lo, hi in self.room.boxes:
                out  = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0), axis=1)
                true = np.minimum(true, out)
            return float((true > 0.10).mean())

        self.assertGreater(off(self.stack(views)), 0.15)
        self.assertLess(off(self.fuse(views).surface()[0]), 0.06)

    def test_taking_a_view_out_leaves_no_trace(self):
        (T1, img1, d1), (T2, img2, d2) = self.views(self.FOUR[:2])
        cam = self.cam.focal, self.cam.cx, self.cam.cy
        rgb1, rgb2 = (i[..., ::-1].astype(np.float32) / 255 for i in (img1, img2))
        vox = MapFusion(0.03, 0.12, 4.0).voxels
        vox.add(d1, rgb1, *cam, T1)
        n, before = vox.n, vox.weight[:vox.n].copy()
        blocks = vox.add(d2, rgb2, *cam, T2)
        self.assertGreater(np.abs(vox.weight[:n] - before).max(), 0.1)
        vox.remove(d2, rgb2, *cam, T2, blocks)
        self.assertLess(np.abs(vox.weight[:n] - before).max(), 1e-3)
        self.assertLess(np.abs(vox.weight[n:vox.n]).max(initial=0), 1e-3)

    def test_unrelated_views_do_not_touch_each_other(self):
        m = self.fuse(self.views([(0, 0, 0), (0, 0, 180)]))
        self.assertEqual(m.pairs, {})
        for v in m.views.values():
            self.assertEqual(np.abs(v["x"]).max(), 0)

    def test_changing_the_fov_keeps_the_map(self):
        """The viewer's FOV slider changes the focal length mid-run."""
        views = self.views(self.FOUR[:2])
        m = self.fuse(views[:1])
        n = len(m.surface()[0])
        T, img, d = views[1]
        m.add(img, d, self.cam.focal * 1.2, self.cam.cx, self.cam.cy, T)
        self.assertGreater(len(m.surface()[0]), n)

    def test_memory_is_bounded(self):
        m = self.fuse(self.views(self.FOUR + self.FOUR), MAX_VIEWS=3)
        self.assertEqual(sorted(m.views), [5, 6, 7])
        self.assertTrue(all(k in m.views for pair in m.pairs for k in pair))

    def test_in_the_live_map_thread(self):
        """Through the real NavmeshThread: one wall on screen and in the planner."""
        self.assertTrue(cfg.USE_TSDF, "the RB3 config should use the fused map")
        views = self.views(self.FOUR, scales=(-0.10, 0.10, 0.03, -0.04), yaw=1.0, pos=0.015)
        cfg.MAP_MAX_DEPTH_M = 3.0
        self.addCleanup(setattr, cfg, "MAP_MAX_DEPTH_M", 2.0)
        nav  = th.NavmeshThread(1)
        last = None
        # REDO 0: earlier views are only ever updated while the robot stands still.
        with mock.patch.object(MapFusion, "REDO", 0), running(nav) as crashes:
            for T, img, d in views:
                clouds = frame_to_nav_pts(img, d, self.cam.focal)
                th.motion_gate.hold()
                th.pts_queue.put((*clouds, img, d, self.cam.focal, self.cam.cx, self.cam.cy, T))
                wait_for(lambda: not th.motion_gate.blocked, crashes)
            time.sleep(2.0)                     # standing still: earlier views catch up
            last = th.map_queue.get_nowait()
            planner = nav._nav_input[0]
        self.assertEqual(last["frame_count"], 4)
        self.assertLess(self.thickness(last["pts"]), 0.10)
        self.assertLess(self.thickness(planner), 0.12)


del VisualTest      # or unittest would collect the imported base class again


if __name__ == "__main__":
    unittest.main()
