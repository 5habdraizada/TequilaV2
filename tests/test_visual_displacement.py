"""Does the displacement measured from the camera match how the camera moved?

Every test moves a camera by a known amount through a synthetic room and
compares the pipeline's answer with the truth.  No robot, camera, GPU, depth
network or internet needed:

    python -m unittest discover -s tests -t . -v

The layers are tested separately, so a failure says where the garbage starts:

  Estimators     vo_align / track_align on ideal frames: is the maths right?
  Preprocessing  raw fisheye frames: do all consumers see the same geometry?
  VOThread       live tracking between depth frames
  NavmeshThread  visual-only placement: is the measured motion actually kept?
  EkfFusion      do vision and odometry speak the same coordinates?
"""

import contextlib
import importlib.util
import io
import math
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from tests.synthetic import (ROOT, RB3Camera, Room, cam_pose, pose_error, rel_pose,
                             restore_config, rot_deg, use_rb3_config, yaw_deg)

import tequila.config as cfg
import tequila.threads as th
from tequila.depth import depth_edge_mask, frame_to_nav_pts, prepare_frame
from tequila.odometry import icp_align, make_anchor, track_align, vo_align


def load_rb3_main():
    """Import robot_deploy/rb3/main.py (it expects its own folder on sys.path)."""
    rb3 = os.path.join(ROOT, "robot_deploy", "rb3")
    with mock.patch.object(sys, "path", [rb3, *sys.path]):
        spec = importlib.util.spec_from_file_location("rb3_main", os.path.join(rb3, "main.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class VisualTest(unittest.TestCase):
    """Runs under the RB3's own config, in one shared room."""

    @classmethod
    def setUpClass(cls):
        saved = use_rb3_config()
        cls.addClassCleanup(restore_config, saved)
        cfg.USE_TSDF = False                    # Open3D is not needed here
        cfg.STOP_AND_GO_WAIT_NAVMESH = False
        cls.room = Room()
        cls.cam = RB3Camera(cls.room)

    def setUp(self):
        cv2.setRNGSeed(0)
        np.random.seed(0)

    def anchor(self, T, depth=None):
        img, d = self.cam.rectified(T)
        return make_anchor(img, d if depth is None else depth,
                           self.cam.focal, self.cam.cx, self.cam.cy)

    def sift(self, T0, T1, depth=None):
        img0, d = self.cam.rectified(T0)
        return vo_align(img0, d if depth is None else depth, self.cam.rectified(T1)[0],
                        self.cam.focal, self.cam.cx, self.cam.cy)

    def assertPose(self, R, t, T_true, cm, deg, msg=""):
        self.assertIsNotNone(R, f"{msg}: no pose found")
        e_t, e_r = pose_error(R, t, T_true)
        self.assertLess(e_t * 100, cm, f"{msg}: {e_t * 100:.1f} cm off "
                                       f"(got {np.round(t, 3)}, true {np.round(T_true[:3, 3], 3)})")
        self.assertLess(e_r, deg, f"{msg}: {e_r:.2f} deg off")


START = cam_pose(0, 0, 0)
MOVES = {                                   # new pose; START looks along -Z
    "stationary":       cam_pose(0.00,  0.00,   0),
    "3 cm forward":     cam_pose(0.00, -0.03,   0),
    "10 cm forward":    cam_pose(0.00, -0.10,   0),
    "10 cm backward":   cam_pose(0.00,  0.10,   0),
    "5 cm right":       cam_pose(0.05,  0.00,   0),
    "5 deg left":       cam_pose(0.00,  0.00,   5),
    "9 deg right":      cam_pose(0.00,  0.00,  -9),
    "arc 8 cm, 6 deg":  cam_pose(-0.01, -0.08,  6),
}


class Estimators(VisualTest):
    """The two pose solvers on ideal frames with exact depth."""

    def test_sift_recovers_known_moves(self):
        for name, T in MOVES.items():
            with self.subTest(name):
                R, t, _ = self.sift(START, T)
                self.assertPose(R, t, rel_pose(START, T), cm=1.0, deg=0.3, msg=name)

    def test_tracker_recovers_known_moves(self):
        for name, T in MOVES.items():
            with self.subTest(name):
                R, t, _ = track_align(self.anchor(START), self.cam.rectified(T)[0])
                self.assertPose(R, t, rel_pose(START, T), cm=1.5, deg=0.5, msg=name)

    def test_large_turns(self):
        for deg in (20, 30, 45):
            with self.subTest(deg=deg):
                T = cam_pose(0.1, 0, deg)
                R, t, _ = self.sift(START, T)
                self.assertPose(R, t, rel_pose(START, T), cm=2.0, deg=0.5)

    def test_realistic_depth_error_stays_proportional(self):
        """The README puts depth at ~10%. That must cost ~10% of the distance
        moved, not turn into a wild pose."""
        rng = np.random.default_rng(1)
        h, w = self.cam.h, self.cam.w
        errs = {"sift": [], "klt": []}
        for _ in range(25):
            x, z = rng.uniform(-0.7, 0.7, 2)
            head, turn, step = rng.uniform(-180, 180), rng.uniform(-9, 9), rng.uniform(0.03, 0.15)
            T0 = cam_pose(x, z, head)
            f = T0[:3, :3] @ [0, 0, -1]
            T1 = cam_pose(x + step * f[0], z + step * f[2], head + turn)
            (i0, d), i1 = self.cam.rectified(T0), self.cam.rectified(T1)[0]
            local = cv2.resize(rng.normal(0, 0.04, (5, 8)).astype(np.float32), (w, h),
                               interpolation=cv2.INTER_CUBIC)
            d = (d * (1 + rng.normal(0, 0.09)) * (1 + local)).astype(np.float32)
            d = np.where(depth_edge_mask(d), d, 0)
            i0, i1 = (np.clip(i * rng.uniform(0.93, 1.07) + rng.normal(0, 4, i.shape), 0, 255)
                      .astype(np.uint8) for i in (i0, i1))
            K = (self.cam.focal, self.cam.cx, self.cam.cy)
            a = make_anchor(i0, d, *K)
            for name, (R, t, _) in (("sift", vo_align(i0, d, i1, *K)),
                                    ("klt", track_align(a, i1) if a else (None, None, 0))):
                if R is not None:
                    errs[name].append(pose_error(R, t, rel_pose(T0, T1)))
        for name, e in errs.items():
            with self.subTest(name):
                self.assertGreaterEqual(len(e), 21, "too many frames without a pose")
                cm, deg = np.median(np.array(e), axis=0) * [100, 1]
                self.assertLess(cm, 1.5)
                self.assertLess(deg, 0.3)
                self.assertLess(max(x[0] for x in e) * 100, 6.0)

    def test_translation_scales_with_depth_scale(self):
        """Camera motion is measured in units of the depth map. A wrong
        DEPTH_SCALE does not break vision, it multiplies the distance."""
        T = cam_pose(0, -0.10, 0)
        _, d = self.cam.rectified(START)
        R, t, _ = self.sift(START, T, depth=np.where(d * 1.5 <= cfg.VO_MAX_DEPTH_M, d * 1.5, 0))
        self.assertAlmostEqual(float(np.linalg.norm(t)), 0.15, delta=0.01)

    def test_unrelated_views_give_no_pose(self):
        """No shared scene must mean 'don't know', never an invented pose."""
        for deg in (120, 180, 240):
            with self.subTest(deg=deg):
                T = cam_pose(0.1, 0, deg)
                self.assertIsNone(self.sift(START, T)[0])
                self.assertIsNone(track_align(self.anchor(START), self.cam.rectified(T)[0])[0])

    def test_blank_walls_give_no_pose(self):
        cam = RB3Camera(Room(textured=False))
        img, d = cam.rectified(START)
        self.assertIsNone(make_anchor(img, d, cam.focal, cam.cx, cam.cy))
        self.assertIsNone(vo_align(img, d, img, cam.focal, cam.cx, cam.cy)[0])

    def test_anchor_works_in_a_room_deeper_than_the_map_limit(self):
        """MAP_MAX_DEPTH_M (2 m on the RB3) trims the display. It must not blind
        the tracker when the wall ahead is 3 m away."""
        self.assertEqual(cfg.MAP_MAX_DEPTH_M, 2.0)
        a = self.anchor(cam_pose(0, 0.6, 0))
        self.assertIsNotNone(a)
        self.assertGreater(a["n0"], 200)

    def test_icp_fitness_tells_right_from_wrong(self):
        """The ICP fallback may fail, but must not call a wrong pose a good fit."""
        def cloud(T):
            img, d = self.cam.rectified(T)
            p = frame_to_nav_pts(img, d, self.cam.focal)[0]
            return p[np.random.choice(len(p), min(cfg.ICP_SUBSAMPLE, len(p)), replace=False)]
        base = cloud(START)
        _, _, good = icp_align(cloud(cam_pose(0, -0.10, 0)), base)
        self.assertGreaterEqual(good, cfg.ICP_FITNESS_MIN)
        for deg in (30, 60, 100, 180):
            with self.subTest(deg=deg):
                T = cam_pose(0.1, 0, deg)
                R, _, fit = icp_align(cloud(T), base)
                wrong_by = rot_deg(R.T @ rel_pose(START, T)[:3, :3])
                accepted = fit >= cfg.ICP_FITNESS_MIN and rot_deg(R) < cfg.ICP_MAX_ROT_DEG
                self.assertFalse(accepted and wrong_by > 5,
                                 f"accepted a pose {wrong_by:.0f} deg off at fitness {fit:.2f}")


class Preprocessing(VisualTest):
    def test_raw_frame_rectifies_to_the_depth_image(self):
        T = cam_pose(0.2, 0.3, 25)
        img, focal, cx, cy = prepare_frame(self.cam.raw(T))
        ideal, d = self.cam.rectified(T)
        self.assertEqual(img.shape, ideal.shape)
        self.assertAlmostEqual(focal, self.cam.focal, places=3)
        R, t, _ = track_align(make_anchor(ideal, d, focal, cx, cy), img)
        self.assertPose(R, t, np.eye(4), cm=2.0, deg=0.5, msg="rectification shifts the image")


@contextlib.contextmanager
def running(thread):
    """Run a pipeline thread with its output captured. If it dies, so does the test."""
    th.stop_event.clear()
    th.reset_map_event.clear()
    th.motion_gate.release()
    for q in (th.vo_queue, th.pts_queue, th.map_queue, th.navmesh_queue):
        while not q.empty():
            q.get_nowait()
    crashes = []
    with mock.patch.object(threading, "excepthook", crashes.append), \
            mock.patch.object(th, "compute_navmesh", lambda *a, **k: None), \
            contextlib.redirect_stdout(io.StringIO()):
        thread.start()
        try:
            yield crashes
        finally:
            th.stop_event.set()
            thread.join(5)
    if crashes:
        raise AssertionError(f"{crashes[0].thread.name} died: "
                             f"{crashes[0].exc_type.__name__}: {crashes[0].exc_value}")


def wait_for(cond, crashes, timeout=15.0):
    end = time.time() + timeout
    while not cond():
        if crashes:
            raise AssertionError(f"{crashes[0].thread.name} died: "
                                 f"{crashes[0].exc_type.__name__}: {crashes[0].exc_value}")
        if time.time() > end:
            raise AssertionError("pipeline thread did not process the frame")
        time.sleep(0.005)


class LiveTracker(VisualTest):
    """VOThread on the frames CaptureThread really sends it: raw fisheye."""

    def track(self, T_anchor, poses):
        fixes = []
        vo = th.VOThread(lambda p, R, n: fixes.append((p, R)))
        img, d = self.cam.rectified(T_anchor)
        vo.set_anchor(img, d, self.cam.focal, self.cam.cx, self.cam.cy, T_anchor)
        with running(vo) as crashes:
            for k, T in enumerate(poses, 1):
                th.vo_queue.put(self.cam.raw(T))
                wait_for(lambda: vo._attempts >= k, crashes)
            time.sleep(0.05)
        return fixes

    def test_stationary_camera_measures_no_motion(self):
        T = cam_pose(0.1, 0.2, 40)
        fixes = self.track(T, [T] * 3)
        self.assertEqual(len(fixes), 3)
        for p, R in fixes:
            self.assertPose(R, p, T, cm=2.0, deg=0.5)

    def test_follows_a_drive_between_depth_frames(self):
        """3 s at the RB3's 0.1 m/s while turning, sampled at 5 Hz."""
        poses = [cam_pose(0.004 * k, 0.4 - 0.02 * k, -1.5 * k) for k in range(16)]
        fixes = self.track(poses[0], poses[1:])
        self.assertGreaterEqual(len(fixes), 13)
        for (p, R), T in zip(fixes, poses[1:]):
            self.assertPose(R, p, T, cm=3.0, deg=1.0)

    def test_changing_the_undistort_fov_drops_the_anchor(self):
        """The viewer's FOV slider changes the focal mid-run. An anchor from the
        old focal would read the zoom as forward motion."""
        fixes = []
        vo = th.VOThread(lambda p, R, n: fixes.append((p, R)))
        img, d = self.cam.rectified(START)
        vo.set_anchor(img, d, self.cam.focal, self.cam.cx, self.cam.cy, START)
        with mock.patch.object(cfg, "UNDISTORT_FOV_DEG", 80.0), running(vo) as crashes:
            th.vo_queue.put(self.cam.raw(START))
            wait_for(lambda: vo._anchor is None, crashes)
        self.assertEqual(fixes, [])


class VisualPlacement(VisualTest):
    """NavmeshThread with no odometry: the map is placed by vision alone."""

    def place(self, poses, between=lambda: None, **kw):
        """Feed frames taken at `poses`; returns the last placed frame's info.
        `between` runs ahead of each frame after the first, as the drive would."""
        nav = th.NavmeshThread(1, **kw)
        last = None
        with running(nav) as crashes:
            for k, T in enumerate(poses):
                if k:
                    between()
                img, d = self.cam.rectified(T)
                nav_pts, map_pts, cols = frame_to_nav_pts(img, d, self.cam.focal)
                th.motion_gate.hold()
                th.pts_queue.put((nav_pts, map_pts, cols, img, d,
                                  self.cam.focal, self.cam.cx, self.cam.cy, None))
                wait_for(lambda: not th.motion_gate.blocked, crashes)
                if not th.map_queue.empty():
                    last = th.map_queue.get_nowait()
        return last

    def assertPlaced(self, last, poses, cm=3.0, deg=1.5):
        true = rel_pose(poses[0], poses[-1])
        off = np.hypot(last["cam_pos"][0] - true[0, 3], last["cam_pos"][2] - true[2, 3]) * 100
        dyaw = abs((last["cam_yaw_deg"] - yaw_deg(true[:3, :3]) + 180) % 360 - 180)
        self.assertLess(off, cm, f"position {off:.1f} cm off after {len(poses)} frames")
        self.assertLess(dyaw, deg, f"heading {dyaw:.1f} deg off after {len(poses)} frames")

    def check(self, poses, **tol):
        self.assertPlaced(self.place(poses), poses, **tol)

    def test_straight_drive(self):
        self.check([cam_pose(0, 0.3 - 0.1 * k, 0) for k in range(6)])

    def test_turning_in_place_is_not_discarded(self):
        self.check([cam_pose(0, 0, 10 * k) for k in range(6)])

    def test_slow_motion_adds_up(self):
        """Steps under VO_MIN_SHIFT_M are duplicates one by one, not in total."""
        self.check([cam_pose(0, 0.1 - 0.02 * k, 0) for k in range(12)])

    def test_large_turns_are_not_replaced_by_icp(self):
        self.check([cam_pose(0.05 * k, 0, 30 * k) for k in range(4)])

    def test_recovers_after_an_unmatchable_frame(self):
        """One view with no overlap must leave no permanent error behind."""
        self.check([cam_pose(0, 0.2, 0), cam_pose(0, 0.1, 0),
                    cam_pose(0, 0.1, 170), cam_pose(0, 0.0, 5)])

    def test_full_loop_closes(self):
        """Drive a circle and come home: 24 steps of error pile up, uncorrected."""
        ang = [math.radians(15 * k) for k in range(25)]
        self.check([cam_pose(0.4 * math.cos(a), -0.4 * math.sin(a), math.degrees(a))
                    for a in ang], cm=8.0, deg=3.0)


class EkfFusion(VisualTest):
    """Vision and the RB3's EKF have to agree on axes, signs and the mount offset."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.rb3 = load_rb3_main()
        cls.cam = RB3Camera(Room(cam_height=0.0))   # here y = 0 is the floor

    def cam_at(self, x, z, yaw):
        """Camera pose for a robot body at (x, z, yaw), via the RB3's own code."""
        return self.rb3.make_odom_source(SimpleNamespace(pose=(x, z, yaw)))()

    def test_pose_survives_the_round_trip(self):
        for pose in ((0, 0, 0), (0.3, -0.2, 1.0), (-0.5, 0.4, -2.5)):
            with self.subTest(pose):
                got = []
                ekf = SimpleNamespace(update=lambda x, z, yaw, R: got.append((x, z, yaw)))
                T = self.cam_at(*pose)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.rb3.make_vo_update_cb(ekf)(T[:3, 3], T[:3, :3], 100)
                x, z, yaw = got[0]
                self.assertAlmostEqual(x, pose[0], places=6)
                self.assertAlmostEqual(z, pose[1], places=6)
                self.assertAlmostEqual(math.remainder(yaw - pose[2], 2 * math.pi), 0, places=6)

    def test_visual_only_mode_drives_the_ekf(self):
        """--no-odom-fusion: wheels say nothing, vision alone must move the EKF."""
        ekf = self.rb3.EKF2D()
        src = self.rb3.make_odom_source(ekf)

        def three_seconds_of_pico_packets():
            for _ in range(150):
                ekf.predict(0.0, 0.0, 0.02)

        VisualPlacement.place(self, [self.cam_at(0.1 * k, 0, 0) for k in range(6)],
                              between=three_seconds_of_pico_packets, pose_source=src,
                              vo_update_cb=self.rb3.make_vo_update_cb(ekf))
        x, z, yaw = ekf.pose
        self.assertAlmostEqual(x, 0.5, delta=0.05, msg="EKF did not follow vision")
        self.assertLess(abs(z), 0.03)
        self.assertLess(abs(math.degrees(yaw)), 2.0)

    def test_vision_corrects_slipping_wheels_and_gyro_bias(self):
        """The job vision has on the robot today. Wheels over-read by 20% and the
        gyro creeps 2 deg/s; three depth cycles of 3 s, camera at 5 Hz."""
        dt, v, w = 0.02, 0.10, 0.12
        errs = {}
        for vision in (False, True):
            ekf = self.rb3.EKF2D()
            x, z, yaw = -0.3, 0.1, 0.0
            ekf.mu = np.array([x, z, yaw])
            vo = th.VOThread(self.rb3.make_vo_update_cb(ekf))
            with running(vo) as crashes:
                for step in range(450):
                    if vision and step % 150 == 0:          # a depth frame lands
                        img, d = self.cam.rectified(self.cam_at(x, z, yaw))
                        vo.set_anchor(img, d, self.cam.focal, self.cam.cx, self.cam.cy,
                                      th.planar_lock(self.rb3.make_odom_source(ekf)()))
                    yaw += w * dt
                    x += v * math.cos(yaw) * dt
                    z -= v * math.sin(yaw) * dt
                    ekf.predict(1.2 * v, 1.2 * v, dt, gyro_z=w + math.radians(2))
                    if vision and step % 10 == 9:           # 5 Hz camera frame
                        n = vo._attempts
                        th.vo_queue.put(self.cam.raw(self.cam_at(x, z, yaw)))
                        wait_for(lambda: vo._attempts > n, crashes)
                        time.sleep(0.01)
            ex, ez, eyaw = ekf.pose
            errs[vision] = (math.hypot(ex - x, ez - z),
                            abs(math.degrees(math.remainder(eyaw - yaw, 2 * math.pi))))
        self.assertLess(errs[True][0], 0.6 * errs[False][0], f"position {errs}")
        self.assertLess(errs[True][1], 0.6 * errs[False][1], f"heading {errs}")


if __name__ == "__main__":
    unittest.main()
