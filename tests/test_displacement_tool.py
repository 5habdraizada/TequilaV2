"""tools/displacement_test.py against a robot that really moves 30 cm.

    python -m unittest tests.test_displacement_tool -v
"""

import contextlib
import importlib.util
import io
import os
import signal
import sys
from unittest import mock

import numpy as np

from tests.synthetic import ROOT, cam_pose      # first: stubs torch when missing
import tequila.config as cfg
from tequila.depth import prepare_frame
from tests.test_visual_displacement import VisualTest


def load_tool():
    path = os.path.join(ROOT, "tools", "displacement_test.py")
    spec = importlib.util.spec_from_file_location("displacement_test", path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "path", list(sys.path)):
        spec.loader.exec_module(mod)
    return mod


class Robot:
    """Moved by hand between marks. Its camera, like a real one with a one-slot
    buffer, first hands back the picture taken before the move."""

    def __init__(self, cam, depth_error=1.0):
        self.cam, self.depth_error = cam, depth_error
        self.views, self.place, self.buffered, self.released = {}, None, None, False

    def put(self, *pose):
        self.place = pose
        if pose not in self.views:
            T = cam_pose(*pose)
            self.views[pose] = (self.cam.raw(T), self.cam.rectified(T)[1])
        if self.buffered is None:
            self.buffered = pose

    def isOpened(self):
        return True

    def read(self):
        seen, self.buffered = self.buffered, self.place
        return True, self.views[seen][0].copy()

    def release(self):
        self.released = True

    def infer(self, frame):
        img, focal, cx, cy = prepare_frame(frame)
        depth = next(d for raw, d in self.views.values() if np.array_equal(raw, frame))
        return img, depth * self.depth_error, focal, cx, cy


NEAR, FAR = (0, 0.1, 0), (0, -0.2, 0)          # 30 cm apart, straight ahead


class DisplacementTool(VisualTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.tool = load_tool()

    def go(self, places, depth_error=1.0):
        """Press Enter once at each place, then q. Returns (shifts, screen, robot)."""
        robot, todo = Robot(self.cam, depth_error), list(places)

        def ask(_):
            if not todo:
                return "q"
            robot.put(*todo.pop(0))
            return ""

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            shifts = self.tool.run(robot, robot.infer, ask=ask)
            self.tool.summarise(shifts, 0.30)
        return shifts, out.getvalue(), robot

    def test_measures_the_move_both_ways(self):
        shifts, screen, _ = self.go([NEAR, FAR, NEAR, FAR, NEAR])
        self.assertEqual(len(shifts), 4)
        for s in shifts:
            self.assertAlmostEqual(s, 0.30, delta=0.01)
        self.assertEqual(screen.count("m forward"), 2)
        self.assertEqual(screen.count("m back"), 2)
        self.assertEqual(screen.count("TAKEN"), 5)
        self.assertIn("Nothing to change", screen)

    def test_reports_the_scale_when_depth_reads_long(self):
        shifts, screen, _ = self.go([NEAR, FAR, NEAR, FAR, NEAR], depth_error=1.2)
        self.assertAlmostEqual(np.mean(shifts), 0.36, delta=0.012)
        line = next(x for x in screen.splitlines() if "DEPTH_SCALE  =" in x)
        self.assertAlmostEqual(float(line.split()[2]), cfg.DEPTH_SCALE / 1.2, delta=0.015)

    def test_leaves_out_moves_that_prove_nothing(self):
        crooked = (0, -0.2, 8)
        shifts, screen, _ = self.go([NEAR, NEAR, crooked])
        self.assertEqual(shifts, [])
        self.assertIn("did not move", screen)
        self.assertIn("straighter", screen)

    def test_scattered_readings_never_suggest_a_scale(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.tool.summarise([0.25, 0.45, 0.30, 0.50], 0.30)
        self.assertIn("Leave DEPTH_SCALE alone", out.getvalue())
        self.assertNotIn("DEPTH_SCALE  =", out.getvalue())

    def run_main(self, ask):
        robot = Robot(self.cam)
        robot.put(*NEAR)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        import tequila.depth as depth
        with mock.patch.object(self.tool.cv2, "VideoCapture", lambda *_: robot), \
                mock.patch.object(depth, "load_model", lambda _: None), \
                mock.patch.object(depth, "run_inference", lambda f, _: robot.infer(f)), \
                mock.patch.object(self.tool, "apply_rb3_overrides", lambda: True), \
                mock.patch("builtins.input", ask), \
                mock.patch.object(sys, "argv", ["displacement_test.py"]), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                self.tool.main()
            except ZeroDivisionError:
                pass
        return robot

    def test_camera_is_released_however_it_ends(self):
        for end in (KeyboardInterrupt, EOFError, ZeroDivisionError):
            with self.subTest(end.__name__):
                presses = iter(["", end])

                def ask(_):
                    p = next(presses)
                    if p == "":
                        return p
                    raise p
                self.assertTrue(self.run_main(ask).released)


del VisualTest      # or unittest would collect the imported base class again
