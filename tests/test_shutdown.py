"""Does stopping the program give the camera back?

The RB3's cam-server lets one client own the camera. If main.py exits without
cap.release(), the next start fails with "Failed to Open Camera!".

    python -m unittest tests.test_shutdown -v
"""

import contextlib
import io
import signal
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import tests.synthetic  # noqa: F401  (stubs torch / viser / serial when missing)
import tequila.config as cfg
import tequila.threads as th
from tests.test_visual_displacement import load_rb3_main


class FakeCamera:
    """Stands in for cv2.VideoCapture and records whether it was released."""

    def __init__(self, *_):
        self.released = False
        self.reads = 0

    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def read(self):
        if self.released:
            raise AssertionError("read after release")
        time.sleep(0.03)                        # one 30 fps frame
        self.reads += 1
        return True, np.full((72, 128, 3), 120, np.uint8)

    def release(self):
        self.released = True


class FakeSerial:
    """pyserial's behaviour that matters: a read on a closed port raises."""

    def __init__(self):
        self.log = []
        self.open = True

    def read(self, _):
        time.sleep(0.05)
        if not self.open:
            raise TypeError("'NoneType' object cannot be interpreted as an integer")
        return b""

    def write(self, data):
        self.log.append(data.decode())

    def close(self):
        self.open = False
        self.log.append("closed")


class ShutdownTest(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}
        self.addCleanup(lambda: [setattr(cfg, k, v) for k, v in saved.items()])
        self.addCleanup(th.motion_gate.release)
        self.addCleanup(th.stop_event.clear)
        th.stop_event.clear()
        th.motion_gate.release()
        self.crashes = []
        for p in (mock.patch.object(threading, "excepthook", self.crashes.append),
                  contextlib.redirect_stdout(io.StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)


class CameraRelease(ShutdownTest):
    def stop_while(self, **config):
        for k, v in config.items():
            setattr(cfg, k, v)
        with mock.patch.object(th.cv2, "VideoCapture", FakeCamera):
            cap = th.CaptureThread("0", interval=3.0, frame_skip=1)
        cap.start()
        time.sleep(0.4)
        t0 = time.time()
        th.stop_pipeline()
        self.assertTrue(cap.cap.released)
        self.assertFalse(cap.is_alive())
        self.assertEqual(self.crashes, [])
        return time.time() - t0

    def test_while_feeding_the_tracker(self):
        self.assertLess(self.stop_while(VO_TRACK_ENABLED=True, STOP_AND_GO=False), 1.0)

    def test_while_sleeping_between_captures(self):
        self.assertLess(self.stop_while(VO_TRACK_ENABLED=False, STOP_AND_GO=False), 1.0)

    def test_while_the_robot_is_held_for_a_frame(self):
        self.assertLess(self.stop_while(VO_TRACK_ENABLED=True, STOP_AND_GO=True,
                                        STOP_AND_GO_TIMEOUT_S=12.0), 1.0)

    def test_when_the_capture_thread_itself_fails(self):
        with mock.patch.object(th.cv2, "VideoCapture", FakeCamera):
            cap = th.CaptureThread("0", interval=3.0, frame_skip=1)
        cap.cap.read = mock.Mock(side_effect=RuntimeError("camera glitch"))
        cap.start()
        cap.join(5)
        self.assertTrue(cap.cap.released)

    def test_second_ctrl_c_does_not_cut_the_release_short(self):
        cfg.VO_TRACK_ENABLED = cfg.STOP_AND_GO = False
        with mock.patch.object(th.cv2, "VideoCapture", FakeCamera):
            cap = th.CaptureThread("0", interval=3.0, frame_skip=1)
        real_join = cap.join

        def join_with_impatient_user(timeout=None):
            signal.raise_signal(signal.SIGINT)
            real_join(timeout)

        cap.join = join_with_impatient_user
        cap.start()
        before = signal.getsignal(signal.SIGINT)
        th.stop_pipeline()
        self.assertTrue(cap.cap.released)
        self.assertIs(signal.getsignal(signal.SIGINT), before)


class RobotMain(ShutdownTest):
    def run_main(self, interrupt):
        """Run the real rb3 main() until `interrupt` is raised from the viewer."""
        rb3 = load_rb3_main()
        cameras = []

        def open_camera(*a):
            cameras.append(FakeCamera(*a))
            return cameras[-1]

        def viewer(**_):
            time.sleep(0.5)
            raise interrupt

        ser = FakeSerial()

        def connect(hw, retries=10):
            hw._ser, hw._running = ser, True
            hw._reader_thread = threading.Thread(target=hw._reader, daemon=True)
            hw._reader_thread.start()
            return True

        old_term = signal.getsignal(signal.SIGTERM)
        self.addCleanup(signal.signal, signal.SIGTERM, old_term)
        with mock.patch.object(th.cv2, "VideoCapture", open_camera), \
                mock.patch.object(th, "frame_to_result", lambda *_: None), \
                mock.patch.object(rb3, "load_model", lambda _: None), \
                mock.patch.object(rb3, "torch", SimpleNamespace(
                    cuda=SimpleNamespace(is_available=lambda: False))), \
                mock.patch.object(rb3, "viser", SimpleNamespace(ViserServer=viewer)), \
                mock.patch.object(rb3.HardwareBridge, "connect", connect), \
                mock.patch.object(sys, "argv", ["main.py"]):
            try:
                rb3.main()
            except OSError:
                pass
        # Judged at the moment main() returns: that is when Python would exit.
        return cameras[0].released, ser.log, [t.name for t in threading.enumerate()]

    def check(self, interrupt):
        released, log, alive = self.run_main(interrupt)
        self.assertTrue(released, "main() returned with the camera still claimed")
        self.assertNotIn("CaptureThread", alive)
        self.assertEqual(log[-1], "closed")
        self.assertIn('"v_lin": 0.0', log[-2])          # wheels stopped before closing
        self.assertEqual(self.crashes, [], "a thread died during shutdown")

    def test_ctrl_c(self):
        self.check(KeyboardInterrupt())

    def test_viewer_failing_to_start(self):
        self.check(OSError("port 8080 already in use"))


if __name__ == "__main__":
    unittest.main()
