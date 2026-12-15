"""Is the map shown the right way up?

viser draws Z up unless told otherwise, and its objects accept misspelt
attributes without complaint, so a wrong name looks exactly like a right one.

    python -m unittest tests.test_viewer -v
"""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import tests.synthetic as syn
import tequila.threads as th
from tests.test_visual_displacement import load_rb3_main
from tequila.depth import frame_to_nav_pts


class Camera:
    """viser's CameraHandle: these names and no others."""
    __slots__ = ("position", "look_at", "up_direction", "wxyz", "fov", "near", "far")


class Anything:
    """Accepts whatever the GUI code does to it."""
    def __getattr__(self, _):
        return Anything()

    def __call__(self, *a, **_):
        return a[0] if len(a) == 1 and callable(a[0]) else Anything()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Server(Anything):
    def __init__(self):
        self.up, self.on_connect = "+z", []
        self.early = SimpleNamespace(camera=Camera())
        self.scene = SimpleNamespace(
            set_up_direction=lambda d: setattr(self, "up", d),
            add_point_cloud=lambda *a, **k: None)

    def get_clients(self):
        return {0: self.early}

    def on_client_connect(self, fn):
        self.on_connect.append(fn)


class MapIsUpright(unittest.TestCase):
    def setUp(self):
        saved = syn.use_rb3_config()
        self.addCleanup(syn.restore_config, saved)
        self.addCleanup(th.stop_event.clear)
        self.addCleanup(lambda: th.map_queue.queue.clear())
        th.stop_event.clear()

    def view(self, module, start):
        """Run a real viewer loop until it has shown one map."""
        server = Server()
        th.map_queue.queue.clear()
        th.map_queue.put({"pts": np.zeros((5, 3), np.float32),
                          "colors": np.zeros((5, 3), np.float32)})
        idle = lambda *a, **k: SimpleNamespace(start=lambda: None)      # noqa: E731
        sleep = SimpleNamespace(sleep=lambda _: th.stop_event.set(), time=lambda: 0.0)
        fake_viser = SimpleNamespace(ViserServer=lambda **_: server)
        with mock.patch.multiple(module, CaptureThread=idle, InferenceThread=idle,
                                 NavmeshThread=idle, time=sleep), \
                mock.patch.dict("sys.modules", viser=fake_viser), \
                mock.patch.object(module, "viser", fake_viser, create=True), \
                contextlib.redirect_stdout(io.StringIO()):
            start()
        self.assertEqual(server.up, "+y")
        late = SimpleNamespace(camera=Camera())
        server.on_connect[0](late)                  # a browser opened afterwards
        for client in (server.early, late):
            self.assertEqual(tuple(client.camera.up_direction), (0.0, 1.0, 0.0))

    def test_robot_viewer(self):
        rb3 = load_rb3_main()
        self.view(rb3, lambda: rb3.run_robot(
            model=None, device="cpu", source="0", port=8080, controller=None,
            state=rb3.RobotState(), odom_source=None, vo_update_cb=None, pose_source=None))

    def test_webcam_viewer(self):
        import tequila.viewer as viewer
        self.view(viewer, lambda: viewer.run_viewer(None, "cpu", "0", 1.0, 1, 1, 8080))

    def test_the_map_itself_has_y_up(self):
        """The floor is 20 cm under the camera: it must come out at y = -0.2."""
        cam = syn.RB3Camera(syn.Room(cam_height=0.2))
        img, depth = cam.rectified(syn.cam_pose(0, 0, 0))
        pts = frame_to_nav_pts(img, depth, cam.focal)[1]
        self.assertAlmostEqual(float(np.percentile(pts[:, 1], 1)), -0.2, delta=0.02)


if __name__ == "__main__":
    unittest.main()
