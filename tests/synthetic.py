"""A textured room with exact ground truth, for testing visual displacement.

Everything the visual pipeline consumes is rendered from a known camera pose:
the raw fisheye frame the RB3's sensor would produce, the rectified frame the
depth model sees, and the metric depth map.  Because the pose is known exactly,
an estimated displacement can be compared against the truth in metres and
degrees, with no robot and no depth network in the loop.

Poses are 4x4 camera-to-world matrices in the pipeline's nav convention
(Y up, camera looks along its own -Z), the same as make_odom_source() returns.
"""

import math
import os
import sys
import types

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def stub_missing_modules() -> None:
    """Let tequila.depth / rb3 main import without torch, viser or pyserial.

    Only the depth *network*, the web viewer and the serial port need those, and
    no test touches them.  Installed packages are always preferred.
    """
    for name in ("torch", "viser", "serial", "serial.tools",
                 "serial.tools.list_ports"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, sys.modules[name])


stub_missing_modules()

import tequila.config as cfg            # noqa: E402
import tequila.depth as depth_mod       # noqa: E402

F = np.diag([1.0, -1.0, -1.0])          # standard camera <-> nav camera


# ── Poses ────────────────────────────────────────────────────────────────────

def cam_pose(x: float, z: float, heading_deg: float, height: float = 0.0) -> np.ndarray:
    """Camera pose for a robot at (x, z).  heading 0 looks along world -Z,
    positive turns left (counter-clockwise seen from above)."""
    a = math.radians(heading_deg)
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    T[:3, 3] = [x, height, z]
    return T


def rel_pose(T_prev: np.ndarray, T_curr: np.ndarray) -> np.ndarray:
    """Ground-truth T_rel, in the convention vo_align/track_align return."""
    return np.linalg.inv(T_prev) @ T_curr


def rot_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def yaw_deg(R: np.ndarray) -> float:
    """Signed heading of a camera rotation, same convention as cam_pose()."""
    f = R @ np.array([0.0, 0.0, -1.0])
    return math.degrees(math.atan2(-f[0], -f[2]))


def pose_error(R: np.ndarray, t: np.ndarray, T_true: np.ndarray) -> tuple[float, float]:
    """(translation error in metres, rotation error in degrees)."""
    return (float(np.linalg.norm(np.asarray(t) - T_true[:3, 3])),
            rot_deg(R.T @ T_true[:3, :3]))


# ── Scene ────────────────────────────────────────────────────────────────────

def _texture(rng: np.random.Generator, size: int = 1024) -> np.ndarray:
    """Multi-scale noise plus hard-edged patches: posters, sockets, clutter."""
    tex = np.zeros((size, size, 3), np.float32)
    for cells, amp in ((8, 40), (32, 35), (128, 35), (256, 25)):
        n = rng.uniform(-1, 1, (cells, cells, 3)).astype(np.float32)
        tex += amp * cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC)
    tex += 125
    for _ in range(60):
        x, y = rng.integers(0, size - 80, 2)
        w, h = rng.integers(12, 80, 2)
        tex[y:y + h, x:x + w] = rng.uniform(30, 225, 3)
    return np.clip(cv2.GaussianBlur(tex, (0, 0), 1.0), 0, 255)


class Room:
    """Box room with furniture-sized boxes, ray-cast with exact depth.

    The camera sits at world y = 0 and the floor `cam_height` below it, which is
    where PLANAR_LOCK pins the camera in the real pipeline.
    """

    PX_PER_M = 170.0

    def __init__(self, half_w: float = 2.2, half_d: float = 2.4,
                 cam_height: float = 0.2, ceiling: float = 2.3,
                 seed: int = 0, textured: bool = True) -> None:
        rng = np.random.default_rng(seed)
        y0, y1 = -cam_height, ceiling
        # (axis, value, texture): the six room planes
        self.planes = [(0, -half_w), (0, half_w), (2, -half_d), (2, half_d),
                       (1, y0), (1, y1)]
        # (min corner, max corner): furniture
        self.boxes = [
            ((-1.5, y0, -1.9), (-0.8, 0.5, -1.4)),
            ((0.7, y0, -2.1), (1.2, 0.9, -1.7)),
            ((1.5, y0, -0.6), (2.0, 0.4, 0.3)),
            ((-2.0, y0, 0.2), (-1.6, 0.7, 0.9)),
            ((-0.3, y0, 1.6), (0.5, 0.6, 2.1)),
        ]
        n = len(self.planes) + len(self.boxes)
        if textured:
            self.tex = [_texture(rng) for _ in range(n)]
        else:
            self.tex = [np.full((1024, 1024, 3), 128.0, np.float32)] * n

    def cast(self, T: np.ndarray, rays_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Render rays given in standard camera coords with z = 1, shape (H,W,3).

        Returns (bgr uint8, depth along the optical axis in metres).
        """
        h, w = rays_std.shape[:2]
        d = (rays_std.reshape(-1, 3) @ F @ T[:3, :3].T).astype(np.float64)
        o = T[:3, 3]
        best = np.full(len(d), np.inf)
        surf = np.full(len(d), -1, np.int32)
        axis = np.zeros(len(d), np.int8)
        safe = np.where(np.abs(d) > 1e-9, d, 1e-9)

        for i, (ax, val) in enumerate(self.planes):
            t = (val - o[ax]) / safe[:, ax]
            hit = (t > 1e-3) & (t < best)
            best[hit], surf[hit], axis[hit] = t[hit], i, ax
        for j, (lo, hi) in enumerate(self.boxes):
            t0, t1 = (np.array(lo) - o) / safe, (np.array(hi) - o) / safe
            near, far = np.minimum(t0, t1), np.maximum(t0, t1)
            tn, tf = near.max(axis=1), far.min(axis=1)
            hit = (tn < tf) & (tn > 1e-3) & (tn < best)
            best[hit], surf[hit] = tn[hit], len(self.planes) + j
            axis[hit] = near[hit].argmax(axis=1)

        p = o + best[:, None] * d
        ua = np.where(axis == 0, p[:, 2], p[:, 0])
        va = np.where(axis == 1, p[:, 2], p[:, 1])
        out = np.zeros((len(d), 3), np.float32)
        for i, tex in enumerate(self.tex):
            m = surf == i
            if m.any():
                mu = ((ua[m] * self.PX_PER_M + 500) % 1023).astype(np.float32)
                mv = ((va[m] * self.PX_PER_M + 500) % 1023).astype(np.float32)
                # remap caps a dimension at 32767, so feed it in rows
                n = int(m.sum())
                pad = -n % 4096
                mu, mv = np.pad(mu, (0, pad)), np.pad(mv, (0, pad))
                s = cv2.remap(tex, mu.reshape(-1, 4096), mv.reshape(-1, 4096),
                              cv2.INTER_LINEAR)
                out[m] = s.reshape(-1, 3)[:n]
        # z-component of the standard ray is 1, so the ray parameter IS the depth
        return (np.clip(out, 0, 255).astype(np.uint8).reshape(h, w, 3),
                best.reshape(h, w).astype(np.float32))


# ── Cameras ──────────────────────────────────────────────────────────────────

def pinhole_rays(w: int, h: int, focal: float) -> np.ndarray:
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.dstack([(u - w / 2) / focal, (v - h / 2) / focal, np.ones_like(u)])


class RB3Camera:
    """The RB3's optics: raw 1280x720 fisheye in, rectified inference frame out.

    raw() inverts the project's own measured calibration, so pushing its output
    through the pipeline's preprocessing must land on rectified() again.  That
    round trip is itself one of the tests.
    """

    RAW_WH = (1280, 720)

    def __init__(self, room: Room) -> None:
        self.room = room
        self.w = cfg.INFER_WIDTH
        self.h = int(self.RAW_WH[1] * self.w / self.RAW_WH[0])
        self.focal = (self.w / 2) / math.tan(math.radians(cfg.UNDISTORT_FOV_DEG / 2))
        self.cx, self.cy = self.w / 2, self.h / 2
        self._rays = pinhole_rays(self.w, self.h, self.focal)
        self._raw_rays = None

    def _fisheye_rays(self) -> np.ndarray:
        if self._raw_rays is None:
            K, D, _ = depth_mod._load_calibration()
            w, h = self.RAW_WH
            uv = np.dstack(np.meshgrid(np.arange(w, dtype=np.float64),
                                       np.arange(h, dtype=np.float64)))
            xy = np.dstack([(uv[..., 0] - K[0, 2]) / K[0, 0],
                            (uv[..., 1] - K[1, 2]) / K[1, 1]])
            r = np.linalg.norm(xy, axis=2)                 # distorted angle
            # Invert r = th(1 + k1 th^2 + ...) on a dense table, up to 80 deg.
            th = np.linspace(0, math.radians(80), 20000)
            k = D.ravel()
            r_of = th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8)
            mono = np.maximum.accumulate(r_of)
            theta = np.interp(r, mono, th)
            s = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 1.0)
            self._raw_rays = np.dstack([xy[..., 0] * s, xy[..., 1] * s, np.ones_like(r)])
        return self._raw_rays

    def raw(self, T: np.ndarray) -> np.ndarray:
        """What cv2.VideoCapture hands CaptureThread: unrectified 1280x720 BGR."""
        return self.room.cast(T, self._fisheye_rays())[0]

    def rectified(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(image, depth) as run_inference() would return with a perfect network."""
        return self.room.cast(T, self._rays)


def use_rb3_config() -> dict:
    """Apply the RB3 overrides to tequila.config; returns the values to restore."""
    path = os.path.join(ROOT, "robot_deploy", "rb3", "config.py")
    ns: dict = {}
    with open(path, encoding="utf-8") as f:
        exec(compile(f.read(), path, "exec"), ns)          # noqa: S102 — our own config
    saved = {}
    for name, val in ns.items():
        if name.isupper() and hasattr(cfg, name):
            saved[name] = getattr(cfg, name)
            setattr(cfg, name, val)
    return saved


def restore_config(saved: dict) -> None:
    for name, val in saved.items():
        setattr(cfg, name, val)
