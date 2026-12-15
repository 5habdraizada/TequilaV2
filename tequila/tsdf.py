"""
tsdf.py — fuse repeated views of the same place into one surface.

Stacking every frame's points shows a door seen four times as four doors: each
depth map is off by its own 10-20 %, so each copy lands somewhere else.  Two
steps bring them together.

1. ViewAligner finds out how wrong each view is.  Where views overlap they must
   agree on where the surface is, so all of them are solved together for the
   depth correction (a smooth field, as monocular depth bends as well as
   stretches) and the small pose shift that make them agree best.  No view is
   trusted over the others: four doors meet at their average, not at the first.
   Averaging without this step does not work, because the copies are further
   apart than the 12 cm within which voxels can be averaged.

2. VoxelMap averages the corrected views in a truncated signed distance field
   (TSDF), weighted towards close-up views, and the surface is read back out.
   A view also votes for the space in front of what it saw being empty, which
   clears away leftovers.  When later views change the correction of an earlier
   one, the old version is taken out and the new one put in.

This makes the map agree with itself.  It cannot know the true distance: if the
model reads every view 10 % long, so does the map.

Everything is in nav coords (Y up, camera looks along its own -Z), numpy only.
"""

import cv2
import numpy as np

BLOCK = 8                                   # voxels along a block edge
_CELLS = (np.stack(np.meshgrid(*[np.arange(BLOCK)] * 3, indexing="ij"), -1)
          .reshape(-1, 3).astype(np.float32) + 0.5)
_N = BLOCK ** 3


class VoxelMap:
    """Sparse TSDF: blocks of 8x8x8 voxels, allocated only around surfaces."""

    HALF = np.array([128, 32, 128])         # index range in blocks, each way

    def __init__(self, voxel_m: float, trunc_m: float, max_depth_m: float,
                 trunc_rel: float = 0.05) -> None:
        self.voxel, self.trunc, self.trunc_rel = voxel_m, trunc_m, trunc_rel
        self.max_depth = max_depth_m
        self.reset()

    def reset(self) -> None:
        self.index  = np.full(2 * self.HALF, -1, np.int32)   # block coords -> slot
        self.n      = 0
        self.coords = np.zeros((256, 3), np.int32)
        self.dist   = np.zeros((256, _N), np.float32)        # sum of weight * distance
        self.weight = np.zeros((256, _N), np.float32)
        self.color  = np.zeros((256, _N, 3), np.float32)     # sum of weight * rgb
        self.seen   = np.full((256, _N), np.inf, np.float32)  # closest view, metres

    def _trunc(self, depth):
        return np.maximum(self.trunc, self.trunc_rel * depth)

    def _allocate(self, blocks: np.ndarray) -> None:
        inside = ((blocks >= -self.HALF) & (blocks < self.HALF)).all(axis=1)
        b      = blocks[inside] + self.HALF
        key    = np.unique((b[:, 0] << 20) | (b[:, 1] << 10) | b[:, 2])
        b      = np.stack([key >> 20, (key >> 10) & 1023, key & 1023], axis=1)
        b      = b[self.index[b[:, 0], b[:, 1], b[:, 2]] < 0]
        end    = self.n + len(b)
        while end > len(self.coords):
            for name in ("coords", "dist", "weight", "color", "seen"):
                a     = getattr(self, name)
                extra = np.full_like(a, np.inf) if name == "seen" else np.zeros_like(a)
                setattr(self, name, np.concatenate([a, extra]))
        self.index[b[:, 0], b[:, 1], b[:, 2]] = np.arange(self.n, end)
        self.coords[self.n:end] = b - self.HALF
        self.n = end

    def _blocks_for(self, depth, f, cx, cy, R, t) -> np.ndarray:
        """Allocate blocks around the surface; return every block this view informs."""
        h, w = depth.shape
        edge = self.voxel * BLOCK
        s    = depth[1::4, 1::4]
        v, u = np.nonzero((s > 0) & (s < self.max_depth))
        z    = s[v, u]
        ray  = np.stack([(u * 4 + 1 - cx) / f, -(v * 4 + 1 - cy) / f,
                         -np.ones(len(u))], axis=1).astype(np.float32) @ R.T
        self._allocate(np.concatenate([
            np.floor((t + ray * (z + k * self._trunc(z))[:, None]) / edge).astype(np.int64)
            for k in (-1.0, -0.5, 0.0, 0.5, 1.0)]))

        c    = ((self.coords[:self.n].astype(np.float32) + 0.5) * edge - t) @ R
        r    = edge * 0.87                                   # block's half diagonal
        z    = -c[:, 2]
        safe = np.maximum(z, 0.05)
        ok   = ((z > -r) & (z < self.max_depth * 1.1 + r)
                & (np.abs(c[:, 0]) < w / 2 / f * safe + 1.5 * r)
                & (np.abs(c[:, 1]) < h / 2 / f * safe + 1.5 * r))
        # A block wholly behind what the view saw learns nothing from it.
        m    = 16
        far  = cv2.dilate(np.where(depth < self.max_depth, depth, 0),
                          np.ones((2 * m + 1, 2 * m + 1), np.uint8))[::m, ::m]
        pu   = np.rint((c[:, 0] * f / safe + cx) / m).astype(int).clip(0, far.shape[1] - 1)
        pv   = np.rint((cy - c[:, 1] * f / safe) / m).astype(int).clip(0, far.shape[0] - 1)
        d    = far[pv, pu]
        ok  &= (f * r / safe > m) | (z - r < d + self._trunc(d))
        return np.nonzero(ok)[0].astype(np.int32)

    def add(self, depth, rgb, f, cx, cy, T) -> np.ndarray:
        """Average one view in. Returns the blocks it touched, for remove()."""
        R, t   = T[:3, :3].astype(np.float32), T[:3, 3].astype(np.float32)
        blocks = self._blocks_for(depth, f, cx, cy, R, t)
        self._update(depth, rgb, f, cx, cy, R, t, blocks, 1.0)
        return blocks

    def remove(self, depth, rgb, f, cx, cy, T, blocks) -> None:
        """Take a view out again: same arguments as add(), plus what it returned."""
        R, t = T[:3, :3].astype(np.float32), T[:3, 3].astype(np.float32)
        self._update(depth, rgb, f, cx, cy, R, t, blocks, -1.0)

    def _update(self, depth, rgb, f, cx, cy, R, t, blocks, sign) -> None:
        h, w   = depth.shape
        depth  = depth.ravel()
        rgb    = rgb.reshape(-1, 3)
        dist, weight = self.dist.reshape(-1), self.weight.reshape(-1)
        color, seen  = self.color.reshape(-1, 3), self.seen.reshape(-1)
        cells  = (_CELLS * np.float32(self.voxel)) @ R
        edge   = np.float32(self.voxel * BLOCK)
        f, cx, cy = np.float32(f), np.float32(cx + 0.5), np.float32(cy + 0.5)
        for i in range(0, len(blocks), 256):                 # pieces that fit the cache
            part = blocks[i:i + 256]
            o    = (self.coords[part].astype(np.float32) * edge - t) @ R
            z    = np.maximum(-(o[:, 2, None] + cells[:, 2]), 0.05)
            u    = (o[:, 0, None] + cells[:, 0]) * (f / z) + cx
            v    = cy - (o[:, 1, None] + cells[:, 1]) * (f / z)
            k    = np.flatnonzero((u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0.051))
            px   = v.ravel()[k].astype(np.int32) * w + u.ravel()[k].astype(np.int32)
            d    = depth[px]
            gap  = d - z.ravel()[k]                          # > 0: in front of the surface
            tr   = self._trunc(d)
            ok   = np.flatnonzero((d > 0) & (d < self.max_depth) & (gap > -tr))
            k, px, d, gap, tr = k[ok], px[ok], d[ok], gap[ok], tr[ok]
            # Each voxel occurs once per view, so fancy-index += is safe here.
            at   = part[k // _N].astype(np.int64) * _N + k % _N
            wt   = np.float32(sign) / np.maximum(d, 0.5) ** 2
            dist[at]   += wt * np.minimum(1.0, gap / tr)
            weight[at] += wt
            near = np.flatnonzero(gap < tr)
            color[at[near]] += wt[near, None] * rgb[px[near]]
            if sign > 0:
                seen[at] = np.minimum(seen[at], d)

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, rgb 0-1, distance in metres of the closest view of each)."""
        n, pts, at = self.n, [], []
        shape = (n, BLOCK, BLOCK, BLOCK)
        w     = self.weight[:n].reshape(shape)
        known = w > 1e-3
        val   = np.where(known, self.dist[:n].reshape(shape) / np.where(known, w, 1), 9.0)
        val   = val.astype(np.float32)
        grid  = self.coords[:n] + self.HALF
        for axis in range(3):
            # Value of the next voxel along this axis, reaching into the next block.
            c     = grid.copy()
            c[:, axis] += 1
            valid = c[:, axis] < 2 * self.HALF[axis]
            c[~valid] = 0
            slot  = np.where(valid, self.index[c[:, 0], c[:, 1], c[:, 2]], -1)
            first = np.moveaxis(val, axis + 1, 1)[:, 0]
            after = np.empty_like(val)
            a, b  = np.moveaxis(after, axis + 1, 1), np.moveaxis(val, axis + 1, 1)
            a[:, :-1] = b[:, 1:]
            a[:, -1]  = np.where((slot >= 0)[:, None, None], first[slot], 9.0)
            i   = np.flatnonzero((val * after < 0) & (np.abs(val) < 1) & (np.abs(after) < 1))
            v0  = val.ravel()[i]
            p   = self.coords[i // _N] * BLOCK + _CELLS[i % _N]
            p[:, axis] += v0 / (v0 - after.ravel()[i])
            pts.append((p * self.voxel).astype(np.float32))
            at.append(i)
        at  = np.concatenate(at)
        rgb = self.color.reshape(-1, 3)[at] / np.maximum(self.weight.reshape(-1)[at], 1e-6)[:, None]
        return np.concatenate(pts), rgb.clip(0, 1).astype(np.float32), self.seen.reshape(-1)[at]


# ── How wrong is each view? ──────────────────────────────────────────────────

GRID_W, GRID_H = 4, 3                       # depth-correction nodes across the image
N_DEPTH  = GRID_W * GRID_H
N_PARAMS = N_DEPTH + 3                      # ... plus shift in x, shift in z, yaw
X, Z, YAW = N_DEPTH, N_DEPTH + 1, N_DEPTH + 2


class ViewAligner:
    """Least squares over views that overlap.

    A view is a dict; view["x"] holds its correction: log depth scale at the grid
    nodes, then x / z shift (metres) and yaw (radians) of the camera.
    """

    STEP = 4                                # use every 4th pixel each way

    # How far off views are expected to be. Depth: whole-image scale and bending
    # on top of it, from the tape-measure readings in robot_deploy/rb3/config.py.
    SIGMA_SCALE, SIGMA_BEND = 0.12, 0.05
    SIGMA_POS, SIGMA_YAW    = 0.03, np.radians(1.5)

    # Neighbouring pixels share their error, so thousands of matches are worth
    # only a few independent measurements of SIGMA_MATCH each.
    SIGMA_MATCH, N_INDEPENDENT = 0.03, 40

    MIN_MATCHES = 60

    def __init__(self, f, cx, cy, w, h, max_depth_m) -> None:
        self.f, self.cx, self.cy, self.w, self.h = f, cx, cy, w, h
        self.max_depth = max_depth_m
        u, v = np.meshgrid(np.arange(self.STEP // 2, w, self.STEP),
                           np.arange(self.STEP // 2, h, self.STEP))
        self.shape = u.shape
        self.rays  = np.stack([(u - cx) / f, -(v - cy) / f, -np.ones(u.shape)],
                              axis=-1).reshape(-1, 3).astype(np.float32)
        self.basis = self._basis(u.ravel(), v.ravel())
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        self.full_basis = self._basis(u.ravel(), v.ravel())
        self.prior = np.zeros((N_PARAMS, N_PARAMS))
        self.prior[:N_DEPTH, :N_DEPTH] = np.linalg.inv(
            self.SIGMA_SCALE ** 2 * np.ones((N_DEPTH, N_DEPTH))
            + self.SIGMA_BEND ** 2 * np.eye(N_DEPTH))
        self.prior[X, X] = self.prior[Z, Z] = 1 / self.SIGMA_POS ** 2
        self.prior[YAW, YAW] = 1 / self.SIGMA_YAW ** 2

    def _basis(self, u, v) -> np.ndarray:
        """Bilinear weight of each grid node at each pixel."""
        gx = (u / (self.w - 1) * (GRID_W - 1)).clip(0, GRID_W - 1 - 1e-6)
        gy = (v / (self.h - 1) * (GRID_H - 1)).clip(0, GRID_H - 1 - 1e-6)
        i, j = gx.astype(int), gy.astype(int)
        a, b = gx - i, gy - j
        out  = np.zeros((len(u), N_DEPTH), np.float32)
        row  = np.arange(len(u))
        for di, dj, wt in ((0, 0, (1 - a) * (1 - b)), (1, 0, a * (1 - b)),
                           (0, 1, (1 - a) * b), (1, 1, a * b)):
            out[row, (j + dj) * GRID_W + i + di] = wt
        return out

    def view(self, depth: np.ndarray, T: np.ndarray) -> dict:
        """What the solver keeps of one view: sampled depth, normals, pose."""
        h, w = self.shape
        z    = depth[self.STEP // 2::self.STEP, self.STEP // 2::self.STEP][:h, :w]
        ok   = (z > 0) & (z < self.max_depth)
        p    = self.rays.reshape(h, w, 3) * z[..., None]
        n    = np.zeros_like(p)
        n[1:-1, 1:-1] = np.cross(p[2:, 1:-1] - p[:-2, 1:-1], p[1:-1, 2:] - p[1:-1, :-2])
        n   /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        use  = np.zeros_like(ok)
        mid  = z[1:-1, 1:-1]
        use[1:-1, 1:-1] = (
            ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]
            & (np.abs(z[1:-1, 2:] - z[1:-1, :-2]) < 0.25 * mid)     # no normals across
            & (np.abs(z[2:, 1:-1] - z[:-2, 1:-1]) < 0.25 * mid))    # depth jumps
        return dict(z=z.ravel(), use=use.ravel(), normal=n.reshape(-1, 3),
                    T=T.copy(), x=np.zeros(N_PARAMS))

    def pose(self, view: dict) -> np.ndarray:
        """The view's camera pose with its correction applied."""
        x, T = view["x"], view["T"].copy()
        c, s = np.cos(x[YAW]), np.sin(x[YAW])
        T[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ T[:3, :3]
        T[0, 3] += x[X]
        T[2, 3] += x[Z]
        return T

    def correct(self, view: dict, depth: np.ndarray) -> np.ndarray:
        """The view's depth map with its correction applied."""
        field = self.full_basis @ view["x"][:N_DEPTH].astype(np.float32)
        return (depth * np.exp(field).reshape(depth.shape)).astype(np.float32)

    def place(self, view: dict) -> tuple:
        """(pose, points in camera coords, points and normals in world coords)."""
        x, placed = view.get("placed", (None, None))
        if x is not view["x"]:              # the solver replaces x, never edits it
            T      = self.pose(view)
            cam    = self.rays * (view["z"] * np.exp(self.basis @ view["x"][:N_DEPTH]))[:, None]
            placed = T, cam, cam @ T[:3, :3].T + T[:3, 3], view["normal"] @ T[:3, :3].T
            view["placed"] = view["x"], placed
        return placed

    def match(self, a: dict, b: dict, pa: tuple, pb: tuple, gate: float,
              every: int = 1) -> tuple:
        """Pixels (i of a, q of b) showing the same surface, judging by where b's
        points land in a's image. Depths may differ by a factor exp(gate)."""
        T, cam_a, _, normal_a = pa
        q  = np.flatnonzero(b["use"])[::every]
        c  = (pb[2][q] - T[:3, 3]) @ T[:3, :3]
        z  = -c[:, 2]
        ok = z > 0.1
        q, c, z = q[ok], c[ok], z[ok]
        u  = np.rint((c[:, 0] / z * self.f + self.cx) / self.STEP - 0.5).astype(int)
        v  = np.rint((self.cy - c[:, 1] / z * self.f) / self.STEP - 0.5).astype(int)
        ok = (u >= 0) & (u < self.shape[1]) & (v >= 0) & (v < self.shape[0])
        q, z, i = q[ok], z[ok], v[ok] * self.shape[1] + u[ok]
        ok = (a["use"][i]
              & (np.abs(np.log(z / np.maximum(-cam_a[i, 2], 1e-3))) < gate)
              & ((normal_a[i] * pb[3][q]).sum(axis=1) > 0.6))
        return i[ok], q[ok]

    def compare(self, a: dict, b: dict, pa: tuple, pb: tuple, gate: float):
        """One pair's contribution (H, g) to the normal equations H x = -g, or None.

        The mismatch is the gap between the two surfaces along their normal,
        divided by the distance to them. Dividing matters: measured in metres, the
        cheapest way to shrink every gap is to shrink the whole map.
        """
        i, q = self.match(a, b, pa, pb, gate)
        if len(i) < self.MIN_MATCHES:
            return None
        (Ta, cam_a, wa, na), (Tb, cam_b, wb, nb) = pa, pb
        n  = na[i] + nb[q]
        n /= (np.linalg.norm(n, axis=1) * np.sqrt(cam_a[i, 2] * cam_b[q, 2]))[:, None]
        r  = (n * (wb[q] - wa[i])).sum(axis=1)
        J  = np.empty((len(i), 2 * N_PARAMS), np.float32)
        for o, sign, ray, basis in ((0, -1, wa[i] - Ta[:3, 3], self.basis[i]),
                                    (N_PARAMS, 1, wb[q] - Tb[:3, 3], self.basis[q])):
            J[:, o:o + N_DEPTH] = (sign * (n * ray).sum(axis=1) - r / 2)[:, None] * basis
            J[:, o + X]   = sign * n[:, 0]
            J[:, o + Z]   = sign * n[:, 2]
            J[:, o + YAW] = sign * (n[:, 0] * ray[:, 2] - n[:, 2] * ray[:, 0])
        worth  = self.N_INDEPENDENT * min(1.0, len(i) / 600) / len(i) / self.SIGMA_MATCH ** 2
        robust = 1 / (1 + (r / max(gate / 3, 0.04)) ** 2) ** 2      # outliers fade out
        Jw = J * (worth * robust)[:, None].astype(np.float32)
        H  = (Jw.T @ J).astype(np.float64)
        return H, Jw.T @ r - H @ np.concatenate([a["x"], b["x"]])


class MapFusion:
    """The map: hand it each placed frame, read the surface back."""

    PAIRS       = 10       # earlier views each new one is compared with
    JOINT       = 20       # views solved together, the rest held still meanwhile.
                           # 14 is measurably worse, 40 only slower
    MAX_VIEWS   = 300      # older ones stay in the map but are no longer corrected
    REDO        = 2        # views re-added per new frame; settle() does the rest
    MIN_CHANGE  = 0.01     # 1 % depth / 1 cm / 0.6 deg: not worth re-adding below
    ROUGH_GATES = (0.45, 0.30)    # place the new view alone ...
    JOINT_GATES = (0.20, 0.12)    # ... then let all views move

    def __init__(self, voxel_m: float, trunc_m: float, max_depth_m: float) -> None:
        self.voxels = VoxelMap(voxel_m, trunc_m, max_depth_m)
        self.reset()

    def reset(self) -> None:
        self.voxels.reset()
        self._restart(None)

    def _restart(self, camera) -> None:
        self.camera, self.views, self.pairs = camera, {}, {}
        self.aligner = camera and ViewAligner(*camera, self.voxels.max_depth)
        self.count   = 0

    def add(self, img_bgr, depth, focal, cx, cy, T) -> int:
        """Fuse one frame, given its nav camera-to-world pose. Returns the number
        of earlier views it overlapped enough to be compared with."""
        depth  = np.ascontiguousarray(depth[::2, ::2], np.float32)   # plenty for 2-3 cm voxels
        rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)[::2, ::2]
        camera = (focal / 2, cx / 2, cy / 2, depth.shape[1], depth.shape[0])
        if camera != self.camera:          # first frame, or the FOV slider moved
            self._restart(camera)
        view = self.aligner.view(depth, T)
        view.update(depth=depth.astype(np.float16), rgb=rgb.copy(), in_map=None)
        new, self.count  = self.count, self.count + 1
        self.views[new]  = view
        compared = self._align(new)
        if len(self.views) > self.MAX_VIEWS:
            old = min(self.views)
            self._refresh(self.views.pop(old))
            self.pairs = {k: t for k, t in self.pairs.items() if old not in k}
        self._refresh(view)
        self.settle(self.REDO)
        return compared

    def _align(self, new: int) -> int:
        al, view = self.aligner, self.views[new]
        place_new, placed, overlap = al.place(view), {}, []
        for k, other in self.views.items():
            if (k == new or np.linalg.norm(other["T"][:3, 3] - view["T"][:3, 3]) > 3.0
                    or other["T"][:3, 2] @ view["T"][:3, 2] < -0.2):
                continue
            placed[k] = al.place(other)
            overlap.append((4 * len(al.match(other, view, placed[k], place_new,
                                             0.5, every=4)[0]), k))
        best = [k for n, k in sorted(overlap, reverse=True)[:self.PAIRS]
                if n >= 1.5 * al.MIN_MATCHES]
        if not best:
            return 0                        # nothing to compare with: take it as it is
        before = {k: v["x"] for k, v in self.views.items()}
        for gate in self.ROUGH_GATES + self.JOINT_GATES:
            terms = {(k, new): al.compare(self.views[k], view, placed[k], place_new, gate)
                     for k in best}
            terms = {k: t for k, t in terms.items() if t}
            if gate in self.ROUGH_GATES:
                self._solve([new], terms)
            else:
                self.pairs = {k: t for k, t in self.pairs.items() if k[1] != new} | terms
                nearest = sorted(self.views, key=lambda k: np.linalg.norm(
                    self.views[k]["T"][:3, 3] - view["T"][:3, 3]) if k != new else -1)
                self._solve(nearest[:self.JOINT], self.pairs)
                placed = {k: al.place(self.views[k]) for k in best}
            place_new = al.place(view)
        x = view["x"]
        if np.abs(x[:N_DEPTH]).max() > 0.6 or np.hypot(x[X], x[Z]) > 0.2 or abs(x[YAW]) > 0.2:
            # Not a correction any more: the views were matched up wrongly.
            for k, v in self.views.items():
                v["x"] = before[k]
            self.pairs = {k: t for k, t in self.pairs.items() if k[1] != new}
            return 0
        return len(best)

    def _solve(self, free: list, pairs: dict) -> None:
        """Best corrections for the `free` views, every other view held still."""
        slot = {k: i * N_PARAMS for i, k in enumerate(free)}
        H    = np.kron(np.eye(len(free)), self.aligner.prior)
        g    = np.zeros(len(H))
        for pair, (h, e) in pairs.items():
            for p, k in enumerate(pair):
                if k not in slot:
                    continue
                i, hi = slot[k], h[p * N_PARAMS:(p + 1) * N_PARAMS]
                g[i:i + N_PARAMS] += e[p * N_PARAMS:(p + 1) * N_PARAMS]
                for q, other in enumerate(pair):
                    hij = hi[:, q * N_PARAMS:(q + 1) * N_PARAMS]
                    if other in slot:
                        j = slot[other]
                        H[i:i + N_PARAMS, j:j + N_PARAMS] += hij
                    else:
                        g[i:i + N_PARAMS] += hij @ self.views[other]["x"]
        x = -np.linalg.solve(H, g)
        for k, i in slot.items():
            self.views[k]["x"] = x[i:i + N_PARAMS]

    @staticmethod
    def _change(view: dict) -> float:
        """How much the view's correction moved since it was put in the map."""
        d = np.abs(view["x"] - view["in_map"]["x"])
        return float(d.max())

    def _refresh(self, view: dict) -> None:
        """Put the view in the map as currently corrected, replacing its old self."""
        f, cx, cy = self.camera[:3]
        rgb, old  = view["rgb"].astype(np.float32) / 255, view["in_map"]
        raw       = view["depth"].astype(np.float32)
        if old is not None:
            self.voxels.remove(self.aligner.correct(old, raw), rgb, f, cx, cy,
                               self.aligner.pose(old), old["blocks"])
        now = dict(x=view["x"].copy(), T=view["T"])
        now["blocks"] = self.voxels.add(self.aligner.correct(now, raw), rgb, f, cx, cy,
                                        self.aligner.pose(now))
        view["in_map"] = now

    def settle(self, n: int = 1) -> bool:
        """Bring up to n outdated views up to date. True if the map changed."""
        stale = sorted(self.views.values(), key=self._change, reverse=True)[:n]
        stale = [v for v in stale if self._change(v) > self.MIN_CHANGE]
        for v in stale:
            self._refresh(v)
        return bool(stale)

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, rgb 0-1, distance in metres of the closest view of each)."""
        return self.voxels.surface()
