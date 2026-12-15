"""The worker threads and their shared communication queues.

  CaptureThread   — reads frames from webcam or video file.
  InferenceThread — runs depth inference + back-projection per frame.
  NavmeshThread   — accumulates the world map and recomputes the navmesh.
  VOThread        — optional: tracks the live camera against the last depth
                    frame and corrects the EKF between inferences.

All queues have maxsize=1, so each consumer always sees the latest data and
stale items are dropped automatically when a newer one arrives:
  frame_queue   — CaptureThread   -> InferenceThread  (raw BGR frames)
  vo_queue      — CaptureThread   -> VOThread         (raw BGR frames, no pose)
  pts_queue     — InferenceThread -> NavmeshThread    (per-frame depth data)
  navmesh_queue — NavmeshThread   -> Viewer           (navmesh overlay dict)
  map_queue     — NavmeshThread   -> Viewer           (accumulated coloured cloud)
  stop_event    — set by main to request a clean shutdown of all threads
  motion_gate   — stop-and-go interlock: held by CaptureThread from just
                  before a frame is grabbed until NavmeshThread has finished
                  with it, so the robot stays still while a frame is in flight
"""

import queue
import signal
import threading
import time

import cv2
import numpy as np

import tequila.config as cfg
import tequila.tsdf as tsdf_mod
from tequila.depth    import frame_to_result, prepare_frame
from tequila.navmesh  import compute_navmesh, recompute_path
from tequila.odometry import icp_align, make_anchor, track_align, vo_align
from tequila.pointcloud import voxel_downsample_colored, voxel_downsample_pts, sor_pts

frame_queue   = queue.Queue(maxsize=1)   # raw BGR frames
vo_queue      = queue.Queue(maxsize=1)   # raw BGR frames for the tracker
pts_queue     = queue.Queue(maxsize=1)   # per-frame depth data (tuple)
navmesh_queue = queue.Queue(maxsize=1)   # navmesh overlay dict
map_queue     = queue.Queue(maxsize=1)   # accumulated coloured point cloud
stop_event    = threading.Event()        # set this to shut down all threads
reset_map_event = threading.Event()      # set to clear the accumulated map
                                         # (e.g. after changing camera FOV)


class MotionGate:
    """Stop-and-go interlock: keeps the robot still while a frame is in flight.

    CaptureThread holds the gate just before grabbing a frame; NavmeshThread
    releases it once that frame has been dealt with (integrated into the map,
    or rejected by the alignment checks).  With cfg.STOP_AND_GO_WAIT_NAVMESH
    the release moves one stage further down, to the navmesh worker publishing
    a path planned on the cloud that frame went into — so the robot never
    drives on a plan that predates what it just stopped to look at.  The motor
    controller polls `blocked` and commands zero velocity while it is set, so
    the robot only ever drives in the gap between frames.

    Why: depth inference takes ~0.2-2 s.  A frame captured while moving is
    motion-blurred, and the pose stamped on it at capture time describes a
    position the robot has already left by the time the frame is placed — both
    of which smear the fused map.  Holding still removes both at the cost of
    a stop-start drive pattern.

    Holds collapse rather than nest: the queues are maxsize=1 and drop stale
    items, so a captured frame may never reach the map.  A counting gate would
    leak a hold every time that happened and freeze the robot for good; an
    Event cannot.  `wait_clear()` carries a timeout for the same reason.
    """

    def __init__(self) -> None:
        self._held = threading.Event()

    @property
    def blocked(self) -> bool:
        """True while the robot must stay still."""
        return self._held.is_set()

    def hold(self) -> None:
        self._held.set()

    def release(self) -> None:
        self._held.clear()

    def wait_clear(self, timeout: float) -> bool:
        """Block until the gate is released.  Returns False on timeout, having
        force-released it — a stalled pipeline must not strand the robot."""
        deadline = time.time() + timeout
        while self._held.is_set() and not stop_event.is_set():
            if time.time() >= deadline:
                self.release()
                print(f"[MotionGate] Frame not processed within {timeout:.1f}s "
                      "— releasing hold")
                return False
            time.sleep(0.01)
        return True


motion_gate = MotionGate()               # shared stop-and-go interlock


def _push(q: queue.Queue, item) -> None:
    """Drop the oldest item (if any) and put a new one — non-blocking update."""
    if q.full():
        try:
            q.get_nowait()
        except queue.Empty:
            pass
    q.put(item)


_PIPELINE_THREADS = ("CaptureThread", "VOThread", "InferenceThread",
                     "NavmeshThread", "NavmeshWorker", "Controller")


def stop_pipeline(timeout: float = 10.0) -> None:
    """Stop the worker threads and wait until the camera has been released.

    Every entry point must call this before it exits, on every path out. The
    threads are daemons: if the interpreter exits while one is inside an OpenCV
    or torch call, the process aborts ("terminate called without an active
    exception"), cap.release() never runs, and the RB3's cam-server goes on
    treating the camera as owned, so the next start cannot open it.

    Ctrl-C is ignored meanwhile: a second, impatient one would cause just that.
    """
    stop_event.set()
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        print("[Main] Stopping, waiting for the camera to be released...")
        deadline = time.time() + timeout
        running  = [t for t in threading.enumerate() if t.name in _PIPELINE_THREADS]
        for t in running:
            t.join(max(0.0, deadline - time.time()))
        stuck = [t.name for t in running if t.is_alive()]
        if stuck:
            print(f"[Main] Still running after {timeout:.0f}s: {', '.join(stuck)}")
        if "CaptureThread" in stuck:
            print("[Main] The camera was NOT released. If the next start cannot "
                  "open it: sudo systemctl restart cam-server")
    finally:
        signal.signal(signal.SIGINT, previous)


def planar_lock(T: np.ndarray) -> np.ndarray:
    """Project a 4x4 camera pose onto the ground-plane motion manifold.

    The robot drives on a flat floor with a level, forward-facing camera, so
    the only real DOF are X-Z translation and yaw about the world up-axis
    (nav-Y): rotation collapses to pure yaw (pitch/roll discarded), Y is
    pinned to 0. Applying this every frame stops small per-frame VO errors in
    pitch/roll/vertical-translation from accumulating into a tilting world
    where the floor ends up at different heights across the map.
    """
    R = T[:3, :3]
    # Camera forward (−Z in camera frame) expressed in world coords.
    f = R @ np.array([0.0, 0.0, -1.0])
    f[1] = 0.0                       # drop the vertical component → planar heading
    n = float(np.linalg.norm(f))
    if n < 1e-6:
        theta = 0.0                  # forward points straight up/down: keep yaw=0
    else:
        f /= n
        # R_y(θ) @ [0,0,-1] = [-sinθ, 0, -cosθ]  ⇒  θ = atan2(-fx, -fz)
        theta = float(np.arctan2(-f[0], -f[2]))

    c, s = np.cos(theta), np.sin(theta)
    R_yaw = np.array([[ c, 0.0, s],
                      [0.0, 1.0, 0.0],
                      [-s, 0.0, c]], dtype=T.dtype)

    T_out = np.eye(4, dtype=T.dtype)
    T_out[:3, :3] = R_yaw
    T_out[:3,  3] = T[:3, 3]
    T_out[1,   3] = 0.0              # pin camera height to the floor-0 level
    return T_out


class CaptureThread(threading.Thread):
    """Read frames from a webcam or video file and push them to frame_queue.

    Webcam mode captures one frame every `interval` seconds, dropping stale
    queued frames. Video-file mode sends every `frame_skip`-th frame and
    blocks until InferenceThread consumes it, so capture can't race ahead
    of inference through the whole file.
    """

    def __init__(self, source: str, interval: float, frame_skip: int,
                 odom_source=None) -> None:
        super().__init__(daemon=True, name="CaptureThread")
        self.interval    = interval
        self.frame_skip  = frame_skip
        # Optional callable () -> (4×4 nav camera-world pose | None).  When set,
        # the robot's measured pose is sampled at capture time and travels with
        # the frame so NavmeshThread can place it without visual odometry.
        self.odom_source = odom_source

        try:
            cam_idx      = int(source)
            self.is_file = False
            # self.cap     = cv2.VideoCapture(cam_idx)

            # During CAPTURE_INTERVAL_S seconds of sleep the camera produces
            # many frames (90 at 30 fps for a 3 s interval).  Without
            # max-buffers=1 the appsink queues ALL of them.  cap.read() then
            # returns the OLDEST buffered frame — from when the sleep started —
            # while odom_source() is sampled right NOW, causing an image/pose
            # mismatch (stale image, current pose).
            #
            # appsink max-buffers=1 drop=true:
            #   GStreamer "drop=true" drops OLD buffers when the 1-slot queue
            #   is full, so only the latest camera frame is ever buffered.
            #   cap.read() will block ≤ one camera frame period (~33 ms) until
            #   the next frame arrives, then return immediately — perfectly
            #   synchronised with the odom_source() call that follows.
            # sync=false: don't stall on the presentation clock.
            gst_pipeline = (
                "qtiqmmfsrc name=camsrc camera=0 ! "
                "video/x-raw,format=NV12,width=1280,height=720,framerate=30/1 ! "
                "videoconvert ! "
                "appsink max-buffers=1 drop=true sync=false"
            )

            # Open the video stream using OpenCV and GStreamer
            self.cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera {cam_idx}")
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"[Capture] Webcam {cam_idx} opened")
        except ValueError:
            self.is_file = True
            self.cap     = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open video: {source}")
            total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps   = self.cap.get(cv2.CAP_PROP_FPS) or 30
            print(f"[Capture] {source}  ({total} frames @ {fps:.1f} fps, "
                  f"every {frame_skip}th frame)")

    def _vo_idle(self, until: float) -> None:
        """Feed vo_queue from the camera until `until`, then return.

        This replaces the plain sleep that used to sit between depth captures.
        The camera is producing frames the whole time either way — the appsink
        just drops them — so tracking them costs a grab and a queue push, and
        the frames are the ones taken while the robot is actually moving, which
        is exactly what the EKF needs corrected.

        Deliberately does not touch motion_gate or odom_source: this path must
        not brake the robot or claim to know the pose of anything, so the
        stop-and-go contract is entirely unchanged.
        """
        period = 1.0 / max(cfg.VO_TRACK_HZ, 0.1)
        while not stop_event.is_set():
            now = time.time()
            if now >= until:
                return
            ret, frame = self.cap.read()
            if ret and frame is not None:
                _push(vo_queue, frame)
            # Sleep the remainder of the tracking period, never past `until`.
            time.sleep(max(0.0, min(period - (time.time() - now), until - time.time())))

    def run(self) -> None:
        try:
            self._capture_loop()
        finally:
            self.cap.release()      # on every path out, see stop_pipeline()
            print("[Capture] Stopped")

    def _capture_loop(self) -> None:
        frame_idx = 0
        gated     = bool(getattr(cfg, "STOP_AND_GO", False)) and not self.is_file
        track     = bool(getattr(cfg, "VO_TRACK_ENABLED", False)) and not self.is_file
        if gated:
            print(f"[Capture] Stop-and-go enabled "
                  f"(settle {cfg.STOP_AND_GO_SETTLE_S:.2f}s)")
        if track:
            print(f"[Capture] Anchor tracking enabled "
                  f"({cfg.VO_TRACK_HZ:.1f} Hz between depth frames)")

        while not stop_event.is_set():
            # Stop-and-go: brake first, let the chassis settle, and only then
            # grab the frame — so the image is sharp and the pose sampled below
            # is the pose the robot is actually standing at.
            if gated:
                motion_gate.hold()
                time.sleep(cfg.STOP_AND_GO_SETTLE_S)

            ret, frame = self.cap.read()
            if not ret:
                if self.is_file:
                    print("[Capture] Video ended — viewer open, Ctrl-C to quit.")
                    break
                time.sleep(0.1)
                continue

            if self.is_file and frame_idx % self.frame_skip != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            # Skip near-black frames (camera warm-up / dropouts).  On boot the
            # sensor streams a few dark/garbage frames before exposure settles;
            # fusing those drops a black blob at the world origin.
            if (not self.is_file and cfg.MIN_FRAME_BRIGHTNESS > 0
                    and float(frame.mean()) < cfg.MIN_FRAME_BRIGHTNESS):
                time.sleep(0.05)
                continue

            # Sample the robot pose at the instant the frame was captured so it
            # is not stale by the time depth inference finishes downstream.
            # Guard against a faulty source: degrade to visual odometry (pose=None)
            # rather than killing the capture thread (which would stop all frames).
            pose = None
            if self.odom_source is not None:
                try:
                    pose = self.odom_source()
                except Exception as e:   # noqa: BLE001 — never let capture die
                    print(f"[Capture] odom_source error: {e} — using VO this frame")

            if self.is_file:
                # Block until InferenceThread consumes the frame so we don't
                # race past the whole video before inference can run.
                while not stop_event.is_set():
                    try:
                        frame_queue.put((frame, pose), timeout=0.2)
                        break
                    except queue.Full:
                        pass
            else:
                # Webcam: always keep the freshest frame.
                _push(frame_queue, (frame, pose))
                if gated:
                    # Stay still until the map has this frame, then give the
                    # controller `interval` seconds of clear road before the
                    # next capture brakes it again.
                    motion_gate.wait_clear(cfg.STOP_AND_GO_TIMEOUT_S)
                # The clear-road window: same duration as before, but spent
                # feeding the tracker instead of sleeping through it.
                if track:
                    self._vo_idle(time.time() + self.interval)
                else:
                    stop_event.wait(self.interval)


class VOThread(threading.Thread):
    """Track the live camera against the last depth frame to correct the EKF.

    The frame-to-frame VO inside NavmeshThread can only compare two frames that
    both went through depth inference, and at ~2 s per inference the robot has
    often turned further than the camera's field of view in between — leaving
    no shared scene to match, so the correction almost never fires while the
    robot is actually moving.

    This runs the other way round: NavmeshThread hands over each placed frame
    as an *anchor* (image + depth + world pose), and every camera frame after
    it is tracked against that anchor with optical flow. The pairs compared are
    a fraction of a second apart, so they overlap almost completely. Successes
    arrive in a burst after each anchor and tail off as the robot turns away
    from it, which is the intended shape: corrections land while moving.

    The measurement handed to vo_update_cb is the same kind NavmeshThread's
    side-run produces — a camera world pose in nav coords — so it goes through
    the same EKF gate and needs no special handling downstream.
    """

    def __init__(self, vo_update_cb) -> None:
        super().__init__(daemon=True, name="VOThread")
        self.vo_update_cb = vo_update_cb
        self._anchor   = None
        self._anchor_T = None
        self._lock     = threading.Lock()
        self._attempts = 0
        self._hits     = 0

    def set_anchor(self, img, depth_m, focal, cx, cy, T_world) -> None:
        """Adopt a placed frame as the new tracking anchor (called by NavmeshThread)."""
        anchor = make_anchor(img, depth_m, focal, cx, cy)
        if anchor is None:
            return        # too few corners with depth — keep tracking the old one
        with self._lock:
            self._anchor   = anchor
            self._anchor_T = T_world.copy()

    def reset(self) -> None:
        with self._lock:
            self._anchor = self._anchor_T = None

    def run(self) -> None:
        print("[VO] Anchor tracker started")
        while not stop_event.is_set():
            try:
                frame = vo_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            cb = self.vo_update_cb      # may be cleared live by the GUI toggle
            if cb is None:
                continue

            with self._lock:
                anchor, T0 = self._anchor, self._anchor_T
            if anchor is None or T0 is None:
                continue   # nothing placed yet

            # Camera frames arrive raw; the anchor is the rectified image depth
            # inference ran on. Put both through the same geometry first, or the
            # fisheye distortion itself is measured as camera motion.
            img, focal, _, _ = prepare_frame(frame)
            if (img.shape[:2] != anchor["gray"].shape
                    or abs(focal - anchor["focal"]) > 1e-6):
                # Undistort FOV was changed live: this anchor can no longer be
                # compared with anything. Wait for one built with the new FOV.
                with self._lock:
                    if self._anchor is anchor:
                        self._anchor = self._anchor_T = None
                continue

            R_rel, t_rel, n = track_align(anchor, img)
            self._attempts += 1

            if R_rel is None:
                if (cfg.VO_TRACK_LOG_EVERY
                        and self._attempts % cfg.VO_TRACK_LOG_EVERY == 0):
                    print(f"[VO/track] no fix — {n} usable tracks "
                          f"(need {cfg.VO_MIN_INLIERS})  "
                          f"hit rate {self._hits}/{self._attempts}")
                continue

            # Compose against the anchor's world pose exactly as NavmeshThread
            # composes its side-run against prev_odom_T.
            p_cam = T0[:3, :3] @ t_rel + T0[:3, 3]
            R_cam = T0[:3, :3] @ R_rel
            self._hits += 1
            if (cfg.VO_TRACK_LOG_EVERY
                    and self._hits % cfg.VO_TRACK_LOG_EVERY == 0):
                print(f"[VO/track] fix: inliers={n}  "
                      f"hit rate {self._hits}/{self._attempts}")
            cb(p_cam, R_cam, n)

        print("[VO] Anchor tracker stopped")


class InferenceThread(threading.Thread):
    """Run frame_to_result() on every incoming frame and push a tuple to
    pts_queue: (nav_pts, map_pts, map_colors, img, depth_m, focal, cx, cy,
    odom_T), where odom_T is the capture-time robot pose (4x4) or None."""

    def __init__(self, model, device: str) -> None:
        super().__init__(daemon=True, name="InferenceThread")
        self.model  = model
        self.device = device

    def run(self) -> None:
        count = 0
        while not stop_event.is_set():
            try:
                frame, pose = frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            t0     = time.time()
            result = frame_to_result(frame, self.model)
            dt     = time.time() - t0
            count += 1

            if result is not None:
                nav = len(result["nav_pts"])
                print(f"[Inference] Frame {count:3d} | {nav:>7,} nav pts | {dt:.2f}s")
                _push(pts_queue, (
                    result["nav_pts"],
                    result["map_pts"],
                    result["map_colors"],
                    result["img"],
                    result["depth_m"],
                    result["focal"],
                    result["cx"],
                    result["cy"],
                    pose,
                ))
            else:
                print(f"[Inference] Frame {count:3d} | zero pts  | {dt:.2f}s")

        print("[Inference] Stopped")


class NavmeshThread(threading.Thread):
    """Accumulate a world-space point cloud and periodically recompute the navmesh.

    Frame alignment
    ~~~~~~~~~~~~~~~
    If a frame arrives stamped with a robot odometry pose (level-1 fusion), that
    pose is used directly to place the frame, anchored so the first frame is the
    world origin. Otherwise each frame is aligned to the previous one using
    SIFT+PnP visual odometry, with ICP as a fallback (too few texture features).
    The result is a cumulative world transform T_cum.

    Map accumulation
    ~~~~~~~~~~~~~~~~
    Two clouds are maintained: accum_pts (coarse, position-only, for navmesh
    RANSAC) and accum_pts_fine (fine, coloured, for the display map). Both are
    periodically voxel-downsampled and capped at NAV_ACCUM_MAX_PTS.

    Navmesh recompute
    ~~~~~~~~~~~~~~~~~
    Runs in a separate worker thread so the (1-2 s) compute_navmesh pass never
    stalls frame accumulation or the map display.  The main loop publishes the
    latest cloud + camera pose under a lock; the worker picks it up every
    NAV_INTERVAL_S, recomputes, and pushes the result to navmesh_queue.
    """

    def __init__(self, up_idx: int, vo_update_cb=None, pose_source=None,
                 anchor_sink=None) -> None:
        super().__init__(daemon=True, name="NavmeshThread")
        self.up_idx = up_idx
        # Optional callback(p_cam, R_cam, n_inliers) — called whenever VO
        # produces a reliable camera world pose so the EKF can be corrected.
        self.vo_update_cb = vo_update_cb
        # Optional callback(img, depth, focal, cx, cy, T_world) — hands each
        # placed frame to VOThread as its new tracking anchor.  When this is
        # set the frame-to-frame side-run below stands down: both measure the
        # same motion, and feeding two correlated observations into the EKF
        # would shrink P faster than the evidence warrants.
        self.anchor_sink = anchor_sink
        # Optional callable () -> 4×4 camera world pose (nav coords).  When set,
        # the navmesh worker queries this AFTER the slow compute pass to re-run
        # just the A* path from the robot's current position, correcting for
        # movement that occurred during the ~0.5–3 s navmesh computation.
        # It also fixes where a visually-placed map starts, so that vision, the
        # EKF and the controller share one world frame (see run()).
        self.pose_source = pose_source
        # Shared hand-off to the navmesh worker thread.
        self._nav_lock  = threading.Lock()
        self._nav_input = None      # (accum_pts, cam_pos, cam_fwd, trajectory)
        self._nav_reset = False     # signal the worker to drop its committed goal
        self._plan_hold = False     # stop-and-go: a frame is standing still
                                    # waiting for the worker to plan on it.  Set
                                    # under _nav_lock together with _nav_input so
                                    # the worker takes the hold and the cloud it
                                    # belongs to in one atomic read.

    def run(self) -> None:
        last_map_run: float = 0.0  # last TSDF map extract+push (display cadence)
        placed_count      = 0      # accepted (placed) frames — for viewer display
        accum_pts         = None   # coarse world-space positions (navmesh RANSAC)
        accum_pts_fine    = None   # fine world-space positions   (display)
        accum_colors      = None   # colours matching accum_pts_fine
        T_cum             = np.eye(4)
        trajectory        = []     # list of (3,) camera positions, one per accepted frame
        prev_cam          = None   # coarse nav pts from previous frame (ICP)
        prev_img          = None   # BGR image from previous frame      (VO)
        prev_depth        = None   # depth map from previous frame      (VO)
        prev_focal        = None
        prev_cx           = None
        prev_cy           = None
        last_pose_T       = None   # last accumulated pose (odom duplicate skip)
        prev_odom_T       = None   # odom T_cum matching the frame in prev_img (VO)

        # Navmesh runs in its own thread so its slow recompute never blocks this
        # accumulation / map-display loop.  The committed exploration goal lives
        # in the worker.
        threading.Thread(target=self._navmesh_worker, daemon=True,
                         name="NavmeshWorker").start()

        # Optional TSDF volumetric fusion (averages overlapping views instead of
        # piling up raw points).  Falls back to point accumulation if Open3D is
        # missing.
        tsdf              = None
        frames_integrated = 0
        use_tsdf          = bool(getattr(cfg, "USE_TSDF", False))
        if use_tsdf and not tsdf_mod.available():
            print("[Navmesh] USE_TSDF set but Open3D is not installed — "
                  "using point accumulation")
            use_tsdf = False
        if use_tsdf:
            tsdf = tsdf_mod.TSDFFusion(cfg.TSDF_VOXEL_M, cfg.TSDF_TRUNC_M,
                                       cfg.MAP_MAX_DEPTH_M)
            print("[Navmesh] Map fusion: TSDF volumetric")

        while not stop_event.is_set():
            # Map reset (e.g. after changing camera FOV) — drop all accumulated
            # geometry and start fresh so old, wrongly-projected points don't
            # linger alongside newly-projected ones.
            if reset_map_event.is_set():
                reset_map_event.clear()
                accum_pts = accum_pts_fine = accum_colors = None
                T_cum       = np.eye(4)
                trajectory  = []
                prev_cam = prev_img = prev_depth = None
                prev_focal = prev_cx = prev_cy = None
                last_pose_T = prev_odom_T = None
                if tsdf is not None:
                    tsdf.reset()
                    frames_integrated = 0
                with self._nav_lock:
                    self._nav_input = None
                    self._nav_reset = True
                print("[Navmesh] Map reset — accumulation cleared")

            got_new     = False
            drained_any = False   # consumed a frame this pass, placed or not

            # Drain pts_queue — process all pending frames before sleeping.
            while True:
                try:
                    (new_cam, new_map_pts, new_map_colors,
                     new_img, new_depth, focal, cx, cy, odom_T) = pts_queue.get_nowait()
                except queue.Empty:
                    break

                # Set before any of the skip paths below: a rejected frame is
                # still a finished frame as far as the stop-and-go hold goes.
                drained_any  = True
                n_inliers    = 0
                vo_succeeded = False

                if odom_T is not None:
                    # Level-1 odometry fusion: place the frame using the robot's
                    # measured wheel-odometry pose instead of visual odometry.
                    #
                    # No re-anchoring here. odom_T is already a world pose in
                    # nav coords, the frame the EKF, the robot marker and the
                    # controller all speak. Anchoring to the first pose —
                    # inv(odom_T0) @ odom_T — moved the map into camera frame 0
                    # instead, which differs from nav by R_y(pi/2 - eyaw0): from
                    # the usual yaw-0 start that rendered the whole cloud 90° to
                    # the robot's left. It also fed the VO correction below
                    # anchored coordinates that make_vo_update_cb then read as
                    # nav, pushing the EKF sideways on every VO hit.
                    #
                    # The origin is the robot's starting position either way
                    # (the EKF starts at zero), just without the 90° twist.
                    T_cum = odom_T.copy()

                    # Duplicate-view skip: if the robot barely moved since the
                    # last accumulated frame, drop this one to avoid piling up
                    # redundant points at a standstill.
                    if last_pose_T is not None:
                        d_shift = float(np.linalg.norm(
                            T_cum[:3, 3] - last_pose_T[:3, 3]))
                        dR    = T_cum[:3, :3] @ last_pose_T[:3, :3].T
                        d_ang = float(np.degrees(np.arccos(
                            np.clip((np.trace(dR) - 1) / 2, -1, 1))))
                        if d_shift < cfg.VO_MIN_SHIFT_M and d_ang < 1.0:
                            prev_cam   = new_cam
                            prev_img   = new_img
                            prev_depth = new_depth
                            prev_focal = focal
                            prev_cx    = cx
                            prev_cy    = cy
                            prev_odom_T = T_cum.copy()
                            continue

                    # VO side-run for EKF correction — odom places the frame,
                    # VO measures the actual camera motion to correct EKF drift.
                    # Stands down when VOThread is tracking: it corrects the
                    # same motion from the same anchor, far more often.
                    if (self.vo_update_cb is not None
                            and self.anchor_sink is None
                            and prev_img is not None
                            and prev_odom_T is not None):
                        R_vo, t_vo, n_vo = vo_align(
                            prev_img, prev_depth, new_img,
                            prev_focal, prev_cx, prev_cy)
                        if R_vo is not None and n_vo >= cfg.VO_MIN_INLIERS:
                            # Anchor VO delta to the odom pose of the previous
                            # accepted frame so each update is independent.
                            p_cam_vo = prev_odom_T[:3, :3] @ t_vo + prev_odom_T[:3, 3]
                            R_cam_vo = prev_odom_T[:3, :3] @ R_vo
                            self.vo_update_cb(p_cam_vo, R_cam_vo, n_vo)
                        else:
                            # Silent failures here are why the low hit rate was
                            # invisible: say which half gave up, and on what.
                            print(f"[VO] no fix — {n_vo} "
                                  f"{'inliers' if R_vo is None and n_vo else 'matches'} "
                                  f"(need {cfg.VO_MIN_INLIERS})")

                elif prev_cam is None:
                    # First frame.  On the robot, start from where the EKF says the
                    # camera is: camera frame 0 sits 90° from the EKF's axes, so
                    # an identity start made every visual fix look like a 90°
                    # yaw error, which the EKF gate then rejected.  Without a
                    # robot the world is simply camera frame 0.
                    T_start = self.pose_source() if self.pose_source else None
                    T_cum   = np.eye(4) if T_start is None else T_start.copy()
                else:
                    # prev_* is the last frame whose pose is known, and only
                    # advances when a new pose is accepted.  Moving it on past a
                    # frame that was skipped would lose the motion in between.
                    aligned = False

                    # Primary: SIFT + PnP ──────────────────────────────────────
                    R_rel, t_rel, n_inliers = vo_align(
                        prev_img, prev_depth, new_img,
                        prev_focal, prev_cx, prev_cy)

                    if R_rel is not None and n_inliers >= cfg.VO_MIN_INLIERS:
                        shift = float(np.linalg.norm(t_rel))
                        angle = float(np.degrees(np.arccos(
                            np.clip((np.trace(R_rel) - 1) / 2, -1, 1))))

                        if (shift < cfg.VO_MIN_SHIFT_M
                                and angle < cfg.VO_MIN_ROT_DEG):
                            # Duplicate view: nothing new for the map.  Keep the
                            # reference, so slow motion adds up until it counts.
                            print(f"[VO]  inliers={n_inliers:3d}  "
                                  f"shift={shift:.3f}m  rot={angle:.1f}°  "
                                  "— duplicate view, skip")
                            continue

                        elif shift < cfg.VO_MAX_SHIFT_M and angle < cfg.VO_MAX_ROT_DEG:
                            T_rel         = np.eye(4)
                            T_rel[:3, :3] = R_rel
                            T_rel[:3,  3] = t_rel
                            T_cum         = T_cum @ T_rel
                            print(f"[VO]  inliers={n_inliers:3d}  "
                                  f"shift={shift:.3f}m  rot={angle:.1f}°")
                            aligned      = True
                            vo_succeeded = True
                        else:
                            print(f"[VO]  inliers={n_inliers} but "
                                  f"shift={shift:.3f}m rot={angle:.1f}° "
                                  "— sanity check failed")

                    # Fallback: ICP ──────────────────────────────────────────
                    if not aligned:
                        n_s = min(cfg.ICP_SUBSAMPLE, len(new_cam))
                        n_t = min(cfg.ICP_SUBSAMPLE, len(prev_cam))
                        si  = np.random.choice(len(new_cam),  n_s, replace=False)
                        ti  = np.random.choice(len(prev_cam), n_t, replace=False)
                        R_icp, t_icp, fitness = icp_align(
                            new_cam[si], prev_cam[ti])
                        shift = float(np.linalg.norm(t_icp))
                        angle = float(np.degrees(np.arccos(
                            np.clip((np.trace(R_icp) - 1) / 2, -1, 1))))

                        if (fitness >= cfg.ICP_FITNESS_MIN
                                and shift < cfg.ICP_MAX_SHIFT_M
                                and angle < cfg.ICP_MAX_ROT_DEG):
                            T_rel         = np.eye(4)
                            T_rel[:3, :3] = R_icp
                            T_rel[:3,  3] = t_icp
                            T_cum         = T_cum @ T_rel
                            print(f"[ICP fallback]  fitness={fitness:.2f}  "
                                  f"shift={shift:.3f}m  rot={angle:.1f}°")
                            aligned = True
                        else:
                            # Motion unknown is not motion zero: keep matching
                            # against the last placed frame until one lines up.
                            print(f"[Align] Both VO+ICP failed — frame not placed "
                                  f"(VO inliers={n_inliers}, "
                                  f"ICP fitness={fitness:.2f}). Waiting for a view "
                                  "that overlaps the last placed frame")
                            continue

                # Ground-robot planar-motion lock: re-project the cumulative
                # pose onto the floor plane each frame so pitch/roll/vertical
                # drift cannot accumulate (keeps every floor at one level).
                if cfg.PLANAR_LOCK:
                    T_cum = planar_lock(T_cum)

                last_pose_T = T_cum.copy()   # for odom duplicate-view skip

                # Hand this frame to the tracker as its new anchor.  After the
                # planar lock, so the pose the tracker composes against is the
                # same one the frame's points were placed with.
                if self.anchor_sink is not None:
                    self.anchor_sink(new_img, new_depth, focal, cx, cy, T_cum)

                # Diagnostic: the camera heading this frame is placed at, relative
                # to frame 0.  Rotate the robot in place and watch this: if it
                # tracks the turn the pose is fine; if it stays ~0 while the robot
                # turns, the pose feeding the map is stale (sensor/EKF lag), which
                # duplicates walls at the turn angle.
                _fwd = T_cum[:3, :3] @ np.array([0.0, 0.0, -1.0])
                _cam_yaw_deg = float(np.degrees(np.arctan2(-_fwd[0], -_fwd[2])))
                _frame_src   = "odom" if odom_T is not None else "VO"
                placed_count += 1
                print(f"[Map] placed frame #{placed_count}  cam_yaw={_cam_yaw_deg:+6.1f}°  "
                      f"pos=({T_cum[0, 3]:+.2f}, {T_cum[2, 3]:+.2f})  "
                      f"src={_frame_src}")

                # In pure-VO mode: feed the locked camera world pose into the
                # EKF so vision corrects wheel-odometry drift each frame.
                if (self.vo_update_cb is not None
                        and odom_T is None
                        and vo_succeeded):
                    self.vo_update_cb(
                        T_cum[:3, 3].copy(), T_cum[:3, :3].copy(), n_inliers)

                # Record camera position for the trajectory trail
                trajectory.append(T_cum[:3, 3].copy())

                if use_tsdf:
                    # Volumetric fusion: integrate this RGBD frame.  The fused
                    # cloud is extracted later at the navmesh cadence (extracting
                    # every frame would be too slow).
                    tsdf.integrate(new_depth, new_img, focal, cx, cy, T_cum)
                    frames_integrated += 1
                else:
                    R_w = T_cum[:3, :3]
                    t_w = T_cum[:3,  3]

                    # Coarse nav accumulation (navmesh RANSAC)
                    world_nav = (R_w @ new_cam.T).T + t_w
                    if not cfg.ACCUM_ENABLED:
                        accum_pts = world_nav
                    elif accum_pts is None:
                        accum_pts = world_nav
                    else:
                        accum_pts = np.concatenate([accum_pts, world_nav], axis=0)
                        accum_pts = voxel_downsample_pts(accum_pts, cfg.NAV_ACCUM_VOXEL)
                        if len(accum_pts) > 5000:
                            accum_pts = sor_pts(accum_pts, nb=10, std_ratio=2.0)
                        if len(accum_pts) > cfg.NAV_ACCUM_MAX_PTS:
                            accum_pts = accum_pts[-cfg.NAV_ACCUM_MAX_PTS // 2:]

                    # Fine coloured accumulation (display map)
                    world_map = (R_w @ new_map_pts.T).T + t_w
                    if len(world_map) == 0:
                        pass   # nothing to add (all points beyond MAP_MAX_DEPTH_M)
                    elif not cfg.ACCUM_ENABLED:
                        accum_pts_fine = world_map
                        accum_colors   = new_map_colors
                    elif accum_colors is None:
                        accum_pts_fine = world_map
                        accum_colors   = new_map_colors
                    else:
                        accum_pts_fine = np.concatenate(
                            [accum_pts_fine, world_map], axis=0)
                        accum_colors   = np.concatenate(
                            [accum_colors, new_map_colors], axis=0)
                        accum_pts_fine, accum_colors = voxel_downsample_colored(
                            accum_pts_fine, accum_colors, cfg.VOXEL_SIZE)
                        if len(accum_pts_fine) > cfg.NAV_ACCUM_MAX_PTS:
                            accum_pts_fine = accum_pts_fine[-cfg.NAV_ACCUM_MAX_PTS // 2:]
                            accum_colors   = accum_colors  [-cfg.NAV_ACCUM_MAX_PTS // 2:]

                    # Push the latest coloured map to the viewer, bundling the
                    # frame's historical pose so the viewer can display it.
                    if accum_pts_fine is not None:
                        _push(map_queue, dict(
                            pts         = accum_pts_fine.astype(np.float32),
                            colors      = accum_colors.astype(np.float32),
                            frame_count = placed_count,
                            cam_pos     = T_cum[:3, 3].copy().astype(np.float32),
                            cam_yaw_deg = _cam_yaw_deg,
                            src         = _frame_src,
                        ))

                # Save state for next frame's alignment
                if odom_T is not None:
                    prev_odom_T = T_cum.copy()
                prev_cam   = new_cam
                prev_img   = new_img
                prev_depth = new_depth
                prev_focal = focal
                prev_cx    = cx
                prev_cy    = cy

                got_new = True

            # Stop-and-go: whether the hold also spans the planner, or lifts as
            # soon as the frame is in the map.
            wait_plan = bool(getattr(cfg, "STOP_AND_GO_WAIT_NAVMESH", False))

            now = time.time()

            if use_tsdf:
                if frames_integrated == 0:
                    # Nothing fused yet, so there is no cloud to plan on — lift
                    # any hold rather than stranding the robot on a first frame
                    # the alignment rejected.
                    if drained_any:
                        motion_gate.release()
                    time.sleep(0.2)
                    continue
                # Map refresh (fast): extract the fused surface and push it for
                # display on its own cadence, decoupled from the navmesh worker
                # so newly-seen areas appear promptly.
                if got_new and now - last_map_run >= cfg.MAP_INTERVAL_S:
                    last_map_run = now
                    ex_pts, ex_cols = tsdf.extract()
                    if len(ex_pts) >= cfg.MIN_FLOOR_POINTS * 2:
                        _push(map_queue, dict(pts=ex_pts, colors=ex_cols))
                        accum_pts = voxel_downsample_pts(ex_pts, cfg.NAV_ACCUM_VOXEL)

            # Publish the latest cloud + camera pose for the navmesh worker.
            # This is a cheap reference hand-off — the worker does the heavy
            # SOR + compute_navmesh on its own thread.
            published = False
            if got_new and accum_pts is not None:
                traj = (np.array(trajectory, dtype=np.float32)
                        if len(trajectory) >= 2 else None)
                with self._nav_lock:
                    self._nav_input = (
                        accum_pts,
                        T_cum[:3, 3].copy(),
                        T_cum[:3, :3] @ np.array([0.0, 0.0, -1.0]),
                        traj,
                    )
                    if drained_any and wait_plan:
                        self._plan_hold = True
                published = True

            # Stop-and-go: this frame is done with the map.  Release now unless
            # the hold also spans planning, in which case the worker owns it and
            # releases once it has published a path computed on this cloud.
            if drained_any and not (published and wait_plan):
                motion_gate.release()

            time.sleep(0.1 if use_tsdf else 0.05)

        print("[Navmesh] Stopped")

    def _navmesh_worker(self) -> None:
        """Recompute the navmesh on the latest published cloud, off the main loop.

        Reads the (accum_pts, camera pose, trajectory) snapshot published by
        run(), recomputes every NAV_INTERVAL_S, and pushes the result to
        navmesh_queue. Keeps its own committed exploration goal so the path
        doesn't churn between recomputes.
        """
        current_goal = None
        last_run     = 0.0
        while not stop_event.is_set():
            with self._nav_lock:
                if self._nav_reset:
                    self._nav_reset = False
                    current_goal = None
                inp = self._nav_input
                # Take the stop-and-go hold together with the cloud it belongs
                # to, so a computation already in flight when the hold was set
                # can't release it — that would free the robot on a stale path.
                serving_hold    = self._plan_hold
                self._plan_hold = False

            if inp is None:
                if serving_hold:
                    motion_gate.release()   # nothing to plan on
                time.sleep(0.2)
                continue
            # The rate limit exists to stop the worker re-planning the same
            # cloud.  While a frame is standing still waiting on this plan it
            # would only add dead time: stop-and-go already paces one plan per
            # frame, so skip it when we hold.
            if not serving_hold and time.time() - last_run < cfg.NAV_INTERVAL_S:
                time.sleep(0.1)
                continue

            accum_pts, cam_world_pos, cam_world_fwd, traj = inp
            if accum_pts is None or len(accum_pts) < cfg.MIN_FLOOR_POINTS * 2:
                if serving_hold:
                    motion_gate.release()   # too little cloud to plan on yet
                time.sleep(0.2)
                continue

            # Adaptive SOR: scale nb down on large clouds so the KDTree query
            # does not dominate runtime.
            nb_sor      = max(4, min(10, 60_000 // max(len(accum_pts), 1)))
            clean_accum = sor_pts(accum_pts, nb=nb_sor, std_ratio=2.0)
            if len(clean_accum) < cfg.MIN_FLOOR_POINTS * 2:
                clean_accum = accum_pts   # not enough pts to SOR safely

            print(f"[Navmesh] Computing on {len(clean_accum):,} pts "
                  f"(raw={len(accum_pts):,}, cam @ {cam_world_pos.round(2)})...")
            t0  = time.time()
            nav = compute_navmesh(clean_accum, self.up_idx,
                                  camera_origin  = cam_world_pos,
                                  camera_forward = cam_world_fwd,
                                  prev_goal      = current_goal)
            print(f"[Navmesh] Done in {time.time() - t0:.2f}s")
            last_run = time.time()

            if nav is not None:
                current_goal = nav.get("goal")   # commit goal across recomputes

                # Path-latency correction: the robot may have moved significantly
                # during the ~0.5–3 s compute_navmesh() call.  Re-run just the
                # cheap A* step from the current measured pose so the published
                # path starts where the robot actually is now, not where it was
                # when computation began.
                if self.pose_source is not None:
                    try:
                        T_cur = self.pose_source()
                        if T_cur is not None:
                            cur_pos = np.asarray(T_cur[:3, 3], dtype=np.float64)
                            shift   = float(np.linalg.norm(cur_pos - cam_world_pos))
                            if shift > 0.02:   # moved > 2 cm during compute
                                new_path, new_goal = recompute_path(
                                    nav["free_nodes"], nav["edges"],
                                    cur_pos, current_goal)
                                nav["path_pts"] = new_path
                                if new_goal is not None:
                                    nav["goal"]  = new_goal
                                    current_goal = new_goal
                                print(f"[Navmesh] Path corrected for {shift:.3f} m "
                                      f"robot movement during compute")
                    except Exception as exc:
                        print(f"[Navmesh] pose_source error (path correction skipped): {exc}")

                nav["trajectory"]    = traj
                nav["frame_cam_pos"] = cam_world_pos.astype(np.float32)
                nav["frame_cam_yaw"] = float(np.degrees(
                    np.arctan2(-cam_world_fwd[0], -cam_world_fwd[2])))
                _push(navmesh_queue, nav)

            # Plan published — or compute_navmesh() found nothing, in which case
            # waiting longer won't help.  Either way this frame's planning is
            # finished, so let the robot drive.
            if serving_hold:
                motion_gate.release()

        print("[Navmesh] Worker stopped")
