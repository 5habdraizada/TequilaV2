"""All tunable constants for the TEQUILA pipeline. Overridable from the CLI via main.py."""

# Depth model — Hugging Face metric-depth model, outputs real distances in metres.
# Indoor: Small (24.8M params, fast) / Large (335M params, accurate); also an
# Outdoor-Large variant. See depth-anything/Depth-Anything-V2-Metric-* on the Hub.
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"

INFER_WIDTH    = 1280    # inference image width (try 640 on CPU for speed)
MAX_DEPTH_M    = 10.0    # clip anything beyond this distance (metres)
FOV_H_DEG      = 70.0    # horizontal FOV in degrees; ignored when FISHEYE=True

# Metric correction for the depth model's output, applied before clipping:
#     corrected = DEPTH_SCALE * raw + DEPTH_OFFSET
#
# The model predicts metres, but a metric depth model carries an implicit
# camera and an implicit scene prior: it infers absolute distance partly from
# how large things appear, so a field of view unlike its training data — or a
# subject closer than anything it was trained on — biases the output.
#
# Both terms exist because the error is not always multiplicative, and which
# form fits can only be told from readings spread across the working range. On
# the RB3 it turned out multiplicative (~1.74x too far over 0.90-2.33 m), but a
# fit over a 0.21 m span first claimed a constant +0.74 m offset just as
# convincingly — over a short span the two are indistinguishable.
#
# MEASURE these, don't derive them — they depend on the lens, on
# UNDISTORT_FOV_DEG and on how the HF processor resizes the input. Collect
# readings across the working range and fit:
#     python3 tools/depth_probe.py --true-dist 0.90 --record
#     python3 tools/depth_probe.py --true-dist 2.00 --record   # ...and so on
#     python3 tools/depth_probe.py --fit
# Identity (1.0, 0.0) = trust the model as-is.
DEPTH_SCALE    = 1.0
DEPTH_OFFSET   = 0.0

# Fisheye undistortion — rectify to rectilinear before depth inference so the
# pinhole back-projection (r = f·tanθ) is valid. Modelled as an equidistant
# fisheye (r = f·θ); the back-projection focal is derived from UNDISTORT_FOV_DEG.
FISHEYE              = False
FISHEYE_FOCAL_MM     = 1.42     # lens focal length (mm)
SENSOR_PIXEL_UM      = 1.55     # sensor pixel pitch (µm)
SENSOR_FULL_WIDTH_PX = 4056     # full sensor width (px); capture assumed full-width
UNDISTORT_FOV_DEG    = 90.0     # output rectilinear HFOV, kept below the lens's ~128°
# Measured calibration (preferred over the equidistant approximation above).
# Point at the .npz from tools/camera_calibration.py (keys camMatrix, distCoeff).
FISHEYE_CALIB_NPZ    = ""
FISHEYE_CALIB_WH     = (1280, 720)   # resolution the calibration was captured at

# Capture / timing
CAPTURE_INTERVAL_S = 3.0   # seconds between webcam captures
FRAME_SKIP         = 30    # process every Nth video frame (video-file mode)
NAV_INTERVAL_S     = 1.0   # seconds between navmesh recomputes
MAP_INTERVAL_S     = 0.5   # seconds between map refreshes; decoupled from
                           # NAV_INTERVAL_S so the cloud updates without waiting
                           # on the (slower) navmesh recompute
MIN_FRAME_BRIGHTNESS = 0.0 # skip webcam frames below this mean brightness
                           # (camera warm-up / black frames); 0 = disabled
PORT               = 8080  # viser web-viewer port

# Stop-and-go capture — hold the robot still from just before a frame is
# captured until the pipeline has finished with it.  The frame is then taken
# from a stationary viewpoint (no motion blur, no rolling-shutter skew) and the
# pose stamped on it cannot go stale while depth inference runs.  The robot
# drives only in the CAPTURE_INTERVAL_S window between frames.
# Off by default — it only means anything when a robot is driving; the RB3
# deployment turns it on (see robot_deploy/rb3/config.py).
STOP_AND_GO           = False
STOP_AND_GO_SETTLE_S  = 0.25  # pause after braking before grabbing the frame,
                              # so the chassis stops rocking
STOP_AND_GO_TIMEOUT_S = 5.0   # failsafe: release the hold anyway if the frame
                              # never reaches the map (dropped / inference
                              # returned nothing), so the robot can't deadlock

# Extend the hold across planning as well: the robot stays still until the
# navmesh worker has published a path computed on the cloud this frame went
# into, so it never drives on a plan that predates what it just saw.  Costs
# the navmesh compute time (~0.5-3 s) on every cycle — raise
# STOP_AND_GO_TIMEOUT_S to cover inference + planning when enabling this.
STOP_AND_GO_WAIT_NAVMESH = False

# Segmentation (unused in default pipeline, kept for reference)
SAT_THRESH    = 22
VAL_THRESH    = 45
BG_DILATE_PX  = 10
BG_FILL_COLOR = (114, 114, 114)

# Point-cloud / Gaussian splat display
VOXEL_SIZE       = 0.02   # voxel grid cell size (metres) for display cloud
SOR_NB_NEIGHBORS = 20     # Statistical Outlier Removal: neighbours to consider
SOR_STD_RATIO    = 2.0    # SOR: keep points within mean + ratio×std

# Gaussian splat rendering — replaces the raw point cloud when USE_SPLATS=True,
# rendering each map point as a small isotropic 3-D Gaussian via viser's splat renderer.
USE_SPLATS    = False   # raw points render crisper; splats can look washed-out
SPLAT_RADIUS  = 0.012   # splat half-width in metres (only used if USE_SPLATS)
SPLAT_OPACITY = 0.9     # per-splat opacity in [0, 1]
POINT_SIZE    = 0.012   # raw point cloud dot size (metres) when USE_SPLATS=False

# Flying-pixel / depth-edge removal — see depth_edge_mask() for the erosion +
# gradient + dilation pipeline these feed into.
EDGE_WINDOW_PX  = 11    # erosion kernel size (pixels)
EDGE_THRESHOLD  = 0.20  # relative depth jump to flag as flying pixel
GRAD_THRESHOLD  = 0.40  # relative gradient limit: grad/depth > this → edge pixel
EDGE_DILATE_PX  = 2     # pixels to dilate the bad-pixel mask (0 = no dilation)

# Occlusion / wall helpers (available but not used in default pipeline)
OCCLUSION_TOLERANCE     = 0.20
OCCLUSION_WIN_PX        = 20
REMOVE_WALLS            = True
WALL_DEPTH_PERCENTILE   = 78
WALL_FLATNESS_THRESHOLD = 0.018
WALL_LOCAL_RADIUS       = 20

# Floor detection — GPP (Ground Principal Plane): divides the cloud into angular
# sectors, fits a PCA plane per sector, finds the largest consensus group, then
# refines with least-squares.
UP_AXIS            = "y"
MAX_FLOOR_TILT_DEG = 30.0   # max angle between floor normal and up-axis (degrees)
FLOOR_RANSAC_DIST  = 0.20   # inlier band width (metres); wider pulls more floor
                             # points in, keeping them out of the obstacle cloud
MIN_FLOOR_POINTS   = 200    # minimum inliers to accept a floor plane
GPP_N_SECTORS      = 8      # angular sectors around the camera (8 = 45° each)
GPP_MIN_SECTOR_PTS = 10     # ignore sectors with fewer points
GPP_CONSENSUS_DEG  = 15.0   # max normal-angle difference (°) for two sectors to agree
GPP_MIN_SECTORS    = 1      # min consensus sectors to accept a plane (1 = lenient)

# Navmesh grid
NAV_PATH_ONLY     = True   # True = obstacles + path only; False = also draw the
                           # full free/blocked grid, edge web, trail (debug view)
NAV_GOAL_REACHED_M = 0.5   # exploration goal commitment: keep heading to the
                           # current goal until within this distance (or it becomes
                           # unreachable) instead of re-picking every recompute
NODE_SPACING      = 0.15   # metres between navmesh grid nodes
NODE_ABOVE_FLOOR  = 0.04   # metres above floor for each node (avoids z-fighting)
OBS_CLEARANCE_R   = 0.40   # obstacle clearance radius (metres) per node
OBS_HEIGHT_MIN    = 0.18   # ignore obstacles below this height above floor
                             # (must exceed floor noise + VO drift, ~10-15 cm)
OBS_HEIGHT_MAX    = 0.80   # ignore obstacles above this height above floor
OBS_VOXEL_SIZE    = 0.05   # voxel size for obstacle deduplication
OBS_DENOISE_NB    = 10     # SOR neighbours for obstacle denoising
OBS_DENOISE_STD   = 1.5    # SOR std-ratio for obstacle denoising
FLOOR_PROX_FACTOR = 1      # remove obstacle pts within this × NODE_SPACING of floor
EDGE_MAX_DIST     = NODE_SPACING * 2.0  # max edge length between free nodes
EDGE_CHECK_STEPS  = 20     # line-of-sight samples per edge (more → fewer clip-throughs)

# Point accumulation. Planar-motion lock: the robot drives on a flat floor, so
# true camera motion is only 3-DOF (x, z, yaw). Each frame's cumulative pose is
# projected back onto that plane — pitch/roll removed, height pinned to floor-0 —
# stopping per-frame VO error from stacking the floor at different heights.
# Assumes a level, forward-facing camera mount.
PLANAR_LOCK       = True

# Fused map — correct overlapping views until they agree, then average them into
# one surface, instead of piling up every frame's points (see tsdf.py). Assumes a
# camera moving on a floor, so the RB3 turns it on and the webcam leaves it off.
USE_TSDF          = False
TSDF_VOXEL_M      = 0.03   # TSDF voxel size (metres) — smaller = finer + slower
TSDF_TRUNC_M      = 0.12   # signed-distance truncation (≈4 voxels)

NAV_ACCUM_VOXEL   = VOXEL_SIZE * 3  # dedup voxel for accumulated cloud
NAV_ACCUM_MAX_PTS = 500_000         # hard cap to prevent unbounded memory growth
ACCUM_ENABLED     = True            # False = single-frame mode (product/turntable)
MAP_MAX_DEPTH_M   = 3.0             # accumulate only within this distance
                                     # (limits fan-arm length when alignment drifts)
NAV_MAX_DEPTH_M   = 5.0             # cap depth for the navmesh cloud — distant
                                     # depth error scales with range into spurious
                                     # obstacles / floor noise

# ICP frame alignment (fallback when ORB+PnP fails)
ICP_MAX_DIST    = 1.0    # max correspondence distance (metres)
ICP_MAX_ITER    = 50     # iterations per frame
ICP_FIT_DIST    = 0.10   # distance (metres) within which an aligned point counts
                         # towards fitness. Must be far tighter than ICP_MAX_DIST:
                         # indoors nearly every point has a neighbour within 1 m,
                         # so fitness measured there reads 1.00 for any pose
ICP_FITNESS_MIN = 0.70   # min fraction of points within ICP_FIT_DIST to accept.
                         # Synthetic room: good fits >= 0.79, wrong ones <= 0.65
ICP_SUBSAMPLE   = 3000   # subsample size per cloud (for speed)
ICP_MAX_SHIFT_M = 2.0    # max translation per frame — rejects wild drifts
ICP_MAX_ROT_DEG = 15.0   # max rotation per frame — rejects wild spins

# Visual Odometry (SIFT + PnP) — primary alignment
VO_MAX_FEATURES = 2000   # SIFT features per frame
VO_RATIO_TEST   = 0.75   # Lowe's ratio test threshold for match filtering
VO_MIN_INLIERS  = 20     # minimum PnP inliers to accept alignment
VO_RANSAC_ITER  = 200    # solvePnPRansac iterations
VO_REPROJ_ERR   = 4.0    # reprojection error threshold (pixels)
VO_MAX_SHIFT_M  = 2.0    # max translation per frame (metres)
VO_MAX_ROT_DEG  = 60.0   # max rotation per frame (degrees). The inlier count is the
                         # real test; this only bounds it by how far a 70-90 deg
                         # view can turn and still share scene with the last one
VO_MIN_SHIFT_M  = 0.03   # below this AND VO_MIN_ROT_DEG = duplicate view, not added
VO_MIN_ROT_DEG  = 1.0    # to the map (its motion is carried over, never dropped)
VO_MAX_DEPTH_M  = 4.0    # use keypoints out to this depth. Separate from
                         # MAP_MAX_DEPTH_M, which is a display limit: tying the two
                         # left the tracker blind in any room deeper than the map

# Anchor tracking (KLT + PnP) — the high-rate EKF correction path.
#
# Depth inference takes ~1.5-2.5 s, so consecutive depth frames can be 60-130°
# of yaw apart — wider than UNDISTORT_FOV_DEG, leaving no shared scene for
# frame-to-frame VO to match. This tracks the live camera against the last
# frame that HAS depth instead, so the pairs compared are a fraction of a
# second (a few degrees) apart rather than a whole inference apart.
#
# Enabled per-deployment; the RB3 turns it on (see robot_deploy/rb3/config.py).
VO_TRACK_ENABLED      = False
VO_TRACK_HZ           = 5.0    # tracking attempts per second (cap; camera may be slower)
VO_TRACK_MAX_FEATURES = 400    # corners per anchor — KLT cost scales with this
VO_TRACK_QUALITY      = 0.01   # goodFeaturesToTrack quality level
VO_TRACK_MIN_DIST     = 8      # min pixel spacing between corners
VO_TRACK_FB_PX        = 1.5    # forward-backward error limit (px) for a kept track
# Retire an anchor once this fraction of its original points is gone. As tracks
# are lost the survivors cluster into one part of the image, and PnP on a small
# clustered set returns a confident, wrong pose rather than failing — measured
# on a synthetic turn, error stayed under 0.5° down to ~0.28 survival and blew
# past 90° by 0.15. A wrong pose is worse than none, so stop early.
VO_TRACK_MIN_FRAC     = 0.25
VO_TRACK_WIN_PX       = 31     # KLT window; bigger survives more per-step motion
VO_TRACK_PYR_LEVELS   = 4      # KLT pyramid levels; each one doubles the motion it can follow
VO_TRACK_LOG_EVERY    = 10     # print one tracker outcome per N attempts (0 = silent)
