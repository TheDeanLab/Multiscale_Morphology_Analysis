#!/usr/bin/env python3
"""Register matched pre- and post-expansion fluorescence volumes.

Supplementary Fig. S1H: orthogonal overlays and directional expansion factors.
Landmarks are reserved for validation; affine scales are not modified by the
optional residual B-spline registration. Inputs must already be isotropic.
"""

from pathlib import Path
import argparse
import json
import traceback
import numpy as np
import pandas as pd
import tifffile
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude
from scipy.optimize import differential_evolution, minimize

# ======================= EDIT SETTINGS ============================
PRE_FOLDER = Path(__file__).resolve().parent / "pre"
POST_FOLDER = Path(__file__).resolve().parent / "post"
OUTPUT_FOLDER = Path(__file__).resolve().parent / "registration_results"
PRE_SUFFIX, POST_SUFFIX = "_1x_isotropic", "_4x_isotropic"
PRE_AXES, POST_AXES = "AUTO", "AUTO"   # or "CZYX", "ZCYX", "ZYXC"
PRE_SPACING_XYZ_UM = (0.15, 0.15, 0.15)
POST_SPACING_XYZ_UM = (0.15, 0.15, 0.15)
EXPECTED_EF = 4.0
REGISTER_USING = (1,)  # 0=Ch1, 1=Ch2; keep your currently preferred reference
COARSE_MAX_DIM = 85
MIN_OVERLAP = 0.30
EF_RANGE = (3.2, 4.8)
XY_SHIFT_FOV = 0.40
Z_SHIFT_FOV = 1.0
DE_ITERATIONS = 80
XY_INIT_ITERATIONS = 30
STRUCTURE_SIGMA = 1.0
XY_INIT_MAX_DIM = 140
DE_POPSIZE = 12
Z_STARTS = (3.0, 3.5, 4.0, 4.5, 5.0)
SEED = 19
LOCAL_REFINEMENT_ITER = 55
MIN_ACCEPTED_SCORE_GAIN = 0.002
# Keep refinement near the good baseline solution, rather than restarting broadly.
REFINE_TRANSLATION_ONLY_FIRST = True
MAX_LOCAL_EF_CHANGE = 0.40    # maximum change from good isotropic seed
MAX_LOCAL_SHIFT_FRACTION = 0.15  # fraction of post image physical FOV
# Diagnostic: profile EFz while optimizing Z translation (rather than fixing it)
EFZ_PROFILE_POINTS = 21
# Final higher-resolution residual translation refinement (EF held fixed).
ENABLE_FINE_SHIFT = True
FINE_MAX_DIM = 260
FINE_MAX_SHIFT_PRE_XY_PIXELS = 3.0
FINE_MAX_SHIFT_PRE_Z_SLICES = 2.0
FINE_MIN_GAIN = 0.001
FINE_MAX_ITER = 35


# Use the full Z range by default; export overlays for all slices.
# Keep a generous middle slab so that axial correspondence is still measurable.
PRE_MIDDLE_Z_FRACTION = (0.0, 1.0)
POST_MIDDLE_Z_FRACTION = (0.0, 1.0)
# Set to (0.0, 1.0) to disable cropping for either stack.
# Full-Z matching: do NOT assume that the same Z percentages correspond.
# The optimizer searches Z translation across both full stacks.
ENABLE_ROTATION_REFINEMENT = True
MAX_XY_ROTATION_DEG = 25.0  # Z-axis rotation
MAX_TILT_DEG = 10.0         # X/Y-axis rotations
ROTATION_STARTS_DEG = (-25, -12, 0, 12, 25)
ROTATION_COARSE_MAX_DIM = 65
ROTATION_SEEDS_TO_REFINE = 6
ROTATION_FINE_MAX_DIM = 180
ROTATION_MAX_ITER = 55
ROTATION_MIN_GAIN = 0.001
# Progressive search: (max |Rx/Ry|, max |Rz|), in degrees.
PROGRESSIVE_ROTATION_STAGES = [(3, 5), (5, 10), (8, 15), (10, 25)]
PROGRESSIVE_ROTATION_PENALTY = 0.015  # score units per (angle/10deg)^2
PROGRESSIVE_FIRST_MIN_GAIN = 0.001
PROGRESSIVE_NEXT_MIN_GAIN = 0.012  # require a real improvement to widen angles
PROGRESSIVE_STOP_ON_NO_GAIN = True
PROGRESSIVE_SEED_STEP_DEG = 3.0
PROGRESSIVE_Z_SEEDS = 7
PROGRESSIVE_SEEDS_TO_REFINE = 5
PROGRESSIVE_MAX_ITER = 40
# Prefer sharp overlap planes during similarity evaluation (not cropping).
ENABLE_FOCUS_WEIGHTING = True
FOCUS_WEIGHT_FLOOR = 0.35
# Conservative candidate ranking / quality control (tune with manually verified pairs)
ENABLE_SPATIAL_CONSISTENCY = True
LOCAL_GRID = (2, 3, 3)  # Z, Y, X; spatially separated blocks
LOCAL_MIN_ACTIVE = 100
LOCAL_MIN_BLOCKS = 5
LOCAL_CORRELATION_FLOOR = 0.08
LOCAL_CONSISTENCY_WEIGHT = 0.16
QC_MIN_LOCAL_PASS_FRACTION = 0.60
QC_MIN_OVERLAP = 0.35
QC_MIN_LOCAL_BLOCKS = 5
QC_MIN_PEARSON = 0.12
# Reject implausible rotation candidates rather than rewarding tiny patches
ROTATION_QC_ON_FINE = True
# V15 validation settings (do not treat automatic QC as ground truth)
VALIDATION_MAX_DIM = 180
VALIDATION_GRID_ZYX = (3, 3, 3)
VALIDATION_MIN_ACTIVE = 100
ENABLE_ISOTROPIC_COMPARISON = True
# Single Excel workbook for ALL samples: worksheet Landmarks
# Columns: Sample_ID, Landmark_ID, Pre_Channel, Post_Channel, Pre_X, Pre_Y, Pre_Z, Post_X, Post_Y, Post_Z
# Channels are C1/C2 (or 1/2), independent of REGISTER_USING; coordinates are zero-based XYZ indices.
# Channel columns document WHICH fluorescence channel shows each physical landmark.
# All channels must be spatially coregistered within each stack (no channel-specific geometry).
# Coordinates refer to ORIGINAL pre/post images, not registered images.
# Your Excel X/Y are Fiji-calibrated micrometers; Z is a Fiji 1-based slice number.
LANDMARK_XY_UNITS = "um"  # "um" or "pixel"
LANDMARK_Z_BASE = 1       # 1 for Fiji slice numbers; 0 for Python indices
LANDMARK_EXCEL = str(Path(OUTPUT_FOLDER) / "all_sample_multichannel_landmarks.xlsx")  # single workbook, worksheet Landmarks
# Keep separate landmark points for evaluation, not for optimizing registration.
# optional, conservative B-spline residual deformation AFTER affine fit.
ENABLE_NONRIGID = True
NONRIGID_MAX_DIM = 160  # computational cap; use 120 for quick tests
NONRIGID_GRID_SPACING_UM = 18.0  # coarse control grid in PRE physical units
NONRIGID_MAX_ITER = 65
NONRIGID_MAX_DISPLACEMENT_UM = 3.0  # reject if exceeded (pre-space)
NONRIGID_MIN_NCC_GAIN = 0.015  # must improve on identical common mask
NONRIGID_MIN_VALID_VOXELS = 400
NONRIGID_MIN_JACOBIAN = 0.75  # avoid large local compression
NONRIGID_MAX_JACOBIAN = 1.25  # avoid large local expansion
NONRIGID_MAX_OUTLIER_FRACTION = 0.01
# Structural preservation settings; landmark coordinates are converted to voxel indices.
LANDMARK_MIN_SEPARATION_UM = 1.0
LANDMARK_MAX_PAIRS = 20000
LANDMARK_REFERENCE_EF = None  # set independently measured gel EF (e.g., 4.0) if available
# Reviewer-specific: pre-expansion length scales (um); customize to your features.
LENGTH_SCALE_BINS_UM = (0, 1, 2, 5, 10, 20, 50, 100, 200, float('inf'))
# Direction is assigned only when the pair points predominantly along one axis.
DIRECTION_DOMINANCE = 0.80
# No gel metadata file required. Each matched image pair is summarized as one sample.
# If multiple samples originate from one gel, sample-level variation is NOT between-gel variation.
# A manually measured expansion factor is preferred; fitted EF is flagged non-independent.
# Nominal expansion factor used only for correction sensitivity, not a substitute for measured EF.
NOMINAL_EXPANSION_FACTOR = 4.0
PRESERVATION_MAX_DIM = 160
SAVE_REJECTED_NONRIGID_DIAGNOSTICS = True
# Nonrigid is for residual deformation only; EFx/y/z ALWAYS come from affine.
# ==================================================================


# Export every diagnostic and cohort plot in both PNG and editable SVG.
# SVG text remains text (not outlined paths); image-based microscopy overlays
# are embedded as raster images within SVG, as required for pixel data.
import matplotlib as _mpl_for_svg
_mpl_for_svg.rcParams["svg.fonttype"] = "none"

def save_plot(fig, filename, *args, **kwargs):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, *args, **kwargs)
    if filename.suffix.lower() != ".svg":
        fig.savefig(filename.with_suffix(".svg"), *args, **kwargs)


def load_czyx(path, axes_override):
    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        a = series.asarray()
        axes = series.axes.upper() if axes_override == "AUTO" else axes_override.upper()
    if len(axes) != a.ndim:
        raise ValueError(f"{path}: TIFF shape {a.shape}, axes {axes}")
    for i in reversed(range(len(axes))):
        if axes[i] not in "CZYX":
            if a.shape[i] != 1:
                raise ValueError(f"Unsupported non-singleton axis {axes[i]}")
            a = np.take(a, 0, axis=i)
            axes = axes[:i] + axes[i+1:]
    if "C" not in axes:
        a = a[None]
        axes = "C" + axes
    if set(axes) != set("CZYX"):
        raise ValueError(f"Expected CZYX axes, got {axes}")
    a = np.transpose(a, [axes.index(k) for k in "CZYX"])
    if a.shape[0] != 2:
        raise ValueError(f"Expected two channels, got {a.shape}")
    return a

def norm(a):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, [1, 99.8])
    return np.clip((a-lo)/max(float(hi-lo), 1e-6), 0, 1)

def itk(a, spacing):
    im = sitk.GetImageFromArray(np.asarray(a, np.float32))
    im.SetSpacing(tuple(map(float, spacing)))
    return im

def middle_z_roi(im, fraction, label):
    """Crop blurred stack ends; preserve physical origin for correct transforms."""
    nz = im.GetSize()[2]
    z0 = max(0, min(nz-2, int(np.floor(nz*fraction[0]))))
    z1 = max(z0+2, min(nz, int(np.ceil(nz*fraction[1]))))
    roi = sitk.RegionOfInterest(im,
                                [im.GetSize()[0], im.GetSize()[1], z1-z0],
                                [0, 0, z0])
    print(f"{label}: fitting middle Z [{z0}:{z1}] / {nz} slices")
    return roi

def downsample(im, maxdim):
    old = np.array(im.GetSize(), dtype=int)
    size = np.maximum(2, np.ceil(old / max(1.0, old.max()/maxdim)).astype(int))
    spacing = np.array(im.GetSpacing())*(old-1)/np.maximum(size-1, 1)
    return sitk.Resample(im, size.tolist(), sitk.Transform(im.GetDimension(), sitk.sitkIdentity),
                         sitk.sitkLinear, im.GetOrigin(), tuple(spacing),
                         im.GetDirection(), 0.0, sitk.sitkFloat32)

def center(im):
    return np.array(im.TransformContinuousIndexToPhysicalPoint(
        [(s-1)/2 for s in im.GetSize()]))

def transform(fixed, moving, p):
    # p = EFx, EFy, EFz, shiftX, shiftY, shiftZ, Rx, Ry, Rz (radians).
    # Fixed/pre physical coordinates -> moving/post physical coordinates.
    # Rotation @ diagonal expansion: NO SHEAR or nonrigid deformation.
    cf, cm = center(fixed), center(moving)
    rx, ry, rz = (np.asarray(p[6:9], float) if len(p) >= 9
                  else (0.0, 0.0, float(p[6]) if len(p) == 7 else 0.0))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    matrix = (Rz @ Ry @ Rx) @ np.diag(np.asarray(p[:3], dtype=float))
    t = sitk.AffineTransform(3)
    t.SetCenter(tuple(cf))
    t.SetMatrix(tuple(matrix.ravel()))
    t.SetTranslation(tuple(cm-cf+np.asarray(p[3:6])))
    return t

def warped_and_mask(fixed, moving, tfm):
    w = sitk.GetArrayFromImage(sitk.Resample(
        moving, fixed, tfm, sitk.sitkLinear, 0.0, sitk.sitkFloat32))
    # Geometry mask: do not confuse zero padding with true image background
    ones = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
    ones.CopyInformation(moving)
    ones = ones + 1
    m = sitk.GetArrayFromImage(sitk.Resample(
        ones, fixed, tfm, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
    return w, m

def pearson(a, b):
    if len(a) < 80:
        return np.nan
    a = a.astype(np.float64)-np.mean(a)
    b = b.astype(np.float64)-np.mean(b)
    den = np.sqrt(np.dot(a, a)*np.dot(b, b))
    return float(np.dot(a, b)/den) if den > 1e-10 else np.nan

def structure_image(im):
    """Intensity-insensitive spatial structure map; retain original geometry."""
    a = sitk.GetArrayFromImage(im)
    sm = gaussian_filter(a, STRUCTURE_SIGMA)
    grad = gaussian_gradient_magnitude(sm, 1.0)
    lo, hi = np.percentile(grad, (5, 99.5))
    out = itk(np.clip((grad-lo)/max(hi-lo, 1e-8), 0, 1), im.GetSpacing())
    out.CopyInformation(im)
    return out


def mutual_information(a, b, bins=32):
    """Normalized mutual information; robust to nonlinear contrast changes."""
    if a.size < 150:
        return np.nan
    h, _, _ = np.histogram2d(np.clip(a, 0, 1), np.clip(b, 0, 1),
                             bins=bins, range=((0, 1), (0, 1)))
    h = h / max(h.sum(), 1)
    px, py = h.sum(1), h.sum(0)
    nz = h > 0
    mi = np.sum(h[nz] * np.log(h[nz] / (px[:, None]*py[None, :])[nz]))
    hx = -np.sum(px[px > 0]*np.log(px[px > 0]))
    hy = -np.sum(py[py > 0]*np.log(py[py > 0]))
    return float(2*mi/max(hx+hy, 1e-8))


def xy_initialize(f, m):
    """Estimate lateral scale/shift independently from Z using XY projections.
    The projection stage is ONLY an initializer; final EFs use 3D data.
    """
    fa = sitk.GetArrayFromImage(f)
    ma = sitk.GetArrayFromImage(m)
    # 90th percentile projections reduce dependence on stack length.
    pf = np.percentile(fa, 90, axis=0).astype(np.float32)
    pm = np.percentile(ma, 90, axis=0).astype(np.float32)
    fi = sitk.GetImageFromArray(pf)
    mi = sitk.GetImageFromArray(pm)
    fi.SetSpacing(f.GetSpacing()[:2]); mi.SetSpacing(m.GetSpacing()[:2])
    fi.SetOrigin(f.GetOrigin()[:2]); mi.SetOrigin(m.GetOrigin()[:2])
    fi = downsample(fi, XY_INIT_MAX_DIM)
    mi = downsample(mi, XY_INIT_MAX_DIM)
    fa = sitk.GetArrayFromImage(fi)
    ca = np.array(fi.TransformContinuousIndexToPhysicalPoint([(v-1)/2 for v in fi.GetSize()]))
    cb = np.array(mi.TransformContinuousIndexToPhysicalPoint([(v-1)/2 for v in mi.GetSize()]))
    fov = np.maximum(np.array(fi.GetSize())*np.array(fi.GetSpacing())*EXPECTED_EF,
                     np.array(mi.GetSize())*np.array(mi.GetSpacing()))
    bounds = [EF_RANGE, (-fov[0]*XY_SHIFT_FOV, fov[0]*XY_SHIFT_FOV),
              (-fov[1]*XY_SHIFT_FOV, fov[1]*XY_SHIFT_FOV)]
    def score(q):
        t = sitk.AffineTransform(2)
        t.SetCenter(tuple(ca))
        t.SetMatrix((q[0], 0, 0, q[0]))
        t.SetTranslation(tuple(cb-ca+q[1:]))
        w = sitk.GetArrayFromImage(sitk.Resample(mi, fi, t, sitk.sitkLinear, 0, sitk.sitkFloat32))
        ones = sitk.Image(mi.GetSize(), sitk.sitkUInt8)
        ones.CopyInformation(mi); ones = ones+1
        mask = sitk.GetArrayFromImage(sitk.Resample(ones, fi, t, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)) > 0
        if mask.mean() < MIN_OVERLAP:
            return 2.0
        active = mask & ((fa > 0.06) | (w > 0.06))
        if active.sum() < 80:
            return 2.0
        corr = pearson(fa[active], w[active])
        mi_val = mutual_information(fa[active], w[active])
        if not np.isfinite(corr) or not np.isfinite(mi_val):
            return 2.0
        return -(0.45*corr+0.55*mi_val)+0.10*(1-mask.mean())
    result = differential_evolution(score, bounds, maxiter=XY_INIT_ITERATIONS,
                                    popsize=7, seed=SEED, polish=True)
    print('XY initializer:', np.round(result.x, 3), 'score', round(result.fun, 3))
    return result.x


def spatial_consistency(a, w, valid, grid=LOCAL_GRID):
    """Independent local correlations across spatially separated 3D blocks.

    Evaluate only geometrically valid, signal-bearing voxels.  This discourages
    an accidental match confined to a single bright feature.  Returns both
    the individual block scores and a robust summary.
    """
    scores = []
    zcuts = np.linspace(0, a.shape[0], grid[0]+1, dtype=int)
    ycuts = np.linspace(0, a.shape[1], grid[1]+1, dtype=int)
    xcuts = np.linspace(0, a.shape[2], grid[2]+1, dtype=int)
    for iz in range(grid[0]):
        for iy in range(grid[1]):
            for ix in range(grid[2]):
                sl = (slice(zcuts[iz], zcuts[iz+1]),
                      slice(ycuts[iy], ycuts[iy+1]),
                      slice(xcuts[ix], xcuts[ix+1]))
                aa, bb, vv = a[sl], w[sl], valid[sl]
                active = vv & ((aa > 0.08) | (bb > 0.08))
                if active.sum() < LOCAL_MIN_ACTIVE:
                    continue
                r = pearson(aa[active], bb[active])
                if np.isfinite(r):
                    scores.append(float(r))
    good = np.array(scores, dtype=float)
    return {"n_blocks":len(scores),
            "median":float(np.median(good)) if len(good) else np.nan,
            "pass_fraction":float(np.mean(good >= LOCAL_CORRELATION_FLOOR)) if len(good) else 0.,
            "scores":scores}


def final_quality_check(fixed, moving, p):
    """Conservative QC; REVIEW_REQUIRED is not a proof of mismatch."""
    tfm = transform(fixed, moving, p)
    w, valid = warped_and_mask(fixed, moving, tfm)
    a = sitk.GetArrayViewFromImage(fixed)
    active = valid & ((a > 0.08) | (w > 0.08))
    local = spatial_consistency(a, w, valid)
    global_r = pearson(a[active], w[active]) if active.sum() >= 100 else np.nan
    overlap = float(valid.mean())
    issues = []
    if overlap < QC_MIN_OVERLAP: issues.append("low geometric overlap")
    if local["n_blocks"] < QC_MIN_LOCAL_BLOCKS: issues.append("too few independent matching regions")
    if local["pass_fraction"] < QC_MIN_LOCAL_PASS_FRACTION: issues.append("inconsistent local alignment")
    if not np.isfinite(global_r) or global_r < QC_MIN_PEARSON: issues.append("weak global correlation")
    return {"qc_status":"REVIEW_REQUIRED" if issues else "PASS",
            "qc_reasons":"; ".join(issues),
            "qc_overlap":overlap, "qc_global_pearson":float(global_r),
            "qc_local_median":local["median"],
            "qc_local_pass_fraction":local["pass_fraction"],
            "qc_local_blocks":local["n_blocks"],
            "qc_local_scores":local["scores"]}


def registration_objective(f, m, p, axial_weight=0.2):
    w, valid = warped_and_mask(f, m, transform(f, m, p))
    coverage = valid.mean()
    if coverage < MIN_OVERLAP:
        return 2.0 + (MIN_OVERLAP-coverage)
    a = sitk.GetArrayViewFromImage(f)
    active = valid & ((a > 0.08) | (w > 0.08))
    # Focus-aware matching: prefer slices with stronger spatial detail, but
    # never discard a Z region or require matching pre/post slice indices.
    if ENABLE_FOCUS_WEIGHTING and a.ndim == 3 and a.shape[0] >= 6:
        def sharpness(vol):
            # Robust 2D gradient energy for each axial plane.
            gy = np.diff(vol, axis=1)
            gx = np.diff(vol, axis=2)
            return np.sqrt(np.mean(gy*gy, axis=(1, 2)) +
                           np.mean(gx*gx, axis=(1, 2)))
        sharp = np.minimum(sharpness(a), sharpness(w))
        good_z = np.where(valid.mean(axis=(1, 2)) > 0.03)[0]
        if good_z.size >= 4:
            cutoff = np.percentile(sharp[good_z], 35)
            chosen = sharp >= max(cutoff, 1e-8)
            focused = active & chosen[:, None, None]
            if focused.sum() >= 150 and focused.sum() >= FOCUS_WEIGHT_FLOOR * active.sum():
                active = focused
    if active.sum() < 150:
        return 2.0
    r = pearson(a[active], w[active])
    if not np.isfinite(r):
        return 2.0
    # XZ and YZ projection terms emphasize axial structure, not just XY.
    # Mean projections of the valid region avoid artificial zeros outside overlap.
    scores = []
    for axis in (1, 2):  # project Y -> XZ, X -> YZ
        n = valid.sum(axis=axis)
        usable = n > 0
        if usable.sum() < 50:
            continue
        pa = np.sum(a*valid, axis=axis)/np.maximum(n, 1)
        pb = np.sum(w*valid, axis=axis)/np.maximum(n, 1)
        signal = usable & ((pa > 0.08) | (pb > 0.08))
        if signal.sum() >= 80:
            rr = pearson(pa[signal], pb[signal])
            if np.isfinite(rr):
                scores.append(rr)
    axial = float(np.mean(scores)) if scores else r
    # MI improves tolerance to intensity/contrast changes; structure maps
    # additionally reduce dependence on original staining intensity.
    mi = mutual_information(a[active], w[active])
    if not np.isfinite(mi):
        return 2.0
    similarity = 0.40*r + 0.40*mi + 0.20*axial
    if ENABLE_SPATIAL_CONSISTENCY:
        local = spatial_consistency(a, w, valid)
        if local["n_blocks"] < LOCAL_MIN_BLOCKS:
            return 2.0
        # Penalize candidates matching only a small spatially localized feature.
        similarity += LOCAL_CONSISTENCY_WEIGHT * (local["median"] + local["pass_fraction"] - 1.0)
    # Explicit penalty for tiny overlap; discourages "lucky" matches.
    return -similarity + 0.12*(1-coverage)

def fit(fixed_full, moving_full):
    """Estimate directional expansion and translation using staged optimization."""
    f = downsample(fixed_full, COARSE_MAX_DIM)
    m = downsample(moving_full, COARSE_MAX_DIM)
    fa = gaussian_filter(sitk.GetArrayFromImage(f), 0.65)
    ma = gaussian_filter(sitk.GetArrayFromImage(m), 0.65)
    fi = itk(fa, f.GetSpacing()); fi.CopyInformation(f)
    mi = itk(ma, m.GetSpacing()); mi.CopyInformation(m)
    f = structure_image(fi)
    m = structure_image(mi)
    fov_f = (np.array(f.GetSize())-1)*np.array(f.GetSpacing())*EXPECTED_EF
    fov_m = (np.array(m.GetSize())-1)*np.array(m.GetSpacing())
    bounds_shift = np.maximum(fov_f, fov_m)*[XY_SHIFT_FOV, XY_SHIFT_FOV, Z_SHIFT_FOV]
    shift_bounds = [(-float(v), float(v)) for v in bounds_shift]
    bounds4 = [EF_RANGE] + shift_bounds

    def p4(q):
        return np.r_[[q[0]]*3, q[1:]]

    def obj4(q):
        return registration_objective(f, m, p4(q))

    center4 = np.array([EXPECTED_EF, 0, 0, 0], float)
    de = differential_evolution(obj4, bounds4, maxiter=DE_ITERATIONS,
                                popsize=DE_POPSIZE, seed=SEED, polish=False)
    seeds4 = [center4, de.x]
    try:
        xy = xy_initialize(f, m)
        seeds4.append(np.array([xy[0], xy[1], xy[2], 0.0]))
        for z_shift in np.linspace(*shift_bounds[2], 11):
            seeds4.append(np.array([xy[0], xy[1], xy[2], z_shift]))
    except Exception as exc:
        print('XY initializer unavailable:', exc)
    coarse_best = min(seeds4, key=obj4)
    print('Coarse seed:', np.round(coarse_best, 3), 'objective', obj4(coarse_best))
    if obj4(coarse_best) >= 1.0:
        raise RuntimeError('No reliable coarse match. Inspect overlap and acquisition spacing.')

    # Preserve the original isotropic refinement, but accept only an improvement.
    trial = minimize(obj4, coarse_best, method='Powell', bounds=bounds4,
                     options={'maxiter':70,'ftol':0.001,'xtol':0.003})
    if np.isfinite(trial.fun) and trial.fun < obj4(coarse_best)-MIN_ACCEPTED_SCORE_GAIN:
        coarse_best = trial.x
    baseline = p4(coarse_best)
    def obj6(p):
        return registration_objective(f, m, p)
    best = baseline.copy()
    baseline_score = obj6(best)
    print('Baseline EF XYZ:', np.round(best[:3], 3), 'objective:', baseline_score)

    # Local bounds protect a good coarse registration from large jumps.
    moving_fov = (np.array(m.GetSize())-1)*np.array(m.GetSpacing())
    shift_radius = np.maximum(moving_fov*MAX_LOCAL_SHIFT_FRACTION, 1.0)
    shift_local = [(max(shift_bounds[i][0],best[3+i]-shift_radius[i]),
                    min(shift_bounds[i][1],best[3+i]+shift_radius[i])) for i in range(3)]
    ef_local = [(max(EF_RANGE[0],best[i]-MAX_LOCAL_EF_CHANGE),
                 min(EF_RANGE[1],best[i]+MAX_LOCAL_EF_CHANGE)) for i in range(3)]
    bounds6 = ef_local + shift_local

    # Stage A: refine XYZ translation without changing EF.
    def translation_obj(t):
        p = best.copy(); p[3:] = t
        return obj6(p)
    shift_opt = minimize(translation_obj, best[3:], method='Powell',
                         bounds=shift_local,
                         options={'maxiter':LOCAL_REFINEMENT_ITER,'xtol':0.02,'ftol':0.0008})
    trial_p = best.copy(); trial_p[3:] = shift_opt.x
    if obj6(trial_p) < obj6(best)-MIN_ACCEPTED_SCORE_GAIN:
        best = trial_p
        print('Accepted translation-only refinement:', np.round(best[3:], 3))
    else:
        print('Translation refinement rejected; keeping baseline shift')

    # Stage B: allow EFx/y/z to vary slightly, keeping shifts in the local region.
    # Try EFz seeds close to current solution, not a completely new global search.
    candidates = [best.copy()]
    for zstart in (best[2], max(ef_local[2][0],best[2]-0.20),
                   min(ef_local[2][1],best[2]+0.20)):
        p0 = best.copy(); p0[2] = zstart
        opt = minimize(obj6, p0, method='Powell', bounds=bounds6,
                       options={'maxiter':LOCAL_REFINEMENT_ITER,
                                'ftol':0.001,'xtol':0.008})
        if np.isfinite(opt.fun):
            candidates.append(opt.x)
    refined = min(candidates, key=obj6)
    if obj6(refined) < obj6(best)-MIN_ACCEPTED_SCORE_GAIN:
        best = refined
        print('Accepted local anisotropic refinement')
    else:
        print('Local EF refinement rejected; keeping better alignment')

    print('Final EF XYZ:', np.round(best[:3], 4))
    print('Final XYZ shift (um):', np.round(best[3:], 3))
    print('Final objective:', round(obj6(best), 5))
    print('Change from baseline objective:', round(baseline_score-obj6(best), 5))

    # EFz profile: for each EFz, re-optimize Z translation locally.
    # This avoids conflating poor fixed-Z-shift scores with EFz sensitivity.
    profile = []
    for efz in np.linspace(EF_RANGE[0], EF_RANGE[1], EFZ_PROFILE_POINTS):
        p = best.copy(); p[2] = float(efz)
        def z_obj(t):
            q = p.copy(); q[5] = float(np.atleast_1d(t)[0])
            return obj6(q)
        zfit = minimize(z_obj, [best[5]], method='Powell',
                        bounds=[shift_bounds[2]],
                        options={'maxiter':25,'xtol':0.08,'ftol':0.003})
        profile.append({'EFz_test':float(efz),
                        'objective':float(zfit.fun),
                        'best_Z_shift_um':float(zfit.x[0])})

    full_tfm = transform(fixed_full, moving_full, best)
    _, mask = warped_and_mask(fixed_full, moving_full, full_tfm)
    if mask.mean() < MIN_OVERLAP:
        raise RuntimeError(f'Final full-res overlap too low: {mask.mean():.1%}')
    return full_tfm, best, mask, profile


def fine_residual_translation(fixed_fit, moving_fit, p):
    """Refine only XYZ shift at higher resolution. Never modify expansion factors.

    The affine transform maps pre physical coordinates to post physical coordinates.
    Translation in p is measured in post physical micrometers.
    """
    f0 = downsample(fixed_fit, FINE_MAX_DIM)
    m0 = downsample(moving_fit, FINE_MAX_DIM)
    f = structure_image(f0)
    m = structure_image(m0)
    base = np.array(p, dtype=float).copy()

    # User-facing bounds expressed in PRE pixels, converted to moving physical shift.
    radii = np.array([
        FINE_MAX_SHIFT_PRE_XY_PIXELS * PRE_SPACING_XYZ_UM[0] * base[0],
        FINE_MAX_SHIFT_PRE_XY_PIXELS * PRE_SPACING_XYZ_UM[1] * base[1],
        FINE_MAX_SHIFT_PRE_Z_SLICES * PRE_SPACING_XYZ_UM[2] * base[2]
    ], dtype=float)
    bounds = [(-float(v),float(v)) for v in radii]
    def objective(delta):
        pp = base.copy()
        pp[3:6] += np.asarray(delta, dtype=float)
        return registration_objective(f,m,pp)
    initial = objective([0,0,0])
    if not np.isfinite(initial) or initial >= 1:
        print("Fine shift skipped: invalid initial overlap.")
        return base, {"fine_status":"SKIPPED", "fine_gain":0.0}

    # Two passes, lateral first then full XYZ, to limit Z/XY tradeoffs.
    lateral = minimize(lambda d: objective([d[0],d[1],0.0]), [0.0,0.0],
                       method="Powell",bounds=bounds[:2],
                       options={"maxiter":FINE_MAX_ITER,"xtol":0.01,"ftol":0.0002})
    seed=np.array([lateral.x[0],lateral.x[1],0.0],float)
    final = minimize(objective, seed,method="Powell",bounds=bounds,
                     options={"maxiter":FINE_MAX_ITER,"xtol":0.008,"ftol":0.0002})
    candidates=[np.zeros(3),seed,final.x]
    delta=min(candidates,key=objective)
    gain=float(initial-objective(delta))
    print("Fine residual shift in pre pixels (XYZ):",
          np.round(delta / (np.array(PRE_SPACING_XYZ_UM)*base[:3]),3),
          "score gain:",round(gain,5))
    if gain < FINE_MIN_GAIN:
        print("Fine residual shift rejected; preserving previous solution.")
        return base, {"fine_status":"REJECTED", "fine_gain":gain}
    updated=base.copy()
    updated[3:6]+=delta
    return updated,{"fine_status":"ACCEPTED","fine_gain":gain,
                    "fine_shift_x_um":float(delta[0]),
                    "fine_shift_y_um":float(delta[1]),
                    "fine_shift_z_um":float(delta[2])}

def refine_rotation_and_shift(fixed_fit, moving_fit, p):
    """Progressive small-to-large 3D rotation, retaining the best credible stage.

    EFs are held fixed. Each stage optimizes XYZ shifts and XYZ rotations.
    A larger-angle stage is accepted only for a meaningful score improvement
    after a soft rotation penalty; otherwise stop expanding the search.
    """
    base = np.r_[np.asarray(p[:6], float), [0., 0., 0.]]
    f = structure_image(downsample(fixed_fit, ROTATION_COARSE_MAX_DIM))
    m = structure_image(downsample(moving_fit, ROTATION_COARSE_MAX_DIM))
    ff = structure_image(downsample(fixed_fit, ROTATION_FINE_MAX_DIM))
    mm = structure_image(downsample(moving_fit, ROTATION_FINE_MAX_DIM))
    moving_fov = (np.asarray(m.GetSize())-1)*np.asarray(m.GetSpacing())
    pre_fov = (np.asarray(f.GetSize())-1)*np.asarray(f.GetSpacing())*base[:3]
    xy_radius = np.maximum(moving_fov[:2]*0.12, 2.0)
    z_radius = max(moving_fov[2], pre_fov[2], 2.0)
    shift_bounds = [(-float(xy_radius[0]), float(xy_radius[0])),
                    (-float(xy_radius[1]), float(xy_radius[1])),
                    (-float(z_radius), float(z_radius))]

    def candidate(q):
        pp = base.copy()
        pp[3:6] += np.asarray(q[:3], float)
        pp[6:9] = np.asarray(q[3:6], float)
        return pp

    def score(q, fixed, moving):
        image_score = registration_objective(fixed, moving, candidate(q))
        if not np.isfinite(image_score) or image_score >= 1.0:
            return 2.0
        angles = np.rad2deg(q[3:6])
        # Modest preference for small angles; cannot substitute for landmark QC.
        penalty = PROGRESSIVE_ROTATION_PENALTY * np.sum((angles / 10.0)**2)
        if ROTATION_QC_ON_FINE and fixed is ff:
            ww, vv = warped_and_mask(fixed, moving, transform(fixed, moving, candidate(q)))
            loc = spatial_consistency(sitk.GetArrayViewFromImage(fixed), ww, vv)
            if loc["n_blocks"] < LOCAL_MIN_BLOCKS or loc["pass_fraction"] < 0.45:
                return 2.0
        return float(image_score + penalty)

    def coarse(q):
        return score(q, f, m)

    def fine(q):
        return score(q, ff, mm)

    best = np.zeros(6, float)
    best_score = fine(best)
    history = []
    # Each stage starts with the preceding solution and several nearby seeds.
    # Bounds expand around ZERO, not around the previous solution.
    for stage, (tilt_deg, z_deg) in enumerate(PROGRESSIVE_ROTATION_STAGES, 1):
        limits = [tilt_deg, tilt_deg, z_deg]
        bounds = shift_bounds + [(-np.deg2rad(v), np.deg2rad(v)) for v in limits]
        seeds = [best.copy(), np.zeros(6)]
        # Small perturbations around the current accepted orientation.
        for axis in range(3):
            for direction in (-1, 1):
                q = best.copy()
                q[3+axis] = np.clip(q[3+axis] + direction*np.deg2rad(
                    PROGRESSIVE_SEED_STEP_DEG), *bounds[3+axis])
                seeds.append(q)
        # Re-search Z shift without assuming matching axial positions.
        for dz in np.linspace(-z_radius, z_radius, PROGRESSIVE_Z_SEEDS):
            q = best.copy()
            q[2] = dz
            seeds.append(q)
        # Score seeds coarsely, but ALWAYS keep previous accepted solution.
        seeds = sorted(seeds, key=coarse)[:PROGRESSIVE_SEEDS_TO_REFINE]
        candidates = [best.copy()]
        for seed in seeds:
            opt = minimize(coarse, seed, method='Powell', bounds=bounds,
                           options={'maxiter':PROGRESSIVE_MAX_ITER,
                                    'xtol':0.012, 'ftol':0.0007})
            if np.isfinite(opt.fun):
                candidates.append(np.asarray(opt.x, float))
        # Compare candidate stages at SAME fine resolution and scoring.
        candidates.sort(key=fine)
        coarse_winner = candidates[0]
        fine_bounds = []
        for i, (lo, hi) in enumerate(bounds):
            radius = max(1.5, 0.05*moving_fov[i]) if i < 3 else np.deg2rad(3.0)
            fine_bounds.append((max(lo, coarse_winner[i]-radius),
                                min(hi, coarse_winner[i]+radius)))
        opt = minimize(fine, coarse_winner, method='Powell', bounds=fine_bounds,
                       options={'maxiter':PROGRESSIVE_MAX_ITER,
                                'xtol':0.004, 'ftol':0.0003})
        challenger = (np.asarray(opt.x, float) if np.isfinite(opt.fun)
                      and fine(opt.x) < fine(coarse_winner) else coarse_winner)
        challenger_score = fine(challenger)
        gain = best_score - challenger_score
        accepted = gain >= (PROGRESSIVE_FIRST_MIN_GAIN if stage == 1
                            else PROGRESSIVE_NEXT_MIN_GAIN)
        if accepted:
            best, best_score = challenger.copy(), challenger_score
        record = {'stage':stage, 'max_tilt_deg':tilt_deg,
                  'max_z_rotation_deg':z_deg,
                  'candidate_score':float(challenger_score),
                  'accepted_score':float(best_score),
                  'gain':float(gain), 'accepted':bool(accepted),
                  'rx_deg':float(np.rad2deg(challenger[3])),
                  'ry_deg':float(np.rad2deg(challenger[4])),
                  'rz_deg':float(np.rad2deg(challenger[5]))}
        history.append(record)
        print('Rotation stage', stage, 'limits (tilt/Z):', tilt_deg, z_deg,
              'candidate:', np.round(np.rad2deg(challenger[3:]), 2),
              'gain:', round(gain, 5), 'accepted:', accepted)
        # Don't widen further if an expanded stage cannot justify itself.
        if stage > 1 and not accepted and PROGRESSIVE_STOP_ON_NO_GAIN:
            break

    initial_score = fine(np.zeros(6))
    total_gain = float(initial_score-best_score)
    info = {'rotation_status':'ACCEPTED' if total_gain >= PROGRESSIVE_FIRST_MIN_GAIN
            else 'REJECTED',
            'rotation_gain':total_gain,
            'rotation_x_deg':float(np.rad2deg(best[3])),
            'rotation_y_deg':float(np.rad2deg(best[4])),
            'rotation_z_deg':float(np.rad2deg(best[5])),
            'rotation_shift_x_um':float(best[0]),
            'rotation_shift_y_um':float(best[1]),
            'rotation_shift_z_um':float(best[2]),
            'rotation_stage_history':history}
    if info['rotation_status'] == 'REJECTED':
        return base, info
    return candidate(best), info


def metrics(a, b, mask):
    x, y = a[mask], b[mask]
    if len(x) < 100:
        return {"pearson": np.nan, "dice80": np.nan}
    xfg = x > np.percentile(x, 80)
    yfg = y > np.percentile(y, 80)
    denom = xfg.sum()+yfg.sum()
    return {"pearson": pearson(x, y),
            "dice80": float(2*np.logical_and(xfg, yfg).sum()/denom) if denom else np.nan}

# DISPLAY SETTINGS (visualization only; does NOT alter registration/metrics)
OVERLAY_PRE_COLOR = (1.0, 0.0, 0.85)   # bright magenta: pre-expansion
OVERLAY_POST_COLOR = (0.0, 1.0, 0.15)  # bright green: post-expansion
OVERLAY_PERCENTILE_LOW = 1.0
OVERLAY_PERCENTILE_HIGH = 99.7
OVERLAY_GAMMA = 0.60                  # <1 brightens dim tissue structures
OVERLAY_GAIN = 1.25
OVERLAY_BACKGROUND_CUTOFF = 0.015


def _display_channel(a, mask):
    """Robust, independent DISPLAY scaling; raw input remains unchanged."""
    a = np.asarray(a, dtype=np.float32)
    valid = np.asarray(mask, dtype=bool) & np.isfinite(a)
    values = a[valid]
    if values.size < 10:
        return np.zeros_like(a, dtype=np.float32)
    low, high = np.percentile(values, [OVERLAY_PERCENTILE_LOW, OVERLAY_PERCENTILE_HIGH])
    if high <= low + 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    out = np.clip((a - low) / (high - low), 0, 1)
    out = np.clip(OVERLAY_GAIN * out ** OVERLAY_GAMMA, 0, 1)
    out[out < OVERLAY_BACKGROUND_CUTOFF] = 0
    out[~valid] = 0
    return out


def _green_magenta_rgb(a, b, mask):
    """Bright magenta/green additive overlay; overlap appears near white."""
    av = _display_channel(a, mask)
    bv = _display_channel(b, mask)
    pre_rgb = np.asarray(OVERLAY_PRE_COLOR, dtype=np.float32)
    post_rgb = np.asarray(OVERLAY_POST_COLOR, dtype=np.float32)
    rgb = av[..., None] * pre_rgb + bv[..., None] * post_rgb
    return np.clip(rgb, 0, 1).astype(np.float32)


def save_rgb_overlays(pre, aligned, mask, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ch in range(2):
        rgb = (_green_magenta_rgb(pre[ch], aligned[ch], mask) * 255).astype(np.uint8)
        tifffile.imwrite(
            str(folder / f"channel_{ch+1}_PRE_magenta_POST_green_3D.tif"),
            rgb, photometric="rgb", imagej=True, bigtiff=True,
            metadata={"axes": "ZYXS", "spacing": PRE_SPACING_XYZ_UM[2], "unit": "um"},
            resolution=(1/PRE_SPACING_XYZ_UM[0], 1/PRE_SPACING_XYZ_UM[1]))

    # Select a focused XY slice within a well-covered depth region.
    zcov = mask.mean(axis=(1, 2))
    candidates = np.where(zcov >= max(0.15, 0.5 * zcov.max()))[0]
    if candidates.size:
        lo, hi = np.percentile(candidates, [10, 90])
        candidates = candidates[(candidates >= lo) & (candidates <= hi)]
    if candidates.size:
        a, b = pre[0], aligned[0]
        def focus_plane(k):
            plane = (a[k] + b[k]) * mask[k]
            return float(np.var(np.diff(plane, axis=0)) +
                         np.var(np.diff(plane, axis=1)))
        z = int(max(candidates, key=focus_plane))
    else:
        z = int(mask.sum((1, 2)).argmax())
    y = int(mask.sum((0, 2)).argmax())
    x = int(mask.sum((0, 1)).argmax())

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5), facecolor='black')
    for ch in range(2):
        for j, (a, b, v, label) in enumerate([
            (pre[ch, z], aligned[ch, z], mask[z], "XY"),
            (pre[ch, :, y, :], aligned[ch, :, y, :], mask[:, y, :], "XZ"),
            (pre[ch, :, :, x], aligned[ch, :, :, x], mask[:, :, x], "YZ")]):
            rgb = _green_magenta_rgb(a, b, v)
            aspect = 1.0 if j == 0 else PRE_SPACING_XYZ_UM[2] / PRE_SPACING_XYZ_UM[1 if j == 1 else 0]
            axs[ch, j].imshow(rgb, origin="lower", aspect=aspect, interpolation="nearest")
            axs[ch, j].set_title(f"Channel {ch+1} | {label}", color="white", fontsize=13)
            axs[ch, j].set_facecolor('black')
            axs[ch, j].axis("off")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=OVERLAY_PRE_COLOR, label='Pre-expansion (magenta)'),
                        Patch(facecolor=OVERLAY_POST_COLOR, label='Registered post-expansion (green)')],
               loc='lower center', ncol=2, frameon=False, labelcolor='white', fontsize=11)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save_plot(fig, folder / "orthogonal_overlay.png", dpi=200, facecolor='black')
    plt.close(fig)

def find_pairs():
    pre = {p.stem[:-len(PRE_SUFFIX)]: p for p in Path(PRE_FOLDER).iterdir()
           if p.suffix.lower() in (".tif", ".tiff") and p.stem.endswith(PRE_SUFFIX)}
    post = {p.stem[:-len(POST_SUFFIX)]: p for p in Path(POST_FOLDER).iterdir()
            if p.suffix.lower() in (".tif", ".tiff") and p.stem.endswith(POST_SUFFIX)}
    return [(k, pre[k], post[k]) for k in sorted(pre.keys() & post.keys())]

def validation_block_map(fixed, moving, p, folder):
    """3D local NCC across a fixed spatial grid; missing/empty blocks stay NaN."""
    f = downsample(fixed, VALIDATION_MAX_DIM)
    m = downsample(moving, VALIDATION_MAX_DIM)
    w, valid = warped_and_mask(f, m, transform(f, m, p))
    a = sitk.GetArrayViewFromImage(f)
    nz, ny, nx = VALIDATION_GRID_ZYX
    out = np.full((nz, ny, nx), np.nan, np.float32)
    records = []
    edges = [np.linspace(0, d, n+1, dtype=int) for d,n in zip(a.shape, (nz,ny,nx))]
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                sl = tuple(slice(edges[k][j],edges[k][j+1]) for k,j in enumerate((iz,iy,ix)))
                aa, bb, vv = a[sl], w[sl], valid[sl]
                active = vv & ((aa > .08) | (bb > .08))
                r = pearson(aa[active], bb[active]) if active.sum() >= VALIDATION_MIN_ACTIVE else np.nan
                out[iz,iy,ix] = r
                records.append(dict(z_block=iz,y_block=iy,x_block=ix,n_active=int(active.sum()),
                                    valid_fraction=float(vv.mean()),local_NCC=float(r)))
    pd.DataFrame(records).to_csv(folder/'local_NCC_blocks.csv',index=False)
    fig, axs = plt.subplots(1,nz,figsize=(4*nz,4),squeeze=False)
    for iz,ax in enumerate(axs[0]):
        im=ax.imshow(out[iz],vmin=-1,vmax=1,cmap='coolwarm',origin='lower')
        ax.set_title(f'Z block {iz+1}');ax.set_xlabel('X block');ax.set_ylabel('Y block')
        for iy in range(ny):
            for ix in range(nx):
                v=out[iz,iy,ix]
                ax.text(ix,iy,'NA' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.7,label='Local NCC')
    save_plot(fig, folder/'local_NCC_heatmap.png',dpi=180,bbox_inches='tight');plt.close(fig)
    good=out[np.isfinite(out)]
    return dict(validation_local_n=int(good.size),validation_local_median=float(np.median(good)) if good.size else np.nan,
                validation_local_p10=float(np.percentile(good,10)) if good.size else np.nan)


_LANDMARK_WORKBOOK_CACHE = None

def _parse_landmark_channel(value, sample, landmark, column):
    """Return 0-based channel index; Excel accepts C1/C2, Ch1/Ch2, 1/2."""
    import re
    if pd.isna(value) or str(value).strip() == '':
        raise ValueError(f'{sample}/{landmark}: missing {column}')
    v = str(value).strip().lower()
    v = re.sub(r'^(?:channel|ch|c)\s*[-_ ]*', '', v)
    try:
        f = float(v)
    except ValueError:
        raise ValueError(f'{sample}/{landmark}: invalid {column}={value!r}; use C1/C2 or 1/2')
    if not f.is_integer() or int(f) not in (1, 2):
        raise ValueError(f'{sample}/{landmark}: {column}={value!r} outside two-channel image')
    return int(f) - 1


def load_sample_landmarks(sample):
    """Read per-sample corresponding landmarks from a single Excel worksheet.

    Each landmark has its own pre/post channel provenance.  Channel labels do
    not change XYZ geometry; all channels must be spatially coregistered.
    """
    global _LANDMARK_WORKBOOK_CACHE
    path = Path(LANDMARK_EXCEL) if LANDMARK_EXCEL else None
    if path is None or not path.is_file():
        return None
    if _LANDMARK_WORKBOOK_CACHE is None:
        data = pd.read_excel(path, sheet_name='Landmarks', engine='openpyxl')
        data.columns = [str(c).strip().lower() for c in data.columns]
        required = ['sample_id', 'landmark_id', 'pre_x', 'pre_y', 'pre_z',
                    'post_x', 'post_y', 'post_z']
        missing = [c for c in required if c not in data.columns]
        if missing:
            raise ValueError(f'{path}: missing columns {missing}')
        # Backwards compatible with V24: missing channel columns mean C1 for both.
        for col in ('pre_channel', 'post_channel'):
            if col not in data.columns:
                print(f'WARNING: {col} missing from Excel; assuming C1 for all landmarks.')
                data[col] = 'C1'
        data = data.dropna(subset=['sample_id','landmark_id']).copy()
        data['sample_id'] = data['sample_id'].astype(str).str.strip()
        data['landmark_id'] = data['landmark_id'].astype(str).str.strip()
        data = data.dropna(subset=required[2:]).copy()
        for col in required[2:]:
            data[col] = pd.to_numeric(data[col], errors='raise')
        # Convert manually selected Fiji coordinates to zero-based XYZ voxel indices.
        # Keep the source Excel workbook unchanged; all downstream code uses voxel indices.
        if LANDMARK_XY_UNITS == "um":
            for prefix, spacing in (("pre", PRE_SPACING_XYZ_UM), ("post", POST_SPACING_XYZ_UM)):
                data[f"{prefix}_x"] /= float(spacing[0])
                data[f"{prefix}_y"] /= float(spacing[1])
        elif LANDMARK_XY_UNITS != "pixel":
            raise ValueError("LANDMARK_XY_UNITS must be 'um' or 'pixel'")
        if LANDMARK_Z_BASE not in (0, 1):
            raise ValueError("LANDMARK_Z_BASE must be 0 or 1")
        for prefix in ("pre", "post"):
            data[f"{prefix}_z"] -= LANDMARK_Z_BASE
        if data.duplicated(['sample_id', 'landmark_id']).any():
            raise ValueError('Duplicate Sample_ID + Landmark_ID rows in landmark workbook')
        for col in ('pre_channel','post_channel'):
            data[col+'_index'] = [
                _parse_landmark_channel(row[col], row['sample_id'], row['landmark_id'], col)
                for _, row in data.iterrows()
            ]
            data[col] = data[col+'_index'].map(lambda i: f'C{i+1}')
        _LANDMARK_WORKBOOK_CACHE = data
    df = _LANDMARK_WORKBOOK_CACHE
    match = df.loc[df.sample_id == str(sample).strip()].copy()
    if match.empty:
        print(f'No landmarks in Excel for {sample!r}. Available IDs:',
              sorted(df.sample_id.unique().tolist()))
        return None
    return match.reset_index(drop=True)


def _channel_landmark_summary(df):
    """Document which channels were used, without assuming cross-channel colocalization."""
    pair_counts = df.groupby(['pre_channel','post_channel']).size()
    return {
        'landmark_pre_C1_n': int((df.pre_channel == 'C1').sum()),
        'landmark_pre_C2_n': int((df.pre_channel == 'C2').sum()),
        'landmark_post_C1_n': int((df.post_channel == 'C1').sum()),
        'landmark_post_C2_n': int((df.post_channel == 'C2').sum()),
        'landmark_cross_channel_n': int((df.pre_channel != df.post_channel).sum()),
        'landmark_channel_pairs': '; '.join(
            f'{a}->{b}:{n}' for (a,b),n in pair_counts.items()),
    }


def landmark_tre(*args, **kwargs):
    """Legacy unused entry point; TRE is calculated in landmark_distance_preservation."""
    raise NotImplementedError('Use landmark_distance_preservation for Excel-based TRE')


def isotropic_model_comparison(fixed,moving,p,folder):
    """Compare constrained isotropic scale vs anisotropic scale on a COMMON valid mask.

    This is descriptive, not a formal statistical model-selection test. It does not
    establish isotropy and is not independent of optimization data.
    """
    if not ENABLE_ISOTROPIC_COMPARISON:
        return {}
    f=structure_image(downsample(fixed,VALIDATION_MAX_DIM))
    m=structure_image(downsample(moving,VALIDATION_MAX_DIM))
    anis=np.asarray(p,float).copy()
    iso=anis.copy();iso[:3]=float(np.mean(anis[:3]))
    def iso_obj(q):
        trial=iso.copy();trial[:3]=q[0];trial[3:6]=q[1:4]
        return registration_objective(f,m,trial)
    q0=np.r_[iso[0],iso[3:6]]
    shift_radius=np.maximum(np.asarray(m.GetSize())*np.asarray(m.GetSpacing())*.12,1.0)
    bounds=[EF_RANGE]+[(float(q0[i+1]-shift_radius[i]),float(q0[i+1]+shift_radius[i])) for i in range(3)]
    fit_iso=minimize(iso_obj,q0,method='Powell',bounds=bounds,
                     options={'maxiter':65,'ftol':.001,'xtol':.01})
    if np.isfinite(fit_iso.fun) and fit_iso.fun<iso_obj(q0):
        iso[:3]=fit_iso.x[0];iso[3:6]=fit_iso.x[1:4]
    wa,ma=warped_and_mask(f,m,transform(f,m,anis))
    wi,mi=warped_and_mask(f,m,transform(f,m,iso))
    a=sitk.GetArrayViewFromImage(f)
    common=ma & mi & ((a>.08)|(wa>.08)|(wi>.08))
    n=int(common.sum())
    ra=pearson(a[common],wa[common]) if n>=100 else np.nan
    ri=pearson(a[common],wi[common]) if n>=100 else np.nan
    result=dict(comparison_common_voxels=n,anisotropic_common_NCC=float(ra),
                isotropic_common_NCC=float(ri),delta_NCC_aniso_minus_iso=float(ra-ri),
                isotropic_EF=float(iso[0]))
    (folder/'isotropic_vs_anisotropic.json').write_text(json.dumps(result,indent=2))
    return result



def residual_deformation_analysis(field, mask, folder):
    """Residual B-spline stretch in pre-space, NOT total expansion stretch.

    TransformToDisplacementField yields displacement in physical XYZ units.
    F = I + du/dx, SVD(F) gives local stretch ratios. Evaluate only the
    eroded acquired support, so derivatives at truncated edges are excluded.
    """
    from scipy.ndimage import binary_erosion
    u = np.asarray(sitk.GetArrayFromImage(field), dtype=np.float64)
    spacing_xyz = np.asarray(field.GetSpacing(), float)
    valid = binary_erosion(mask.astype(bool), iterations=2)
    if valid.sum() < 100:
        return {'stretch_status':'INSUFFICIENT_VALID_VOXELS'}
    # np array is Z,Y,X; gradient derivatives are physical Z,Y,X.
    # J[row=output XYZ, col=input XYZ].
    F = np.zeros(u.shape[:3]+(3,3), dtype=np.float64)
    for i in range(3):
        dz,dy,dx = np.gradient(u[...,i], spacing_xyz[2],spacing_xyz[1],spacing_xyz[0], edge_order=1)
        F[...,i,0]=dx;F[...,i,1]=dy;F[...,i,2]=dz
        F[...,i,i]+=1.0
    # Calculate SVD only on valid voxels to limit memory use.
    sv=np.linalg.svd(F[valid], compute_uv=False)
    sv=np.sort(sv,axis=1)
    ratio=sv[:,2]/np.maximum(sv[:,0],1e-9)
    anis=100*(sv[:,2]-sv[:,0])/np.maximum(sv.mean(axis=1),1e-9)
    maxdev=100*np.max(np.abs(sv-1),axis=1)
    det=np.linalg.det(F[valid])
    mag=np.linalg.norm(u[valid],axis=-1)
    # Slice summary and compact histograms, rather than huge voxel CSV.
    fig,axs=plt.subplots(1,3,figsize=(13,3.6))
    for ax,v,title,xlabel in zip(axs,[mag,maxdev,anis],
          ['Residual displacement','Largest local stretch deviation','Local directional anisotropy'],
          ['um','% from 1','%']):
        vv=v[np.isfinite(v)]
        ax.hist(vv,bins=45);ax.set_title(title);ax.set_xlabel(xlabel);ax.set_ylabel('Voxels')
    fig.tight_layout();save_plot(fig, folder/'residual_deformation_histograms.png',dpi=170);plt.close(fig)
    z=valid.shape[0]//2
    # Reconstruct scalar maps only for a representative XY plane.
    fz=F[z]
    svz=np.linalg.svd(fz,compute_uv=False)
    aniz=100*(svz[...,0]-svz[...,-1])/np.maximum(svz.mean(axis=-1),1e-9)
    dispz=np.linalg.norm(u[z],axis=-1)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,im,title in [(axs[0],dispz,'Residual displacement (um)'),(axs[1],aniz,'Residual anisotropy (%)')]:
        im=np.where(mask[z],im,np.nan)
        artist=ax.imshow(im,cmap='viridis');ax.set_title(title);ax.axis('off');fig.colorbar(artist,ax=ax)
    fig.tight_layout();save_plot(fig, folder/'residual_deformation_maps_XY.png',dpi=170);plt.close(fig)
    return {'stretch_status':'COMPUTED', 'stretch_voxels':int(valid.sum()),
      'residual_displacement_median_um':float(np.median(mag)),
      'residual_displacement_p95_um':float(np.percentile(mag,95)),
      'residual_stretch_smin_median':float(np.median(sv[:,0])),
      'residual_stretch_smid_median':float(np.median(sv[:,1])),
      'residual_stretch_smax_median':float(np.median(sv[:,2])),
      'residual_stretch_max_abs_pct_median':float(np.median(maxdev)),
      'residual_stretch_max_abs_pct_p95':float(np.percentile(maxdev,95)),
      'residual_anisotropy_pct_median':float(np.median(anis)),
      'residual_anisotropy_pct_p95':float(np.percentile(anis,95)),
      'residual_jacobian_negative_fraction':float(np.mean(det<=0))}


def validate_landmark_bounds(sample, fixed, moving, folder):
    """Check each Excel row against original pre/post image XYZ dimensions.

    Never abort a valid image registration because manual landmark entries are bad.
    Coordinates are converted from Fiji X/Y micrometers and one-based Z into zero-based XYZ voxel indices.
    """
    df = load_sample_landmarks(sample)
    if df is None:
        return {'landmark_input_status': 'NO_EXCEL_ROWS', 'landmark_invalid_n': 0}
    records = []
    for _, rec in df.iterrows():
        issues = []
        for prefix, img in [('pre', fixed), ('post', moving)]:
            xyz = np.array([rec[f'{prefix}_{axis}'] for axis in 'xyz'], float)
            bounds = np.asarray(img.GetSize(), float)
            for axis, val, limit in zip('XYZ', xyz, bounds):
                if not np.isfinite(val) or val < 0 or val >= limit:
                    issues.append(f'{prefix.upper()}_{axis}={val:g} outside [0,{int(limit)-1}]')
        records.append({'Sample_ID':sample, 'Landmark_ID':rec['landmark_id'],
                        'Pre_Channel':rec['pre_channel'], 'Post_Channel':rec['post_channel'],
                        'Pre_X':rec['pre_x'], 'Pre_Y':rec['pre_y'], 'Pre_Z':rec['pre_z'],
                        'Post_X':rec['post_x'], 'Post_Y':rec['post_y'], 'Post_Z':rec['post_z'],
                        'valid':not issues, 'issue':'; '.join(issues)})
    report = pd.DataFrame(records)
    report.to_csv(folder / 'landmark_coordinate_validation.csv', index=False)
    invalid = report.loc[~report.valid]
    if len(invalid):
        print(f'WARNING {sample}: {len(invalid)} invalid landmark rows; see landmark_coordinate_validation.csv')
    return {'landmark_input_status': 'VALID' if invalid.empty else 'INVALID_COORDINATES',
            'landmark_invalid_n':int(len(invalid)), 'landmark_input_n':int(len(report))}


def landmark_distance_preservation(sample, fixed, moving, p, folder):
    """Independent matched landmarks, physical distances and affine registration TRE.

    Excel coordinates are converted to ZERO-BASED XYZ voxel indices in ORIGINAL volumes.
    Landmark matches MUST be manually identified without using the registration
    being validated. Pairwise distance preservation uses ONE isotropic scale,
    not the fitted anisotropic affine matrix, to avoid hiding distortion.
    """
    df = load_sample_landmarks(sample)
    if df is None:
        return {'landmark_status': 'NO_EXCEL_ROWS'}
    cols = [f'{prefix}_{axis}' for prefix in ('pre', 'post') for axis in 'xyz']
    if len(df) < 3:
        return {'landmark_status': 'TOO_FEW', 'landmark_n': len(df)}
    pre_idx = df[['pre_x','pre_y','pre_z']].to_numpy(dtype=float)
    post_idx = df[['post_x','post_y','post_z']].to_numpy(dtype=float)
    for label, arr, img in [('pre',pre_idx,fixed),('post',post_idx,moving)]:
        sizes = np.array(img.GetSize(),dtype=float)
        if np.any(arr < 0) or np.any(arr >= sizes[None,:]):
            raise ValueError(f'{label} landmark coordinates outside original image XYZ bounds {sizes}')
    pre_xyz = np.array([fixed.TransformContinuousIndexToPhysicalPoint(tuple(x)) for x in pre_idx])
    post_xyz = np.array([moving.TransformContinuousIndexToPhysicalPoint(tuple(x)) for x in post_idx])
    from scipy.spatial.distance import pdist
    dpre = pdist(pre_xyz)
    dpost = pdist(post_xyz)
    ij = np.triu_indices(len(df),1)
    valid = (dpre >= LANDMARK_MIN_SEPARATION_UM) & (dpost > 0) & np.isfinite(dpre) & np.isfinite(dpost)
    selected = np.flatnonzero(valid)
    if len(selected) > LANDMARK_MAX_PAIRS:
        selected = np.sort(np.random.default_rng(SEED).choice(selected, LANDMARK_MAX_PAIRS, replace=False))
    if len(selected) == 0:
        return {'landmark_status':'NO_VALID_PAIRS', 'landmark_n':len(df)}
    # Independent scale can be specified by a gel/physical measurement.
    # Otherwise the script reports the fitted ISOTROPIC scale explicitly as a
    # registration-derived reference, NOT independent evidence of isotropy.
    scale = float(LANDMARK_REFERENCE_EF) if LANDMARK_REFERENCE_EF is not None else float(np.mean(p[:3]))
    if scale <= 0:
        raise ValueError('LANDMARK_REFERENCE_EF must be positive')
    pre_d, post_d = dpre[selected], dpost[selected]
    post_corrected = post_d / scale
    signed = 100 * (post_corrected / pre_d - 1)
    abs_err = np.abs(signed)
    ratio = post_d / pre_d
    pairs = pd.DataFrame({
        'landmark_i':df.landmark_id.to_numpy()[ij[0][selected]],
        'landmark_j':df.landmark_id.to_numpy()[ij[1][selected]],
        'pre_channel_i':df.pre_channel.to_numpy()[ij[0][selected]],
        'pre_channel_j':df.pre_channel.to_numpy()[ij[1][selected]],
        'post_channel_i':df.post_channel.to_numpy()[ij[0][selected]],
        'post_channel_j':df.post_channel.to_numpy()[ij[1][selected]],
        'pre_distance_um':pre_d, 'post_distance_um':post_d,
        'post_distance_corrected_um':post_corrected,
        'pair_expansion_ratio':ratio,
        'signed_distance_change_pct':signed,
        'absolute_distance_change_pct':abs_err})
    pairs.to_csv(folder/'landmark_pair_distances.csv',index=False)
    tfm = transform(fixed,moving,p)
    inverse = tfm.GetInverse()
    aligned_xyz = np.array([inverse.TransformPoint(tuple(x)) for x in post_xyz])
    residual = aligned_xyz - pre_xyz
    tre = np.linalg.norm(residual,axis=1)
    per_point = df.reset_index(drop=True).copy()
    for i,axis in enumerate('xyz'):
        per_point[f'TRE_{axis}_um'] = residual[:,i]
    per_point['TRE_3D_um'] = tre
    per_point.to_csv(folder/'landmark_correspondence_TRE.csv',index=False)
    (folder/'landmark_channel_usage.json').write_text(json.dumps(_channel_landmark_summary(df),indent=2))
    fig, axes = plt.subplots(1,3,figsize=(15,4.2))
    axes[0].scatter(pre_d,post_corrected,s=14,alpha=.55,color='#9b22a4')
    mx=max(float(np.max(pre_d)),float(np.max(post_corrected)))
    axes[0].plot([0,mx],[0,mx],'k--',lw=1)
    axes[0].set(xlabel='Pre landmark distance (µm)',ylabel='Post distance / reference EF (µm)',title='Landmark distance preservation')
    axes[1].hist(abs_err,bins=min(30,max(5,int(np.sqrt(len(abs_err))))),color='#169e50',alpha=.85)
    axes[1].set(xlabel='Absolute distance change (%)',ylabel='Landmark pairs',title='Distance distortion')
    channel_colors = {'C1':'#D000C8','C2':'#00A84B'}
    for ch in ('C1','C2'):
        subset = df.pre_channel.eq(ch).to_numpy()
        if subset.any():
            axes[2].scatter(np.flatnonzero(subset)+1,tre[subset],s=30,color=channel_colors[ch],label=f'Pre {ch}')
    axes[2].axhline(np.median(tre),ls='--',color='#169e50',label=f'Median {np.median(tre):.2f} µm')
    axes[2].set(xlabel='Landmark ID',ylabel='3D TRE (µm)',title='Independent affine landmark error')
    axes[2].legend(fontsize=8)
    fig.suptitle(f'{sample} | reference EF={scale:.3f} ({"independent" if LANDMARK_REFERENCE_EF is not None else "affine-derived"})',fontsize=11)
    fig.tight_layout();save_plot(fig,folder/'landmark_structural_preservation.png',dpi=180);plt.close(fig)
    return {
      'landmark_status':'COMPUTED','landmark_n':int(len(df)),
      **_channel_landmark_summary(df),
      'landmark_pair_n':int(len(selected)),
      'landmark_reference_EF':scale,
      'landmark_reference_source':'independent' if LANDMARK_REFERENCE_EF is not None else 'affine_derived',
      'landmark_distance_abs_median_pct':float(np.median(abs_err)),
      'landmark_distance_abs_p95_pct':float(np.percentile(abs_err,95)),
      'landmark_distance_signed_median_pct':float(np.median(signed)),
      'landmark_pair_EF_median':float(np.median(ratio)),
      'landmark_TRE_3D_median_um':float(np.median(tre)),
      'landmark_TRE_3D_p95_um':float(np.percentile(tre,95))}


def reviewer_multiscale_landmarks(sample, fixed, moving, p, folder):
    """Independent landmark-pair strain and RMS error vs physical length scale.

    Pair distances and directions are computed from ORIGINAL matched landmark coordinates.
    This analysis does NOT apply a non-rigid warp to the landmarks; doing so would
    artificially reduce the very distortion being measured. Pair-level results are
    descriptive, and sample (not pair) is the reporting unit; samples may share a gel.
    """
    df = load_sample_landmarks(sample)
    if df is None:
        return {'multiscale_status':'NO_EXCEL_ROWS'}, pd.DataFrame()
    if len(df) < 3:
        return {'multiscale_status':'NEED_AT_LEAST_3_POINTS'}, pd.DataFrame()
    a = df[[f'pre_{k}' for k in 'xyz']].to_numpy(float)
    b = df[[f'post_{k}' for k in 'xyz']].to_numpy(float)
    for name, arr, im in [('pre',a,fixed),('post',b,moving)]:
        if np.any(arr < 0) or np.any(arr >= np.asarray(im.GetSize())[None,:]):
            raise ValueError(f'{sample}: {name} landmark outside original volume')
    a = np.asarray([fixed.TransformContinuousIndexToPhysicalPoint(tuple(v)) for v in a])
    b = np.asarray([moving.TransformContinuousIndexToPhysicalPoint(tuple(v)) for v in b])
    gel_id = str(sample)  # internal grouping only; NOT a verified gel ID
    animal_id = ''
    measured = np.nan  # no independent expansion factor supplied
    scale = float(measured) if np.isfinite(measured) and measured > 0 else float(np.mean(p[:3]))
    source = 'affine_derived_NOT_independent'
    ii,jj = np.triu_indices(len(a),1)
    da = a[jj]-a[ii]; db = b[jj]-b[ii]
    la = np.linalg.norm(da,axis=1); lb = np.linalg.norm(db,axis=1)
    keep = (la >= LANDMARK_MIN_SEPARATION_UM) & np.isfinite(la) & np.isfinite(lb)
    ii,jj,da,db,la,lb = (v[keep] for v in (ii,jj,da,db,la,lb))
    if len(la)==0: return {'multiscale_status':'NO_VALID_PAIRS'},pd.DataFrame()
    if len(la)>LANDMARK_MAX_PAIRS:
        ix=np.sort(np.random.default_rng(SEED).choice(len(la),LANDMARK_MAX_PAIRS,replace=False))
        ii,jj,da,db,la,lb=(v[ix] for v in (ii,jj,da,db,la,lb))
    delta=lb/scale-la
    pct=100*delta/la
    # Predominant direction of the original landmark pair, not an inferred image axis.
    axis_fraction=np.abs(da)/la[:,None]
    major=np.argmax(axis_fraction,axis=1)
    direction=np.array(['XYZ/mixed']*len(la),dtype=object)
    direction[axis_fraction[np.arange(len(la)),major]>=DIRECTION_DOMINANCE]=np.array(['X','Y','Z'])[major[axis_fraction[np.arange(len(la)),major]>=DIRECTION_DOMINANCE]]
    edges=np.asarray(LENGTH_SCALE_BINS_UM,float)
    if np.any(np.diff(edges)<=0): raise ValueError('LENGTH_SCALE_BINS_UM must be increasing')
    bin_idx=np.searchsorted(edges,la,side='right')-1
    bin_idx=np.clip(bin_idx,0,len(edges)-2)
    labels=[f'{edges[k]:g}–{edges[k+1]:g}' for k in range(len(edges)-1)]
    pairs=pd.DataFrame({'sample':sample,'gel_id':gel_id,'animal_id':animal_id,'landmark_i':df.landmark_id.to_numpy()[ii], 'landmark_j':df.landmark_id.to_numpy()[jj],
        'pre_channel_i':df.pre_channel.to_numpy()[ii], 'pre_channel_j':df.pre_channel.to_numpy()[jj],
        'post_channel_i':df.post_channel.to_numpy()[ii], 'post_channel_j':df.post_channel.to_numpy()[jj],
        'pre_distance_um':la,'post_distance_um':lb,'post_corrected_um':lb/scale,
        'distance_error_um':delta,'distance_error_abs_um':np.abs(delta),
        'distance_error_pct':pct,'distance_error_abs_pct':np.abs(pct),
        'direction':direction,'length_bin':np.asarray(labels)[bin_idx],
        'reference_EF':scale,'reference_source':source})
    pairs.to_csv(folder/'reviewer_landmark_pairs_multiscale.csv',index=False)
    stats=[]
    for k,label in enumerate(labels):
        for direct in ('All','X','Y','Z','XYZ/mixed'):
            sel=(bin_idx==k)&((direction==direct) if direct!='All' else True)
            if not np.any(sel): continue
            err=delta[sel]; rel=pct[sel]
            stats.append({'sample':sample,'gel_id':gel_id,'length_bin':label,'bin_low_um':edges[k],
              'bin_high_um':edges[k+1], 'direction':direct,'n_pairs':int(sel.sum()),
              'rms_distance_error_um':float(np.sqrt(np.mean(err**2))),
              'rms_relative_error_pct':float(np.sqrt(np.mean(rel**2))),
              'median_abs_error_pct':float(np.median(np.abs(rel))),
              'p95_abs_error_pct':float(np.percentile(np.abs(rel),95)),
              'reference_source':source})
    st=pd.DataFrame(stats)
    st.to_csv(folder/'reviewer_multiscale_RMS_by_direction.csv',index=False)
    # With only 3 landmarks (3 pairs), report RMS per sample, NOT a multiscale curve.
    if len(df) >= 6 and st.loc[st.direction == 'All', 'length_bin'].nunique() >= 3:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        sub = st[st.direction == 'All'].sort_values('bin_low_um')
        xx = [np.sqrt(max(lo, 1e-4)*hi) if np.isfinite(hi) else lo*1.3
              for lo, hi in zip(sub.bin_low_um, sub.bin_high_um)]
        for ax, metric, label in zip(axs,
            ('rms_distance_error_um', 'rms_relative_error_pct'),
            ('RMS distance error (µm)', 'RMS relative error (%)')):
            ax.plot(xx, sub[metric], 'o-', color='#8a39a8')
            ax.set(xscale='log', xlabel='Pre-expansion separation (µm)', ylabel=label)
            ax.grid(alpha=.2)
        fig.suptitle(f'{sample} | descriptive multiscale distortion')
        fig.tight_layout()
        save_plot(fig, folder/'reviewer_multiscale_distortion.svg', bbox_inches='tight')
        plt.close(fig)
    # Show nominal factor volume bias; nominal correction vs independently measured gel EF.
    measured_vol_ratio=(scale/NOMINAL_EXPANSION_FACTOR)**3
    result={'multiscale_status':'COMPUTED','gel_id':gel_id,'animal_id':animal_id,
        'reviewer_reference_EF':scale,'reviewer_reference_source':source,
        'reviewer_n_pairs':len(pairs),'reviewer_RMS_error_um':float(np.sqrt(np.mean(delta**2))),
        'reviewer_RMS_relative_pct':float(np.sqrt(np.mean(pct**2))),
        'reviewer_median_abs_pct':float(np.median(np.abs(pct))),
        'reviewer_p95_abs_pct':float(np.percentile(np.abs(pct),95)),
        'nominal_vs_reference_volume_ratio':float(measured_vol_ratio),
        'nominal_volume_bias_pct':float(100*(measured_vol_ratio-1))}
    return result,st


def reviewer_cohort_summary(rows, multiscale_tables, out):
    df=pd.DataFrame(rows)
    if df.empty:return
    # One registration per sample. Retain gel grouping; don't count cells from same gel as gels.
    df=df.sort_values('status',key=lambda x:x.ne('PASS')).drop_duplicates('sample')
    df.to_csv(out/'reviewer_per_sample_measurements.csv',index=False)
    if multiscale_tables:
        st=pd.concat(multiscale_tables,ignore_index=True)
        st.to_csv(out/'reviewer_all_samples_RMS_by_scale.csv',index=False)
        # Summarize one measurement per image-pair sample per length bin.
        sample_summary=st[st.direction=='All'].groupby(['sample','length_bin','bin_low_um','bin_high_um'],as_index=False)[['rms_distance_error_um','rms_relative_error_pct']].median()
        sample_summary.to_csv(out/'reviewer_per_sample_multiscale_RMS.csv',index=False)
        gel_summary=sample_summary.groupby(['length_bin','bin_low_um','bin_high_um'],as_index=False).agg(
            n_samples=('sample','nunique'),mean_RMS_um=('rms_distance_error_um','mean'),
            sd_RMS_um=('rms_distance_error_um','std'),mean_RMS_pct=('rms_relative_error_pct','mean'),
            sd_RMS_pct=('rms_relative_error_pct','std'))
        gel_summary.to_csv(out/'reviewer_cohort_RMS_mean_SD_by_scale.csv',index=False)
    else:
        st=pd.DataFrame();gel_summary=pd.DataFrame()
    # Descriptive statistics at the image-pair sample level; no gel-level inference.
    measures=[]
    for key in ('EFx','EFy','EFz','reviewer_RMS_relative_pct','reviewer_p95_abs_pct','nominal_volume_bias_pct'):
        if key not in df: continue
        v=pd.to_numeric(df[key],errors='coerce').dropna()
        measures.append({'metric':key,'n_samples':len(v),'mean':v.mean() if len(v) else np.nan,
            'SD':v.std(ddof=1) if len(v)>1 else np.nan,'median':v.median() if len(v) else np.nan})
    pd.DataFrame(measures).to_csv(out/'reviewer_sample_level_descriptive_statistics.csv',index=False)
    with pd.ExcelWriter(out/'reviewer_expansion_validation.xlsx') as writer:
        df.to_excel(writer,'Per_sample',index=False)
        pd.DataFrame(measures).to_excel(writer,'Sample_statistics',index=False)
        if not gel_summary.empty:gel_summary.to_excel(writer,'RMS_by_length_scale',index=False)
        pd.DataFrame({'caution':[
            'Landmarks must be independently identified in ORIGINAL pre/post volumes.',
            'Distance RMS is based on pair-distance changes, not landmark TRE or non-rigid fitting residual.',
            'Multiple pairs sharing a landmark are correlated; do not treat pairs as independent replicates.',
            'No gel metadata is used; sample-to-sample variation cannot be claimed as between-gel variability.',
            'Reference EF is affine-derived; landmark distortion is not fully independent evidence.',
            'Non-rigid registration may overfit; rejected B-spline deformation must not be interpreted as physical gel strain.',
            'Volume bias uses isotropic EF cubed; for independently validated anisotropic EF use product EFx*EFy*EFz.',
            'This script cannot replace independent unexpanded morphology phenotyping.']}).to_excel(writer,'Interpretation',index=False)


def make_cohort_summary(rows, out):
    """Core sample-level evidence; no pseudoreplication of landmark pairs/voxels."""
    df=pd.DataFrame(rows)
    core=['sample','registration_channel','status','EFx','EFy','EFz','EF_mean',
          'anisotropy_percent','overlap_fraction','ch1_pearson','ch2_pearson',
          'validation_local_median','landmark_status','landmark_input_status','landmark_invalid_n','landmark_error','landmark_n',
          'landmark_reference_EF','landmark_reference_source',
          'landmark_pre_C1_n','landmark_pre_C2_n','landmark_post_C1_n',
          'landmark_post_C2_n','landmark_cross_channel_n','landmark_channel_pairs',
          'landmark_pair_EF_median','landmark_distance_abs_median_pct',
          'landmark_distance_abs_p95_pct','landmark_TRE_3D_median_um',
          'landmark_TRE_3D_p95_um','reviewer_RMS_relative_pct','reviewer_n_pairs','nonrigid_status']
    core=[c for c in core if c in df.columns]
    concise=df[core].copy()
    concise.to_csv(out/'structural_preservation_per_sample.csv',index=False)
    # One registration per sample for statistical summaries: avoid double counting
    # multiple registration channels. The first successful channel is preferred.
    dedup=concise.sort_values('status',key=lambda v:v.ne('PASS')).drop_duplicates('sample') if 'sample' in concise else concise
    measures=[c for c in ['EFx','EFy','EFz','EF_mean','anisotropy_percent',
        'overlap_fraction','validation_local_median','ch1_pearson','ch2_pearson',
        'landmark_pair_EF_median','landmark_distance_abs_median_pct',
        'landmark_distance_abs_p95_pct','landmark_TRE_3D_median_um'] if c in dedup]
    stats=[]
    for c in measures:
        values=pd.to_numeric(dedup[c],errors='coerce').dropna()
        stats.append({'metric':c,'n_samples':len(values),
                      'mean':values.mean() if len(values) else np.nan,
                      'sd':values.std(ddof=1) if len(values)>1 else np.nan,
                      'median':values.median() if len(values) else np.nan,
                      'min':values.min() if len(values) else np.nan,
                      'max':values.max() if len(values) else np.nan})
    summary=pd.DataFrame(stats)
    summary.to_csv(out/'structural_preservation_cohort_summary.csv',index=False)
    with pd.ExcelWriter(out/'structural_preservation_summary.xlsx') as writer:
        concise.to_excel(writer,sheet_name='Per_sample',index=False)
        summary.to_excel(writer,sheet_name='Cohort_summary',index=False)
        pd.DataFrame({'interpretation':[
          'A sample is the statistical unit; landmark pairs within a sample are not independent.',
          'Landmark coordinates must be independently matched in original pre/post images.',
          'Use independent LANDMARK_REFERENCE_EF for strongest distance preservation evidence.',
          'Affine-derived reference EF is not independent proof of isotropy.',
          'Non-rigid registration QC is diagnostic; rejected deformations do not measure gel distortion.',
          'NCC is a registration quality indicator, not direct evidence of tissue preservation.']}).to_excel(writer,sheet_name='Notes',index=False)
    if len(dedup)==0: return
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    samples=dedup['sample'].astype(str).to_numpy() if 'sample' in dedup else np.arange(len(dedup)).astype(str)
    x=np.arange(len(samples))
    for axis,color in zip(('EFx','EFy','EFz'),('#aa2aa5','#169e50','#356ac3')):
        if axis in dedup:
            axes[0,0].plot(x,pd.to_numeric(dedup[axis],errors='coerce'),'-o',label=axis,color=color)
    axes[0,0].set(title='Global expansion factors',ylabel='Expansion factor (×)',xticks=x,xticklabels=samples)
    axes[0,0].legend(fontsize=9)
    if 'reviewer_RMS_relative_pct' in df:
        per=df.sort_values('status',key=lambda v:v.ne('PASS')).drop_duplicates('sample').set_index('sample')
        vals=pd.to_numeric(per.reindex(samples)['reviewer_RMS_relative_pct'],errors='coerce')
        axes[0,1].bar(x,vals,color='#9b22a4')
    axes[0,1].set(title='Landmark RMS distortion',ylabel='RMS relative distance error (%)',xticks=x,xticklabels=samples)
    if 'landmark_TRE_3D_median_um' in dedup:
        vals=pd.to_numeric(dedup['landmark_TRE_3D_median_um'],errors='coerce')
        axes[1,0].bar(x,vals,color='#169e50')
    axes[1,0].set(title='Independent landmark registration error',ylabel='Median 3D TRE (µm)',xticks=x,xticklabels=samples)
    if 'validation_local_median' in dedup:
        vals=pd.to_numeric(dedup['validation_local_median'],errors='coerce')
        axes[1,1].bar(x,vals,color='#356ac3')
    axes[1,1].set(title='Local NCC (supporting registration QC)',ylabel='Median NCC',xticks=x,xticklabels=samples)
    for ax in axes.flat: ax.tick_params(axis='x',rotation=35)
    fig.tight_layout();save_plot(fig,out/'cohort_structural_preservation.png',dpi=180);plt.close(fig)


def nonrigid_residual(fixed, moving, affine_tfm, pre, post, folder):
    """Register affine-warped post to pre with conservative B-spline.

    B-spline maps pre-grid physical positions to positions in affine-warped
    moving image (both share pre-space geometry). Not an expansion factor.
    """
    info = {'nonrigid_status': 'DISABLED'}
    if not ENABLE_NONRIGID:
        return info
    try:
        affine_channels = []
        for c in range(2):
            mov = itk(post[c], POST_SPACING_XYZ_UM)
            affine_channels.append(sitk.Resample(mov, fixed, affine_tfm,
                                      sitk.sitkLinear, 0., sitk.sitkFloat32))
        fixed_coarse = downsample(fixed, NONRIGID_MAX_DIM)
        aligned_coarse = downsample(affine_channels[REGISTER_USING[0]], NONRIGID_MAX_DIM)
        # Limit registration to genuine acquired image support.
        support = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
        support.CopyInformation(moving)
        support = support + 1
        support_affine = sitk.Resample(support, fixed, affine_tfm,
                                       sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        support_coarse = sitk.Resample(support_affine, fixed_coarse,
                                      sitk.Transform(3, sitk.sitkIdentity),
                                      sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        mask_np = sitk.GetArrayFromImage(support_coarse) > 0
        if mask_np.sum() < NONRIGID_MIN_VALID_VOXELS:
            return {'nonrigid_status':'SKIPPED_INSUFFICIENT_OVERLAP'}
        # Fit on smoothed structural maps; do not use an unconstrained dense flow.
        fstruct = structure_image(fixed_coarse)
        mstruct = structure_image(aligned_coarse)
        phys = np.array(fixed_coarse.GetSize()) * np.array(fixed_coarse.GetSpacing())
        mesh = [max(1, int(round(v/NONRIGID_GRID_SPACING_UM))) for v in phys]
        bspline = sitk.BSplineTransformInitializer(fixed_coarse, mesh, order=3)
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsCorrelation()
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.20, seed=19)
        reg.SetMetricFixedMask(support_coarse)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5,
                                numberOfIterations=NONRIGID_MAX_ITER,
                                maximumNumberOfCorrections=5,
                                maximumNumberOfFunctionEvaluations=400)
        reg.SetInitialTransform(bspline, inPlace=True)
        fitted = reg.Execute(fstruct, mstruct)
        # Evaluate on SAME fixed mask, not a changed or cherry-picked ROI.
        farr = sitk.GetArrayFromImage(fstruct)
        marr = sitk.GetArrayFromImage(mstruct)
        w = sitk.GetArrayFromImage(sitk.Resample(mstruct, fstruct, fitted,
                                   sitk.sitkLinear, 0., sitk.sitkFloat32))
        signal = mask_np & ((farr > 0.08) | (marr > 0.08) | (w > 0.08))
        before = pearson(farr[signal], marr[signal]) if signal.sum()>100 else np.nan
        after = pearson(farr[signal], w[signal]) if signal.sum()>100 else np.nan
        gain = after-before
        # Displacement field on downsampled PRE reference; physical units micrometers.
        field = sitk.TransformToDisplacementField(fitted, sitk.sitkVectorFloat64,
                    fixed_coarse.GetSize(), fixed_coarse.GetOrigin(),
                    fixed_coarse.GetSpacing(), fixed_coarse.GetDirection())
        disp = np.asarray(sitk.GetArrayFromImage(field))
        mag = np.linalg.norm(disp, axis=-1)
        jac_img = sitk.DisplacementFieldJacobianDeterminant(field)
        jac = sitk.GetArrayFromImage(jac_img)
        j = jac[mask_np]; d = mag[mask_np]
        bad = (~np.isfinite(j)) | (j < NONRIGID_MIN_JACOBIAN) | (j > NONRIGID_MAX_JACOBIAN)
        outlier = float(bad.mean())
        maxdisp = float(np.percentile(d, 99))
        accepted = (np.isfinite(gain) and gain >= NONRIGID_MIN_NCC_GAIN
                    and maxdisp <= NONRIGID_MAX_DISPLACEMENT_UM
                    and outlier <= NONRIGID_MAX_OUTLIER_FRACTION)
        info = {'nonrigid_status':'ACCEPTED' if accepted else 'REJECTED',
                'nonrigid_NCC_before':float(before), 'nonrigid_NCC_after':float(after),
                'nonrigid_NCC_gain':float(gain), 'nonrigid_displacement_p99_um':maxdisp,
                'nonrigid_jacobian_median':float(np.median(j)),
                'nonrigid_jacobian_p05':float(np.percentile(j,5)),
                'nonrigid_jacobian_p95':float(np.percentile(j,95)),
                'nonrigid_jacobian_outlier_fraction':outlier,
                'nonrigid_mesh_size':mesh}
        # inspect attempted deformation even if it is rejected.
        deformation_info = residual_deformation_analysis(field, mask_np, folder)
        info.update(deformation_info)
        (folder/'nonrigid_QC.json').write_text(json.dumps(info,indent=2))
        if SAVE_REJECTED_NONRIGID_DIAGNOSTICS or accepted:
            sitk.WriteTransform(fitted, str(folder/'residual_bspline_attempted_pre_space.tfm'))
            sitk.WriteImage(sitk.Cast(field,sitk.sitkVectorFloat32), str(folder/'residual_displacement_attempted_pre_um.mha'))
            sitk.WriteImage(sitk.Cast(jac_img,sitk.sitkFloat32), str(folder/'residual_jacobian_attempted.mha'))
        if not accepted:
            return info
        sitk.WriteTransform(fitted, str(folder/'residual_bspline_pre_space.tfm'))
        sitk.WriteImage(sitk.Cast(field,sitk.sitkVectorFloat32),
                        str(folder/'residual_displacement_pre_um.mha'))
        sitk.WriteImage(sitk.Cast(jac_img,sitk.sitkFloat32),
                        str(folder/'residual_jacobian.mha'))
        # Full-resolution resampling: post -> affine pre grid -> residual B-spline.
        result=[]
        for channel in affine_channels:
            result.append(sitk.GetArrayFromImage(sitk.Resample(
                channel, fixed, fitted, sitk.sitkLinear, 0., sitk.sitkFloat32)))
        arr=np.stack(result)
        tifffile.imwrite(str(folder/'registered_post_nonrigid_normalized_ImageJ.tif'),
                         np.transpose(arr,(1,0,2,3)).astype(np.float32),
                         imagej=True,bigtiff=True,
                         metadata={'axes':'ZCYX','spacing':PRE_SPACING_XYZ_UM[2],'unit':'um'},
                         resolution=(1/PRE_SPACING_XYZ_UM[0],1/PRE_SPACING_XYZ_UM[1]))
        # Overlays use same valid affine footprint; no false padded matches.
        valid_full = sitk.Resample(support_affine, fixed, fitted,
                                  sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        overlay_folder=folder/'nonrigid_overlay'
        overlay_folder.mkdir(exist_ok=True)
        save_rgb_overlays(pre, arr, sitk.GetArrayFromImage(valid_full)>0, overlay_folder)
        return info
    except Exception as exc:
        info={'nonrigid_status':'ERROR','nonrigid_error':str(exc)}
        (folder/'nonrigid_error.txt').write_text(traceback.format_exc())
        return info

def main():
    global PRE_FOLDER, POST_FOLDER, OUTPUT_FOLDER, LANDMARK_EXCEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pre-dir', type=Path, default=PRE_FOLDER)
    parser.add_argument('--post-dir', type=Path, default=POST_FOLDER)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_FOLDER)
    parser.add_argument('--landmark-file', type=Path, default=None)
    args = parser.parse_args()
    PRE_FOLDER, POST_FOLDER, OUTPUT_FOLDER = args.pre_dir, args.post_dir, args.output_dir
    LANDMARK_EXCEL = str(args.landmark_file or (OUTPUT_FOLDER / 'all_sample_multichannel_landmarks.xlsx'))
    for directory in (PRE_FOLDER, POST_FOLDER):
        if not directory.is_dir():
            parser.error(f'Input directory not found: {directory}')
    out = Path(OUTPUT_FOLDER)
    out.mkdir(parents=True, exist_ok=True)
    print('Landmark Excel workbook:', LANDMARK_EXCEL)
    pairs = find_pairs()
    if not pairs:
        parser.error("No matching pre/post TIFF pairs found.")
    print("Matched pairs:", len(pairs))
    print("Full Z-range matching; XYZ rotation enabled:", ENABLE_ROTATION_REFINEMENT)
    rows = []
    multiscale_tables = []
    for sample, pre_path, post_path in pairs:
        print("\n", "="*40, sample)
        try:
            pre_raw = load_czyx(pre_path, PRE_AXES)
            post_raw = load_czyx(post_path, POST_AXES)
            print("Pre CZYX:", pre_raw.shape, "Post CZYX:", post_raw.shape)
            pre = np.stack([norm(pre_raw[c]) for c in range(2)])
            post = np.stack([norm(post_raw[c]) for c in range(2)])
            for ref_ch in REGISTER_USING:
                folder = out/sample/f"registration_channel_{ref_ch+1}"
                folder.mkdir(parents=True, exist_ok=True)
                row = {"sample":sample, "registration_channel":ref_ch+1, "status":"FAILED"}
                try:
                    fixed = itk(pre[ref_ch], PRE_SPACING_XYZ_UM)
                    moving = itk(post[ref_ch], POST_SPACING_XYZ_UM)
                    # Full Z ranges influence registration estimation.
                    # The resulting physical-space transform applies to full stacks.
                    fixed_fit = middle_z_roi(fixed, PRE_MIDDLE_Z_FRACTION, "Pre")
                    moving_fit = middle_z_roi(moving, POST_MIDDLE_Z_FRACTION, "Post")
                    _, p, _, profile = fit(fixed_fit, moving_fit)
                    fine_info = {"fine_status":"DISABLED", "fine_gain":0.0}
                    if ENABLE_FINE_SHIFT:
                        p, fine_info = fine_residual_translation(fixed_fit, moving_fit, p)
                    rotation_info = {'rotation_status':'DISABLED', 'rotation_gain':0.,
                                     'rotation_x_deg':0., 'rotation_y_deg':0., 'rotation_z_deg':0.}
                    if ENABLE_ROTATION_REFINEMENT:
                        p, rotation_info = refine_rotation_and_shift(fixed_fit, moving_fit, p)
                    stage_history = rotation_info.pop('rotation_stage_history', [])
                    if stage_history:
                        pd.DataFrame(stage_history).to_csv(
                            folder/'rotation_stage_history.csv', index=False)
                    tfm = transform(fixed_fit, moving_fit, p)
                    _, mask = warped_and_mask(fixed, moving, tfm)
                    aligned = np.stack([
                        warped_and_mask(fixed, itk(post[c], POST_SPACING_XYZ_UM), tfm)[0]
                        for c in range(2)])
                    save_rgb_overlays(pre, aligned, mask, folder)
                    # Independent quality gate at moderate resolution, including Z.
                    qc_f = downsample(fixed, ROTATION_FINE_MAX_DIM)
                    qc_m = downsample(moving, ROTATION_FINE_MAX_DIM)
                    qc = final_quality_check(qc_f, qc_m, p)
                    (folder/"registration_QC.json").write_text(json.dumps(qc, indent=2))
                    row.update({k:v for k,v in qc.items() if k != "qc_local_scores"})
                    print("Registration QC:", qc["qc_status"], qc["qc_reasons"])
                    # independent descriptive validation outputs
                    row.update(validation_block_map(fixed,moving,p,folder))
                    # Landmark errors must NEVER erase otherwise valid affine results.
                    # Validate all rows and write a specific coordinate error report.
                    try:
                        landmark_check = validate_landmark_bounds(sample, fixed, moving, folder)
                        row.update(landmark_check)
                        if landmark_check['landmark_input_status'] == 'INVALID_COORDINATES':
                            row.update({'landmark_status':'INVALID_COORDINATES',
                                        'multiscale_status':'SKIPPED_INVALID_COORDINATES',
                                        'landmark_n':landmark_check['landmark_input_n']})
                        else:
                            try:
                                row.update(landmark_distance_preservation(sample,fixed,moving,p,folder))
                            except Exception as landmark_exc:
                                row.update({'landmark_status':'ERROR', 'landmark_error':str(landmark_exc)})
                                (folder/'landmark_error.txt').write_text(traceback.format_exc())
                            try:
                                reviewer_row, reviewer_bins = reviewer_multiscale_landmarks(sample,fixed,moving,p,folder)
                                row.update(reviewer_row)
                                if not reviewer_bins.empty: multiscale_tables.append(reviewer_bins)
                            except Exception as multi_exc:
                                row.update({'multiscale_status':'ERROR', 'multiscale_error':str(multi_exc)})
                                (folder/'multiscale_error.txt').write_text(traceback.format_exc())
                    except Exception as landmark_exc:
                        row.update({'landmark_status':'ERROR', 'landmark_error':str(landmark_exc),
                                    'multiscale_status':'SKIPPED_LANDMARK_ERROR'})
                        (folder/'landmark_error.txt').write_text(traceback.format_exc())
                    # Non-rigid failures should not discard valid affine results.
                    try:
                        row.update(nonrigid_residual(fixed,moving,tfm,pre,post,folder))
                    except Exception as nonrigid_exc:
                        row.update({'nonrigid_status':'ERROR','nonrigid_error':str(nonrigid_exc)})
                        (folder/'nonrigid_error.txt').write_text(traceback.format_exc())
                    # Save registered 4x intensities for both channels in Fiji format
                    raw_aligned = np.stack([
                        warped_and_mask(fixed, itk(post_raw[c], POST_SPACING_XYZ_UM), tfm)[0]
                        for c in range(2)])
                    tifffile.imwrite(str(folder/"registered_post_ImageJ.tif"),
                                     np.transpose(raw_aligned, (1, 0, 2, 3)).astype(np.float32),
                                     imagej=True, bigtiff=True,
                                     metadata={"axes":"ZCYX", "spacing":PRE_SPACING_XYZ_UM[2], "unit":"um"},
                                     resolution=(1/PRE_SPACING_XYZ_UM[0], 1/PRE_SPACING_XYZ_UM[1]))
                    sitk.WriteTransform(tfm, str(folder/"fixed_to_post.tfm"))
                    pd.DataFrame(profile).to_csv(folder/"EFz_sensitivity_profile.csv", index=False)
                    # Convert affine physical-coordinate scales to directional EF.
                    efx, efy, efz = map(float, p[:3])
                    meanef = np.mean([efx, efy, efz])
                    row.update(fine_info)
                    row.update(rotation_info)
                    row.update({"status":qc["qc_status"], "EFx":efx, "EFy":efy, "EFz":efz,
                                "EF_mean":float(meanef),
                                "anisotropy_percent":float(100*np.ptp(p[:3])/meanef),
                                "volume_expansion":float(np.prod(p[:3])),
                                "overlap_fraction":float(mask.mean()),
                                "shift_x_um":float(p[3]), "shift_y_um":float(p[4]),
                                "shift_z_um":float(p[5])})
                    for ch in range(2):
                        for key, value in metrics(pre[ch], aligned[ch], mask).items():
                            row[f"ch{ch+1}_{key}"] = value
                    with open(folder/"metrics.json", "w") as f:
                        json.dump(row, f, indent=2)
                    print("Overlap:", f"{mask.mean():.1%}")
                    if any(abs(v-EF_RANGE[0])<0.03 or abs(v-EF_RANGE[1])<0.03 for v in p[:3]):
                        print('WARNING: expansion factor near boundary; inspect registration.')
                except Exception as exc:
                    row["error"] = str(exc)
                    (folder/"error.txt").write_text(traceback.format_exc())
                    print("FAILED:", exc)
                rows.append(row)
        except Exception as exc:
            print("Image loading FAILED:", exc)
            rows.append({"sample":sample, "status":"FAILED", "error":str(exc)})
        pd.DataFrame(rows).to_excel(out/"all_isotropy_metrics.xlsx", index=False)
    make_cohort_summary(rows, out)
    reviewer_cohort_summary(rows, multiscale_tables, out)
    print("Finished. Output:", out)

if __name__ == "__main__":
    main()
