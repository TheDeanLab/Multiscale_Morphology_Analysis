#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import traceback
import numpy as np
import pandas as pd
import skimage.io as skio
import skimage.exposure as skexposure
import skimage.filters as skfilters

import segment3D.parameters as uSegment3D_params
import segment3D.usegment3d as uSegment3D
import segment3D.filters as uSegment3D_filters


FIXED_FILENAME = "cell.tif"#"downsample4.tif"


def preprocess_for_segmentation(
    vol_zyx: np.ndarray,
    clip_p=(1.0, 99.8),
    clahe_clip_limit=0.01,
    gaussian_sigma=1.0,
):
    vol = vol_zyx.astype(np.float32)

    lo, hi = np.percentile(vol, clip_p)
    hi = max(hi, lo + 1e-6)
    vol = np.clip(vol, lo, hi)
    vol = (vol - lo) / (hi - lo)

    out = np.zeros_like(vol, dtype=np.float32)
    for z in range(vol.shape[0]):
        sl = vol[z]
        sl = skexposure.equalize_adapthist(sl, clip_limit=clahe_clip_limit).astype(np.float32)
        sl = skfilters.gaussian(sl, sigma=gaussian_sigma, preserve_range=True).astype(np.float32)
        out[z] = np.clip(sl, 0, 1)
    return out


def process_one_file(imgfile: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)

    img = skio.imread(imgfile)
    if img.ndim == 4:
        img = img[..., 0]
    elif img.ndim != 3:
        raise ValueError(f"Unexpected image shape: {img.shape} for {imgfile}")

    img = img.astype(np.float32)

    preprocess_params = uSegment3D_params.get_preprocess_params()
    preprocess_params["do_bg_correction"] = True
    preprocess_params["factor"] = 0.5
    preprocess_params["voxel_res"] = [1, 1, 1]

    # uSegment3D expects (C,Z,Y,X)
    img_pre = uSegment3D.preprocess_imgs(img[None, ...], params=preprocess_params)[0]
    img_pre = uSegment3D_filters.normalize(img_pre, clip=True)

    img_segprep = preprocess_for_segmentation(
        img_pre,
        clip_p=(1.0, 99.8),
        clahe_clip_limit=0.01,
        gaussian_sigma=1.0
    )

    base = os.path.splitext(os.path.basename(imgfile))[0]
    out16 = os.path.join(outdir, f"{base}_segprep_uint16.tif")
    out8  = os.path.join(outdir, f"{base}_segprep_uint8.tif")

    skio.imsave(out16, (65535 * img_segprep).astype(np.uint16), check_contrast=False)
    skio.imsave(out8,  (255 * img_segprep).astype(np.uint8),   check_contrast=False)

    return out16, out8


if __name__ == "__main__":

    excel_path = "C:/Users/shenq/OneDrive - University of Texas Southwestern/Manuscripts/Nanoscale image/paper figure/3D cells/cell_segmentation.xlsx"  # <-- change
    sheet_name = "Sheet2"

    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    if "folder" not in df.columns:
        raise ValueError(f"Excel must contain a 'folder' column. Found: {list(df.columns)}")

    n_ok, n_fail = 0, 0

    for i, row in df.iterrows():
        folder = str(row["folder"]).strip()
        if not folder:
            continue

        imgfile = os.path.join(folder, FIXED_FILENAME)

        # Output goes into a subfolder under each dataset folder
        # (Change this if you prefer one global output folder.)
        outdir = os.path.join(folder, "preprocess_segprep")

        print(f"\n[{i+1}/{len(df)}] folder={folder}")
        print(f"  imgfile={imgfile}")
        print(f"  outdir ={outdir}")

        try:
            if not os.path.exists(imgfile):
                raise FileNotFoundError(f"Missing: {imgfile}")

            out16, out8 = process_one_file(imgfile, outdir)
            print("  ? Done:")
            print(f"   - {out16}")
            print(f"   - {out8}")
            n_ok += 1
        except Exception as e:
            print("  ? Failed:", e)
            traceback.print_exc()
            n_fail += 1

    print("\n======================")
    print(f"Batch finished. OK={n_ok}, FAIL={n_fail}")
    print("======================")
