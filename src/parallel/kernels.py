"""Numba @njit(parallel=True) OpenMP-backed raster and zonal-stat kernels.

Kept in a dedicated library module (never executed as `__main__`) so Numba's
on-disk cache (`cache=True`) uses the stable module path `src.parallel.kernels`
and loads cleanly inside both spawned worker processes and benchmark scripts.
"""

from __future__ import annotations

import math
from typing import Tuple

import numba
import numpy as np
from numba import njit, prange

from src.pipeline_common import NDVI_EPS, SCL_MASK_LUT


@njit(parallel=True, cache=True)
def cloud_mask_and_ndvi_numba(
    b04: np.ndarray,
    b08: np.ndarray,
    scl: np.ndarray,
    lut: np.ndarray,
    scale: float,
    offset: float,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Stages 2 & 3: parallel pixel-level cloud masking + float64 NDVI computation."""
    h, w = b04.shape
    mask_code = np.empty((h, w), dtype=np.uint8)
    ndvi = np.empty((h, w), dtype=np.float64)

    row_valid_arr = np.zeros(h, dtype=np.int64)
    row_cloud_arr = np.zeros(h, dtype=np.int64)
    row_other_arr = np.zeros(h, dtype=np.int64)

    for r in prange(h):
        rv = 0
        rc = 0
        ro = 0
        for c in range(w):
            v4 = b04[r, c]
            v8 = b08[r, c]
            m = lut[scl[r, c]]
            if v4 == 0 and v8 == 0 and m == 0:
                m = 2  # MASK_OTHER_INVALID
            mask_code[r, c] = m
            if m == 0:
                red = float(v4) * scale + offset
                if red < 0.0:
                    red = 0.0
                nir = float(v8) * scale + offset
                if nir < 0.0:
                    nir = 0.0
                ndvi[r, c] = (nir - red) / (nir + red + eps)
                rv += 1
            else:
                ndvi[r, c] = math.nan
                if m == 1:
                    rc += 1
                else:
                    ro += 1
        row_valid_arr[r] = rv
        row_cloud_arr[r] = rc
        row_other_arr[r] = ro

    valid_total = 0
    cloud_total = 0
    other_total = 0
    for r in range(h):
        valid_total += row_valid_arr[r]
        cloud_total += row_cloud_arr[r]
        other_total += row_other_arr[r]

    return mask_code, ndvi, valid_total, cloud_total, other_total


@njit(parallel=True, cache=True)
def district_stats_numba(
    ndvi: np.ndarray,
    mask_code: np.ndarray,
) -> Tuple[int, float, float, float, float]:
    """Two-pass parallel district reduction returning (count, mean, m2, min, max)."""
    h, w = ndvi.shape
    row_cnt_arr = np.zeros(h, dtype=np.int64)
    row_sum_arr = np.zeros(h, dtype=np.float64)
    row_min_arr = np.full(h, math.inf, dtype=np.float64)
    row_max_arr = np.full(h, -math.inf, dtype=np.float64)

    for r in prange(h):
        rc = 0
        rs = 0.0
        rmn = math.inf
        rmx = -math.inf
        for c in range(w):
            if mask_code[r, c] == 0:
                v = ndvi[r, c]
                rc += 1
                rs += v
                if v < rmn:
                    rmn = v
                if v > rmx:
                    rmx = v
        row_cnt_arr[r] = rc
        row_sum_arr[r] = rs
        row_min_arr[r] = rmn
        row_max_arr[r] = rmx

    count = 0
    total_sum = 0.0
    min_val = math.inf
    max_val = -math.inf
    for r in range(h):
        rc = row_cnt_arr[r]
        if rc > 0:
            count += rc
            total_sum += row_sum_arr[r]
            if row_min_arr[r] < min_val:
                min_val = row_min_arr[r]
            if row_max_arr[r] > max_val:
                max_val = row_max_arr[r]

    if count == 0:
        return 0, 0.0, 0.0, math.nan, math.nan

    mean_val = total_sum / count
    row_m2_arr = np.zeros(h, dtype=np.float64)
    for r in prange(h):
        rm2 = 0.0
        for c in range(w):
            if mask_code[r, c] == 0:
                d = ndvi[r, c] - mean_val
                rm2 += d * d
        row_m2_arr[r] = rm2

    m2 = 0.0
    for r in range(h):
        m2 += row_m2_arr[r]

    return count, mean_val, m2, min_val, max_val


@njit(cache=True)
def compute_label_bboxes_numba(label_grid: np.ndarray, n_fields: int) -> np.ndarray:
    """Compute tight (r0, r1, c0, c1) pixel bounding boxes for labels 1..n_fields."""
    h, w = label_grid.shape
    bboxes = np.empty((n_fields, 4), dtype=np.int32)
    for i in range(n_fields):
        bboxes[i, 0] = h
        bboxes[i, 1] = -1
        bboxes[i, 2] = w
        bboxes[i, 3] = -1

    for r in range(h):
        for c in range(w):
            lbl = label_grid[r, c]
            if lbl > 0:
                idx = lbl - 1
                if r < bboxes[idx, 0]:
                    bboxes[idx, 0] = r
                if r > bboxes[idx, 1]:
                    bboxes[idx, 1] = r
                if c < bboxes[idx, 2]:
                    bboxes[idx, 2] = c
                if c > bboxes[idx, 3]:
                    bboxes[idx, 3] = c
    return bboxes


@njit(parallel=True, cache=True)
def fields_zonal_stats_numba(
    ndvi: np.ndarray,
    mask_code: np.ndarray,
    label_grid: np.ndarray,
    bboxes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stage 4: race-free parallel per-field zonal stats using tight field bounding boxes."""
    n_fields = bboxes.shape[0]
    counts = np.zeros(n_fields, dtype=np.int64)
    means = np.zeros(n_fields, dtype=np.float64)
    m2s = np.zeros(n_fields, dtype=np.float64)
    mins = np.full(n_fields, math.nan, dtype=np.float64)
    maxs = np.full(n_fields, math.nan, dtype=np.float64)
    cloud_m = np.zeros(n_fields, dtype=np.int64)
    other_m = np.zeros(n_fields, dtype=np.int64)
    totals = np.zeros(n_fields, dtype=np.int64)

    for idx in prange(n_fields):
        r0 = bboxes[idx, 0]
        r1 = bboxes[idx, 1]
        if r1 < r0:
            continue
        c0 = bboxes[idx, 2]
        c1 = bboxes[idx, 3]
        target_lbl = idx + 1

        cnt = 0
        s = 0.0
        mn = math.inf
        mx = -math.inf
        cm = 0
        om = 0
        tot = 0

        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if label_grid[r, c] == target_lbl:
                    tot += 1
                    m = mask_code[r, c]
                    if m == 0:
                        v = ndvi[r, c]
                        cnt += 1
                        s += v
                        if v < mn:
                            mn = v
                        if v > mx:
                            mx = v
                    elif m == 1:
                        cm += 1
                    else:
                        om += 1

        totals[idx] = tot
        cloud_m[idx] = cm
        other_m[idx] = om
        counts[idx] = cnt

        if cnt > 0:
            mu = s / cnt
            m2 = 0.0
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    if label_grid[r, c] == target_lbl and mask_code[r, c] == 0:
                        d = ndvi[r, c] - mu
                        m2 += d * d
            means[idx] = mu
            m2s[idx] = m2
            mins[idx] = mn
            maxs[idx] = mx

    return counts, means, m2s, mins, maxs, cloud_m, other_m, totals


def configure_and_warmup_numba(numba_threads: int) -> Tuple[int, str]:
    """Configure Numba thread count and compile/load all parallel kernels once."""
    if numba_threads > 0:
        max_avail = numba.config.NUMBA_NUM_THREADS
        target = min(numba_threads, max_avail)
        numba.set_num_threads(target)

    b4 = np.full((8, 8), 500, dtype=np.uint16)
    b8 = np.full((8, 8), 3000, dtype=np.uint16)
    sc = np.full((8, 8), 4, dtype=np.uint8)
    lbl = np.zeros((8, 8), dtype=np.int32)
    lbl[1:5, 1:5] = 1
    mask_code, ndvi, _, _, _ = cloud_mask_and_ndvi_numba(b4, b8, sc, SCL_MASK_LUT, 0.0001, 0.0, NDVI_EPS)
    district_stats_numba(ndvi, mask_code)
    bboxes = compute_label_bboxes_numba(lbl, 1)
    fields_zonal_stats_numba(ndvi, mask_code, lbl, bboxes)

    return int(numba.get_num_threads()), str(numba.threading_layer())
