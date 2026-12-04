#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Постобработка карты вероятностей: линии берём по чернилам, а сеть решает, какие из них — границы полей.

Почему так: сеть даёт размытое пятно вокруг штриха, и скелет по порогу «плывёт» на 1-2 пикселя.
Чернила на скане — точная геометрия. Поэтому скелет строим по чернилам, а каждый его кусок оставляем,
если средняя вероятность границы вдоль него высокая и он достаточно длинный. Текст и штриховка дают
короткие куски и низкую вероятность.
"""
import os, sys, json
import numpy as np, cv2, rasterio, shapely
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfdz_local import trace, smooth_xy, ink_mask


def ink_grid(src, geo, mx, inkzero, down=1):
    """маска чернил в сетке карты B (1 пиксель = 2 м), с подавлением сплошного фона"""
    xa, ya, cx, cy = geo
    H = 1; W = 1
    ii = int(round(xa)); jj = int(round(ya))
    iw = max(1, int(round(src.width))); ih = max(1, int(round(src.height)))
    raw = src.read(1)
    ink = ink_mask(raw, mx, inkzero).astype(np.uint8)
    # окно в сетке B, соответствующее растру (совпадает с predict)
    return ink, (ii, jj, cx, cy)


def segments_by_prob(B, ink, minlen=12, pthr=0.30, p_keep=0.45):
    """скелет чернил → куски линий → отбор по средней вероятности сети и длине"""
    m = ndi.binary_closing(ink > 0, iterations=1)
    sk = skeletonize(m)
    out = []
    for xy in trace(sk):
        if len(xy) < minlen: continue
        p = float(B[xy[:, 1], xy[:, 0]].mean())
        if p < p_keep: continue
        out.append((xy.astype(np.float32), p))
    return out


def lines_geoms(segs, geo, T, minlen_m=40.0):
    xa, ya, cx, cy = geo
    res = []
    for xy, p in segs:
        xy = smooth_xy(xy.astype(float))
        X = xa + (xy[:, 0] + 0.5) / cx; Y = ya + (xy[:, 1] + 0.5) / cy
        ln = shapely.LineString([T * (a, b) for a, b in zip(X, Y)])
        if ln.length >= minlen_m: res.append((ln, p))
    return res


def mask_from_segs(segs, shape):
    m = np.zeros(shape, np.uint8)
    for xy, p in segs:
        m[xy[:, 1].astype(int).clip(0, shape[0] - 1), xy[:, 0].astype(int).clip(0, shape[1] - 1)] = 1
    return (m > 0)


if __name__ == '__main__':
    print(__doc__)
