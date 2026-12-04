#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Картинка «эталон против программы» по отложенному колхозу: чернила серым, эталон зелёным, программа красным."""
import os, sys, json, glob
import numpy as np, cv2, rasterio, shapely, geopandas as gpd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selfcheck import load
from gfdz_local import ink_mask, detect_ink

def build(tif, shp, B, out, ds=8, hi=0.5):
    src, truth = load(tif, shp)
    raw = src.read(1)
    ink = ink_mask(raw, 255 if raw.max() > 1 else 1, detect_ink(src)[1]).astype(np.uint8)
    g = (255 - cv2.resize(ink, (src.width // ds, src.height // ds), interpolation=cv2.INTER_AREA) * 210).astype(np.uint8)
    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    # эталон
    from rasterio.features import rasterize
    tb = rasterize([(p.boundary, 1) for p in truth.geometry], out_shape=(src.height // ds, src.width // ds),
                   transform=src.transform * src.transform.scale(ds) if False else
                   rasterio.Affine(src.transform.a * ds, src.transform.b, src.transform.c, src.transform.d, src.transform.e * ds, src.transform.f), fill=0, all_touched=True) > 0
    # программа: B уже в сетке 2 м; приводим к размеру картинки по geo
    img[tb] = (0, 170, 0)
    h, w = img.shape[:2]
    Bs = cv2.resize(B, (w, h), interpolation=cv2.INTER_AREA)
    img[Bs > hi] = (0, 0, 230)
    cv2.imwrite(out, img)
    print(out, img.shape, 'программа %.1f%% пикселей, эталон %.1f%%' % (100 * (Bs > hi).mean(), 100 * tb.mean()))

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('tif'); ap.add_argument('shp'); ap.add_argument('--tag', required=True); ap.add_argument('--out', default=None); ap.add_argument('--hi', type=float, default=0.5)
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.tif))[0]
    B = np.load('user_data/eval_%s/%s_B.npy' % (a.tag, stem))
    build(a.tif, a.shp, B, a.out or ('user_data/eval_%s/%s_overlay.png' % (a.tag, stem)), hi=a.hi)
