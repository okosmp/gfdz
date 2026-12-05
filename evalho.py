#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Замер на отложенных колхозах с кэшем предсказаний: один раз считаем B/K, потом меряем быстро.
  python evalho.py --model user_data/m15/model.pt --tag m15 [--poly] [--hi 0.6]
Кэш: user_data/eval_<tag>/<имя>_B.npy, _K.npy, _geo.json
Печатает по каждому колхозу метрики линий (4/8 м), IoU полигонов, верность типа.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch, rasterio, shapely, geopandas as gpd
from affine import Affine
from scipy import ndimage as ndi
from rasterio.features import rasterize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfdz_local import UNet2, predict, detect_ink, CL
from selfcheck import load, boundary_pr, polygon_scores
from auto_polygons import auto_polygons


def get_pred(model, tif, shp, dev, cache, log=print, native=False):
    os.makedirs(cache, exist_ok=True)
    stem = os.path.splitext(os.path.basename(tif))[0]
    fb, fk, fg = (os.path.join(cache, stem + s) for s in ('_B.npy', '_K.npy', '_geo.json'))
    src, truth = load(tif, shp)
    if os.path.exists(fb) and os.path.exists(fk):
        B = np.load(fb); K = np.load(fk); geo = tuple(json.load(open(fg))['geo'])
        log('  %s: из кэша' % stem)
    else:
        mx, inkz = detect_ink(src)
        contour = shapely.union_all(truth.geometry.values)
        t0 = time.time()
        B, K, geo = predict(src, model, contour.bounds, mx, inkz, stride=0.8, device=dev, contour=contour, log=lambda s: None, native=native)
        np.save(fb, B); np.save(fk, K); json.dump({'geo': list(geo)}, open(fg, 'w'))
        log('  %s: посчитано за %.0f с' % (stem, time.time() - t0))
    return src, truth, B, K, geo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--tag', required=True)
    ap.add_argument('--data', default='user_data/pairs_ho')
    ap.add_argument('--out', default='user_data');     ap.add_argument('--hi', type=float, default=0.3); ap.add_argument('--lo', type=float, default=0.15)
    ap.add_argument('--poly', action='store_true'); ap.add_argument('--min-ha', type=float, default=0.5); ap.add_argument('--merge-p', type=float, default=0.4)
    ap.add_argument('--native', action='store_true', help='сетка = нативное разрешение скана (как при обучении с --native)')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    model = UNet2(); model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval(); model.to(a.device)
    cache = os.path.join(a.out, 'eval_' + a.tag)
    files = []
    for p in sorted(glob.glob(os.path.join(a.data, '*.tif'))):
        stem = os.path.splitext(p)[0]
        shp = next((stem + e for e in ('.shp', '.gpkg') if os.path.exists(stem + e)), None)
        if shp: files.append((p, shp))
    rows = []
    for tif, shp in files:
        src, truth, B, K, geo = get_pred(model, tif, shp, a.device, cache, native=a.native)
        aff = src.transform * Affine.translation(geo[0], geo[1]) * Affine.scale(1 / geo[2], 1 / geo[3])
        attrs = (src.transform.a * 111320 * math.cos(math.radians((src.bounds.top + src.bounds.bottom) / 2))) if src.crs.is_geographic else abs(src.transform.a)
        gm = attrs / geo[2]                     # размер пикселя сетки в метрах
        t4 = max(1, int(round(4.0 / gm))); t8 = max(1, int(round(8.0 / gm)))
        p4, r4, f4 = boundary_pr(B, truth, aff, a.hi, t4)
        p8, r8, f8 = boundary_pr(B, truth, aff, a.hi, t8)
        line = '  %-12s линии 4м: %.2f/%.2f/%.2f | 8м: %.2f/%.2f' % (os.path.basename(tif), p4, r4, f4, p8, r8)
        row = dict(map=os.path.basename(tif), p4=p4, r4=r4, f4=f4, p8=p8, r8=r8)
        if a.poly:
            contour = shapely.union_all(truth.geometry.values)
            pg = auto_polygons(B, K, src.transform, geo, src.crs, contour, hi=a.hi, lo=a.lo, merge_p=a.merge_p, min_ha=a.min_ha, log=lambda s: None)
            iou, s50, typ = polygon_scores(pg, truth)
            line += ' | IoU %.2f (>=.5 %.0f%%) тип %.0f%% | полей %d->%d' % (iou, 100 * s50, 100 * typ, len(truth), len(pg))
            row.update(iou=iou, s50=s50, typ=typ, n_truth=len(truth), n_pred=len(pg))
        print(line, flush=True)
        rows.append(row)
    if rows:
        m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if isinstance(rows[0][k], float)}
        print('  СРЕДНЕЕ ' + ' '.join('%s=%.3f' % (k, v) for k, v in m.items() if k.startswith(('f4', 'p8', 'r8', 'iou', 's50', 'typ'))), flush=True)
        json.dump({'tag': a.tag, 'model': a.model, 'hi': a.hi, 'rows': rows, 'mean': m}, open(os.path.join(cache, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
