#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сверка модели с ГОТОВОЙ оцифровкой: точность/полнота линий и IoU полигонов.

То же, чем я меряю модель на стенде, — на ваших данных:
  python selfcheck.py --data папка --model model.pt
В папке пары «имя.tif + имя.shp» (шейп — ваша оцифровка, поля как в gfdz_qa.py).
Печатает по каждому колхозу: точность и полноту линий при допуске 4 и 8 м, IoU полигонов и верность типа,
и сохраняет предсказанные полигоны в <out>/<имя>_pred.shp, чтобы можно было посмотреть глазами.
"""
import argparse, glob, os, re, sys
import numpy as np, geopandas as gpd, rasterio, shapely, torch
from scipy import ndimage as ndi
from rasterio.features import rasterize
from pyproj import CRS
from affine import Affine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfdz_local import UNet2, predict, detect_ink, CL
from auto_polygons import auto_polygons

NAME_FIELDS = ['gfdz_n', 'type', 'tip', 'тип', 'угодье', 'ugodie', 'class', 'klass', 'vid']


SYN = {'пастбище': 'Пастбища', 'сенокос': 'Сенокосы', 'залежи': 'Залежь', 'лесополосы': 'Защитные лесные насаждения',
       'мелиоративные системы': 'Мелиоративные системы и сооружения',
       'другие несельскохозяйственные угодья': 'Иные сельскохозяйственные земли', 'прочие земли': 'Иные сельскохозяйственные земли',
       'посторонние землепользователи': 'Посторонние землепользования',
       'посторонние землепользования': 'Посторонние землепользования', 'карьеры': 'Карьеры'}


def norm_tip(s):
    s = re.sub(r'\s+', ' ', str(s)).strip().lower().replace('ё', 'е').replace(',', '')
    if s.startswith('удал'): return None
    if 'многолетними насаждениями' in s: return 'Многолетние насаждения'
    for c in CL:
        if re.sub(r'\s+', ' ', c.lower().replace('ё', 'е')).strip() == s: return c
    return SYN.get(s)


def load(tif, shp):
    src = rasterio.open(tif); g = gpd.read_file(shp).to_crs(src.crs)
    low = {c.lower(): c for c in g.columns}
    f = next((low[n] for n in NAME_FIELDS if n in low), None)
    if f is None: raise RuntimeError('в шейпе нет поля типа угодья: ' + shp)
    g['GFDZ_N'] = g[f].map(norm_tip)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].copy()   # геометрию не выбрасываем: тип может быть неизвестен
    return src, g


def boundary_pr(B, truth, aff, hi, tol_px):
    """точность/полнота линий с допуском tol_px пикселей сетки (1 px = 2 м)"""
    tb = rasterize([(p.boundary, 1) for p in truth.geometry], out_shape=B.shape, transform=aff, fill=0, all_touched=True) > 0
    pr = B >= hi
    if not tb.any() or not pr.any(): return 0.0, 0.0, 0.0
    dt = ndi.distance_transform_edt(~tb); dp = ndi.distance_transform_edt(~pr)
    pre = float((pr & (dt <= tol_px)).sum() / pr.sum())    # точность: предсказанные линии рядом с истинными
    rec = float((tb & (dp <= tol_px)).sum() / tb.sum())    # полнота: истинные линии найдены
    f1 = 2 * pre * rec / max(pre + rec, 1e-9)
    return pre, rec, f1


def polygon_scores(pred, truth):
    pu = pred.to_crs(truth.crs) if pred.crs != truth.crs else pred
    ious, ok = [], 0.0
    for _, r in truth.iterrows():
        best, btype = 0.0, None
        for _, o in pu[pu.intersects(r.geometry)].iterrows():
            inter = o.geometry.intersection(r.geometry).area
            iou = inter / max(o.geometry.area + r.geometry.area - inter, 1e-9)
            if iou > best: best, btype = iou, o.GFDZ_N
        ious.append(best)
        if r.GFDZ_N is not None and btype == r.GFDZ_N: ok += r.geometry.area
    known = truth[truth.GFDZ_N.notna()]
    ar = known.area.values if len(known) else np.zeros(1)
    ious = np.array(ious) if len(ious) else np.zeros(1)
    return float((ious * ar).sum() / max(ar.sum(), 1e-9)), float((ious >= 0.5).mean()), float(ok / max(ar.sum(), 1e-9))


def run(model, files, dev, out_dir, hi=0.6, lo=0.4, merge_p=0.4, min_ha=0.5, log=print):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for tif, shp in files:
        src, truth = load(tif, shp)
        mx, inkz = detect_ink(src)
        contour = shapely.union_all(truth.geometry.values)
        B, K, geo = predict(src, model, contour.bounds, mx, inkz, stride=0.8, device=dev, contour=contour, log=lambda s: None)
        # сетка B: 1 пиксель растра
        aff = src.transform * Affine.translation(geo[0], geo[1]) * Affine.scale(1 / geo[2], 1 / geo[3])
        p4, r4, f4 = boundary_pr(B, truth, aff, hi, 2)
        p8, r8, f8 = boundary_pr(B, truth, aff, hi, 4)
        pg = auto_polygons(B, K, src.transform, geo, src.crs, contour, hi=hi, lo=lo, merge_p=merge_p, min_ha=min_ha, log=lambda s: None)
        iou, s50, typ = polygon_scores(pg, truth)
        pg.to_file(os.path.join(out_dir, os.path.splitext(os.path.basename(tif))[0] + '_pred.shp'), encoding='utf-8')
        rows.append((os.path.basename(tif), p4, r4, f4, p8, r8, iou, s50, typ, len(truth), len(pg)))
        log('  %-14s линии 4м: точн %.2f полн %.2f F1 %.2f | 8м: %.2f/%.2f | IoU %.2f (>=0.5 у %.0f%%) | тип %.0f%% | полей %d->%d'
            % (os.path.basename(tif), p4, r4, f4, p8, r8, iou, 100 * s50, 100 * typ, len(truth), len(pg)))
    if rows:
        m = np.array([r[1:9] for r in rows], float).mean(0)
        log('  СРЕДНЕЕ       линии 4м: точн %.2f полн %.2f F1 %.2f | 8м: %.2f/%.2f | IoU %.2f | тип %.0f%%'
            % (m[0], m[1], m[2], m[3], m[4], m[5], 100 * m[6]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--model', required=True)
    ap.add_argument('--out', default=None);     ap.add_argument('--hi', type=float, default=0.3); ap.add_argument('--lo', type=float, default=0.15)
    ap.add_argument('--merge-p', type=float, default=0.4); ap.add_argument('--min-ha', type=float, default=0.5)
    ap.add_argument('--device', default='auto'); ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads if a.threads > 0 else max(1, (os.cpu_count() or 2) // 2))
    dev = 'cuda' if (a.device in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu'
    model = UNet2(); model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval(); model.to(dev)
    files = []
    for p in sorted(glob.glob(os.path.join(a.data, '*.tif'))) + sorted(glob.glob(os.path.join(a.data, '*.tiff'))):
        stem = os.path.splitext(p)[0]
        shp = next((stem + e for e in ('.shp', '.gpkg') if os.path.exists(stem + e)), None)
        if shp: files.append((p, shp))
    if not files: sys.exit('в папке %s нет пар растр+шейп' % a.data)
    print('Модель: %s | файлов: %d | СК: %s' % (a.model, len(files), dev))
    run(model, files, dev, a.out or os.path.join(a.data, 'selfcheck'), hi=a.hi, lo=a.lo, merge_p=a.merge_p, min_ha=a.min_ha)


if __name__ == '__main__':
    main()
