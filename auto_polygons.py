#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Автоматическая векторизация ГФДЗ: карта границ + карта типов -> полигоны, без ручной правки линий.

Вход — карты от сети (их считает gfdz_auto.py или gfdz_local.py):
  B  — вероятность границы на сетке 2 м (float32, H x W);
  K  — вероятности 11 типов угодий на сетке 4 м (NC x H/2 x W/2).
Порядок работы:
  1) порог границ с запасом по полноте (--hi/--lo), закрытие щелей, скелет и утолщение на 1 пиксель:
     линия толщиной 1 пиксель НЕ разделяет области (они протекают по диагонали);
  2) области между линиями -> заготовки полигонов; тип голосованием пикселей по площади;
  3) линия «затягивается» в ближайшую область, поэтому у соседей появляется настоящая общая граница;
  4) склейка соседей одного типа через слабую границу (--merge-p): сеть часто рисует границу там, где её нет;
  5) мелкие осколки (< --min-ha) присоединяются к соседу с самой длинной общей границей;
  6) обрезка по контуру, упрощение, S_ha, EPSG:4326.

  python auto_polygons.py --karta папка --out папка [--contour контур.shp] [--min-ha 0.3] [--merge-p 0.45]
Обычно вызывается из gfdz_auto.py — там растр, модель, линии и полигоны считаются за один раз.
"""
import argparse, json, os, sys
import numpy as np, shapely, geopandas as gpd
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize
from rasterio.features import shapes as rio_shapes, rasterize
from pyproj import CRS
from affine import Affine

NC = 12; GROUND_M = 512.0
CL = ['Пашня', 'Сенокосы', 'Пастбища', 'Залежь', 'Иные сельскохозяйственные земли',
      'Производственные и хозяйственные центры', 'Защитные лесные насаждения',
      'Площади покрытые сельскохозяйственными лесами', 'Мелиоративные системы и сооружения',
      'Многолетние насаждения', 'Посторонние землепользования', 'Карьеры']


class _UF:
    """система непересекающихся множеств для склейки областей"""
    def __init__(s, n): s.p = np.arange(n, dtype=np.int64)
    def find(s, x):
        p = s.p
        while p[x] != x: p[x] = p[p[x]]; x = p[x]
        return x
    def union(s, a, b):
        a, b = s.find(a), s.find(b)
        if a != b: s.p[max(a, b)] = min(a, b)


def _drop_small(m, n):
    """убрать объекты меньше n пикселей"""
    lab, k = ndi.label(m)
    if k == 0: return m
    sz = np.bincount(lab.ravel()); keep = sz >= n; keep[0] = False
    return keep[lab]


def bridge_gaps(sk, max_px=10):
    """достраивает концы линий до ближайшей другой линии в пределах max_px пикселей:
    закрывает разрывы в узлах и на пунктирных участках, которые сеть не восстановила"""
    from scipy.spatial import cKDTree
    if max_px <= 0 or not sk.any(): return sk
    k = np.ones((3, 3), np.uint8); k[1, 1] = 0
    nb = ndi.convolve(sk.astype(np.uint8), k, mode='constant')
    end = sk & (nb == 1)
    if not end.any(): return sk
    pts = np.column_stack(np.nonzero(sk)).astype(np.float32)       # (row, col)
    tree = cKDTree(pts)
    ep = np.column_stack(np.nonzero(end)).astype(np.float32)
    d, idx = tree.query(ep, k=min(24, len(pts)))
    out = sk.copy(); joined = 0
    for i in range(len(ep)):
        for dist, j in zip(np.atleast_1d(d[i]), np.atleast_1d(idx[i])):
            if dist > max_px: break
            ty, tx = pts[j]
            if max(abs(ty - ep[i][0]), abs(tx - ep[i][1])) <= 3: continue   # это своя же линия
            n = max(2, int(dist) + 1)
            for t in np.linspace(0, 1, n):
                out[int(round(ep[i][0] + (ty - ep[i][0]) * t)), int(round(ep[i][1] + (tx - ep[i][1]) * t))] = True
            joined += 1; break
    return out if joined else sk


def boundary_mask(B, hi=0.1, lo=0.05, close=1, min_obj=20, bridge=10):
    """маска линий реза: гистерезис, закрытие щелей, скелет 1 пиксель, достройка концов, утолщение до 3 пикселей"""
    m = apply_hysteresis_threshold(B, lo, hi)
    if close: m = ndi.binary_closing(m, iterations=int(close))
    if min_obj: m = _drop_small(m, int(min_obj))
    m = skeletonize(m)
    if bridge: m = bridge_gaps(m, bridge)
    # 2, а не 1: в местах стыка скелет оставляет однопиксельную щель, и через неё соседние
    # поля сливаются в один блок на десятки полей (проверено замером: 47 областей с блоком -> 63 без блока)
    return ndi.binary_dilation(m, iterations=2)


def fill_nearest(lab):
    """пиксели линий отдаём ближайшей области: соседи начинают касаться, общая граница считается честно"""
    if not (lab == 0).any(): return lab
    idx = ndi.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    return lab[idx[0], idx[1]]


def adjacency(lab, B):
    """пары соседних областей: ключ = lo*(n+1)+hi -> (длина общей границы в пикселях, средняя вероятность линии)"""
    n = int(lab.max()); out = {}
    for A, C, WA, WC in ((lab[:-1, :], lab[1:, :], B[:-1, :], B[1:, :]),
                         (lab[:, :-1], lab[:, 1:], B[:, :-1], B[:, 1:])):
        m = (A > 0) & (C > 0) & (A != C)
        if not m.any(): continue
        a = A[m].astype(np.int64); c = C[m].astype(np.int64); w = (WA[m] + WC[m]) * 0.5
        k = np.minimum(a, c) * (n + 1) + np.maximum(a, c)
        uk, inv = np.unique(k, return_inverse=True)
        cnt = np.bincount(inv); s = np.bincount(inv, weights=w)
        for kk, cc, ss in zip(uk.tolist(), cnt.tolist(), s.tolist()):
            L, S = out.get(kk, (0, 0.0)); out[kk] = (L + cc, S + ss)
    return out


def hard_classes(K, H, W, nc=NC, band=800, win=5):
    """карта типов (2 м): сглаживание вероятностей, argmax и уверенность (доля лучшего класса).
    win — окно сглаживания, пикселей: 5 для типа полигона, 15+ для разреза (устойчивость к шуму классов)"""
    cls = np.zeros((H, W), np.uint8); cf = np.zeros((H, W), np.float32)
    for r in range(0, H, band):
        b = min(r + band, H); sub = []
        for i in range(nc):
            ks = np.kron(K[i, r // 2:(b + 1) // 2 + 1].astype(np.float32), np.ones((2, 2), np.float32))[:b - r, :W]
            if ks.shape[1] < W: ks = np.pad(ks, ((0, 0), (0, W - ks.shape[1])), mode='edge')
            sub.append(ndi.uniform_filter(ks, win))
        st = np.stack(sub)
        cls[r:b] = st.argmax(0).astype(np.uint8) + 1
        cf[r:b] = st.max(0)
    return cls, cf


def label_types(lab, cls, n, nc=NC, band=800):
    """тип и уверенность каждой области по голосованию пикселей"""
    H, W = lab.shape
    votes = np.zeros((nc + 1, n + 1), np.int64)
    for r in range(0, H, band):
        b = min(r + band, H); idx = lab[r:b].ravel().astype(np.int64); c = cls[r:b].ravel().astype(np.int64)
        m = idx > 0
        if m.any():
            votes += np.bincount(c[m] * (n + 1) + idx[m], minlength=(nc + 1) * (n + 1)).reshape(nc + 1, n + 1)
    tot = votes.sum(0)
    tip = votes[1:].argmax(0) + 1
    conf = np.where(tot > 0, votes[tip, np.arange(n + 1)] / np.maximum(tot, 1), 0.0)
    return tip, conf


def _relabel(lab, uf, n):
    roots = np.array([uf.find(i) for i in range(n + 1)])
    _, rid = np.unique(roots[1:], return_inverse=True)
    return np.where(lab > 0, rid[roots[lab] - 1] + 1, 0).astype(np.int32)


def auto_polygons(B, K, T, geo, crs, contour=None, hi=0.1, lo=0.05, merge_p=0.0, min_ha=0.1,
                  close=1, min_obj=20, simplify_m=0.5, px_m2=None, split_type=True, split_conf=0.55,
                  min_split_ha=1.0, split_win=15, bridge=10, log=print):
    """B, K, T, geo — как из gfdz_local.predict; crs — СК растра; contour — shapely в СК растра.
    Возвращает GeoDataFrame полигонов в EPSG:4326."""
    xa, ya, cx, cy = geo; H, W = B.shape
    aff = T * Affine.translation(xa, ya) * Affine.scale(1 / cx, 1 / cy)
    cut = boundary_mask(B, hi, lo, close, min_obj, bridge)
    if contour is not None:
        # без этого крайние поля сливаются с пустым кольцом за контуром в один полигон на всю карту
        ins = rasterize([(contour, 1)], out_shape=(H, W), transform=aff, fill=0) > 0
        cut = cut | ~ins
        log('  за контуром всё считается разрезом (крайние поля не слипаются с внешним кольцом)')
    lab0, n = ndi.label(~cut)
    if n == 0: raise RuntimeError('Сеть не нашла ни одной границы: проверьте модель и растр (--lo пониже).')
    cls, cconf = hard_classes(K, H, W)
    lab = fill_nearest(lab0.astype(np.int32))
    log(f'  области между линиями: {n}')

    # 1) тип каждой области и разрез по смене типа: границу сеть могла не найти, но два поля разных типов — не одно
    if px_m2: pa = float(px_m2)
    elif crs.is_projected: pa = (abs(T.a) / cx) * (abs(T.e) / cy)
    else: pa = (GROUND_M / 256.0) ** 2
    cls_m, cf_m = hard_classes(K, H, W, win=split_win) if split_type else (cls, cconf)
    tip, conf = label_types(lab0, cls_m, n)
    if split_type:
        # режем по ТОЧНОЙ карте (спасает слипшиеся поля разных типов), а типы и склейку делаем по УСТОЙЧИВОЙ
        cls_s = np.where(cconf >= split_conf, cls, 0)   # где модель не уверена в типе — не режем
        key = lab.astype(np.int64) * (NC + 2) + cls_s.astype(np.int64)
        uniq, inv = np.unique(key, return_inverse=True)
        piece = (inv.reshape(H, W) + 1).astype(np.int32)
        parent = (uniq // (NC + 2)).astype(np.int32)     # к какой исходной области относится кусок
        if min_split_ha > 0:
            ar = np.bincount(piece.ravel(), minlength=len(uniq) + 1)[1:] * pa / 1e4
            keep = ar >= min_split_ha                        # мелкий кусок — это шум классов, не новое поле
            newid = np.where(keep, np.arange(1, len(uniq) + 1) + n, parent)
            lab = newid[piece - 1].astype(np.int32)
        else:
            lab = (piece + n).astype(np.int32)
        _, rid = np.unique(lab, return_inverse=True)
        lab = (rid.reshape(H, W) + 1).astype(np.int32); n = int(lab.max())
        tip, conf = label_types(lab, cls_m, n)
        log(f'  разрез по смене типа угодья: областей стало {n}')
    cls_txt = [CL[t - 1] if 1 <= t <= NC else '' for t in tip]

    # 2) склейка соседей одного типа через слабую границу
    merged = 0; uf = _UF(n + 1)
    for key, (L, S) in adjacency(lab, B).items():
        a, b = key // (n + 1), key % (n + 1)
        if a == 0 or b == 0 or a == b: continue
        if cls_txt[a] != cls_txt[b] or not cls_txt[a]: continue
        if S / max(L, 1) < merge_p and L >= 2:
            uf.union(a, b); merged += 1
    if merged:
        lab = _relabel(lab, uf, n); n = int(lab.max())
    log(f'  склейка однотипных соседей через слабую границу: {merged}')

    # 3) мелкие осколки -> соседу с самой длинной общей границей
    if min_ha > 0:
        for _ in range(8):
            area = np.bincount(lab.ravel(), minlength=n + 1) * pa / 1e4
            small = [i for i in range(1, n + 1) if area[i] < min_ha]
            if not small: break
            nb = {}
            for key, (L, _S) in adjacency(lab, B).items():
                a, b = key // (n + 1), key % (n + 1)
                if a == 0 or b == 0: continue
                nb.setdefault(a, []).append((L, b)); nb.setdefault(b, []).append((L, a))
            uf = _UF(n + 1); done = 0
            for i in small:
                cand = nb.get(i)
                if cand: uf.union(i, max(cand)[1]); done += 1
            if not done: break
            lab = _relabel(lab, uf, n); n = int(lab.max())
            log(f'  осколков < {min_ha} га присоединено: {done}; полигонов осталось {n}')

    # 4) финальные типы/уверенность по итоговым областям (по устойчивой карте типов)
    tip, conf = label_types(lab, cls_m, n)

    # 5) векторизация
    parts_by = {}
    for geom, v in rio_shapes(lab.astype(np.int32), mask=(lab > 0), transform=aff):
        k = int(v)
        if k < 1 or k > n: continue
        pg = shapely.geometry.shape(geom)
        if not pg.is_valid: pg = shapely.make_valid(pg)
        parts_by.setdefault(k, []).extend(p for p in shapely.get_parts(pg) if p.geom_type == 'Polygon' and not p.is_empty)
    rows = [(shapely.union_all(ps), k) for k, ps in parts_by.items() if ps]   # одна область — один полигон
    if not rows: raise RuntimeError('полигоны не получились (пустая маска границ)')
    g = gpd.GeoDataFrame({'GFDZ_N': [CL[tip[k] - 1] if 1 <= tip[k] <= NC else '' for _, k in rows],
                          'uverenn': [round(float(conf[k]), 2) for _, k in rows]},
                         geometry=[p for p, _ in rows], crs=crs)
    if contour is not None: g = gpd.clip(g, contour)
    utm = g.estimate_utm_crs() if crs.is_geographic else crs
    g = g.to_crs(utm)
    g['geometry'] = [shapely.make_valid(p).simplify(simplify_m, preserve_topology=True) if p is not None else p for p in g.geometry]
    g = g[g.geometry.notna() & ~g.is_empty]
    g['geometry'] = [p if p.geom_type == 'Polygon' else shapely.MultiPolygon([x for x in shapely.get_parts(p) if x.geom_type == 'Polygon']) for p in g.geometry]
    g['S_ha'] = (g.area / 1e4).round(3)
    if min_ha > 0: g = g[g.S_ha >= min_ha]
    g['FEATUREID'] = np.arange(1, len(g) + 1)
    g['Kolhoz'] = ''; g['MO'] = ''; g['Com_GFDZ'] = ''; g['Melio_type'] = ''
    g = g[['FEATUREID', 'GFDZ_N', 'Kolhoz', 'MO', 'S_ha', 'Com_GFDZ', 'Melio_type', 'uverenn', 'geometry']].reset_index(drop=True)
    return g.to_crs(4326)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--karta', required=True, help='папка результата gfdz_local.py (karta_granic.npz + karta_tipov.npz + karta_geo.json)')
    ap.add_argument('--out', required=True); ap.add_argument('--contour', default=None)
    ap.add_argument('--hi', type=float, default=0.6); ap.add_argument('--lo', type=float, default=0.4)
    ap.add_argument('--merge-p', type=float, default=0.4, help='границы слабее этого (0..1) между однотипными соседями считаются ошибкой сети')
    ap.add_argument('--min-ha', type=float, default=0.5)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.karta, 'karta_geo.json'))); crs = CRS.from_wkt(meta['crs'])
    bf = [p for p in (os.path.join(a.karta, 'karta_granic.npz'), os.path.join(a.karta, 'karta_granic.npy')) if os.path.exists(p)]
    if not bf: sys.exit('Нет karta_granic.npz в папке %s. Пересчитайте сеть с флагом --keep-boundary-map или пользуйтесь gfdz_auto.py.' % a.karta)
    B = (np.load(bf[0])['B'] if bf[0].endswith('.npz') else np.load(bf[0])).astype(np.float32)
    if B.max() > 1.5: B /= 255.0
    z = np.load(os.path.join(a.karta, 'karta_tipov.npz')); C = z['tip']; P = z['p'].astype(np.float32) / 255.0
    K = np.zeros((NC, C.shape[0], C.shape[1]), np.float32)
    for i in range(NC): K[i] = (C == i) * P
    T = Affine(*meta['transform']); geo = (meta['xa'], meta['ya'], meta['cx'], meta['cy'])
    contour = None
    if a.contour: contour = shapely.union_all(gpd.read_file(a.contour).to_crs(crs).geometry.values)
    g = auto_polygons(B, K, T, geo, crs, contour, a.hi, a.lo, a.merge_p, a.min_ha)
    g.to_file(os.path.join(a.out, 'poligony_auto.shp'), encoding='utf-8')
    print('Полигонов:', len(g), '->', os.path.join(a.out, 'poligony_auto.shp'))


if __name__ == '__main__':
    main()
