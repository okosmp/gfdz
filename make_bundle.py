#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Небольшой комплект для пересылки: кроп растра + оцифровка одним GeoPackage.

Обходит лимит вложений: получаются ДВА файла (crop.tif и crop.gpkg) вместо шейпа из пяти файлов,
и оба обычно весят десятки-сотни килобайт — 1-битная карта сжимается отлично.

  python make_bundle.py --raster карта.tif --shp колхоз.shp --out папка_комплекта
  python make_bundle.py --raster карта.tif --shp колхоз.shp --out ... --km 1.5 --center "401200,6119500"

Без --center берётся центр оцифровки. --km — сторона квадрата в километрах (по умолчанию 2).
Пишет: <out>/crop.tif (та же СК и разрешение), <out>/crop.gpkg (слой poligony, поля как были),
       <out>/README.txt с координатами кропа — чтобы я знал, куда он вставлен в полную карту.
"""
import argparse, os
import numpy as np, rasterio, geopandas as gpd, shapely
from rasterio.windows import Window
from rasterio.transform import array_bounds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raster', required=True); ap.add_argument('--shp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--km', type=float, default=2.0, help='сторона квадрата, км')
    ap.add_argument('--center', default=None, help='центр кропа в СК растра: "x,y"')
    ap.add_argument('--no-compress', action='store_true', help='не сжимать растр (по умолчанию deflate)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    src = rasterio.open(a.raster); g = gpd.read_file(a.shp)
    if src.crs is None or g.crs is None: raise SystemExit('у растра или шейпа нет системы координат')
    g = g.to_crs(src.crs)

    if a.center:
        cx, cy = [float(v) for v in a.center.replace(';', ',').split(',')]
    else:
        b = g.total_bounds; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if src.crs.is_geographic:
        dx = a.km / 111.32; dy = a.km / 110.57
    else:
        dx = dy = a.km * 1000.0
    left, right, bottom, top = cx - dx / 2, cx + dx / 2, cy - dy / 2, cy + dy / 2
    c0, r0 = src.index(left, top); c1, r1 = src.index(right, bottom)
    c0, r0 = max(c0, 0), max(r0, 0); c1, r1 = min(c1, src.width), min(r1, src.height)
    if c1 - c0 < 8 or r1 - r0 < 8: raise SystemExit('кроп пустой: проверьте --center/--km')
    win = Window(c0, r0, c1 - c0, r1 - r0)
    arr = src.read(window=win); tr = src.window_transform(win)
    prof = dict(driver='GTiff', height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=arr.dtype.name,
                crs=src.crs, transform=tr, compress=None if a.no_compress else 'deflate')
    tif = os.path.join(a.out, 'crop.tif')
    with rasterio.open(tif, 'w', **prof) as d: d.write(arr)

    cb = array_bounds(arr.shape[1], arr.shape[2], tr)
    box = shapely.geometry.box(cb[0], cb[1], cb[2], cb[3])
    sub = g[g.intersects(box)].copy()
    sub['geometry'] = sub.geometry.intersection(box)
    sub = sub[~sub.is_empty & sub.geometry.notna()]
    gpkg = os.path.join(a.out, 'crop.gpkg')
    sub.to_file(gpkg, layer='poligony', driver='GPKG', encoding='utf-8')

    with open(os.path.join(a.out, 'README.txt'), 'w', encoding='utf-8') as f:
        f.write('Кроп карты %s\n' % os.path.basename(a.raster))
        f.write('СК: %s\n' % src.crs.to_string())
        f.write('Кроп в пикселях полной карты: столбцы %d..%d, строки %d..%d (размер %d x %d px)\n' % (c0, c1, r0, r1, c1 - c0, r1 - r0))
        f.write('Кроп в координатах: %.3f..%.3f x %.3f..%.3f\n' % (cb[0], cb[2], cb[1], cb[3]))
        f.write('Полигонов в оцифровке (обрезано по кропу): %d\n' % len(sub))
    for p in (tif, gpkg, os.path.join(a.out, 'README.txt')):
        print('%-28s %7.0f КБ' % (os.path.basename(p), os.path.getsize(p) / 1024))
    print('полигонов в комплекте:', len(sub), '| всего в файле:', len(g))


if __name__ == '__main__':
    main()
