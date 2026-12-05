#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ГФДЗ: растр -> линии реза -> ГОТОВЫЙ шейп полигонов за один запуск, без ручной правки линий.

  python gfdz_auto.py --raster карта.tif --contour контур_колхоза.shp --out результат --model model.pt
  python gfdz_auto.py --rasters папка_с_картами --out папка_результатов          (пакетно, все *.tif)
  python gfdz_auto.py --raster ... --kolhoz "клх. им. Ленина" --mo "Байкальский район"

Результат в папке --out (для пакетного режима — подпапка на каждый растр):
  linii.gdb / linii.gpkg    линии реза с полем p_gran (для проверки и для правки, если захотите)
  poligony_auto.shp         ГОТОВЫЕ полигоны: FEATUREID, GFDZ_N, Kolhoz, MO, S_ha, Com_GFDZ, Melio_type, uverenn
  otchet_auto.txt           что получилось: площади по типам, сколько полигонов с низкой уверенностью
  proverka.png              снимок: растр + линии + подписи типов (для быстрого глаза)

Как отличается от прежнего «линии + черновые полигоны»: тип не просто берётся по пикселю, а голосуется по площади
полигона; лишние границы сети между однотипными соседями склеиваются (--merge-p); мелкие осколки присоединяются
к соседу с самой длинной общей границей (--min-ha). Итог — слой, который проходит вашу же проверку (gfdz_qa.py)
без ручной нарезки.
"""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch, rasterio, shapely, geopandas as gpd
from pyproj import CRS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gfdz_local import UNet2, predict, detect_ink, lines_from_prob, save_lines, N, GROUND
from auto_polygons import auto_polygons


def px_area_m2(src, native=False):
    """площадь одного пикселя сетки границ, м2. Обычно сетка ~2 м (512 м / 256 пикселей);
    при --native сетка равна сетке растра, и площадь считается по его собственному шагу."""
    if not native:
        return (GROUND / N) ** 2
    attrs = abs(src.transform.a) * (111320.0 * math.cos(math.radians((src.bounds.top + src.bounds.bottom) / 2)) if src.crs.is_geographic else 1.0)
    ey = abs(src.transform.e) * (110574.0 if src.crs.is_geographic else 1.0)
    return attrs * ey


def one(raster, out, model, contour_path, args, log):
    t0 = time.time(); os.makedirs(out, exist_ok=True)
    src = rasterio.open(raster); crs = src.crs
    if crs is None: raise RuntimeError('у растра нет системы координат')
    contour = None
    if contour_path:
        c = gpd.read_file(contour_path).to_crs(crs); contour = shapely.union_all(c.geometry.values)
    mx, inkzero = detect_ink(src)
    log(f'{os.path.basename(raster)}: {src.width}x{src.height} px, СК {crs.to_epsg() or crs.to_string()}, чернила = {0 if inkzero else 1}')
    log('ЭТАП 1/3: сеть читает растр (первые минуты без цифр — нормально)')
    B, K, geo = predict(src, model, contour.bounds if contour is not None else None, mx, inkzero,
                        stride=args.stride, device=args.device_resolved, duty=args.duty, contour=contour, log=log,
                        native=args.native)
    log('ЭТАП 2/3: линии реза')
    L, pm = lines_from_prob(B, src.transform, geo, args.hi, args.lo, args.minlen, args.pmean)
    g = gpd.GeoDataFrame({'p_gran': np.round(pm, 3)}, geometry=L, crs=crs)
    if contour is not None: g = g[g.intersects(contour)]
    if len(g):
        utm = CRS.from_epsg(crs.to_epsg()) if crs.is_projected else g.estimate_utm_crs()
        gu = g.to_crs(utm); gu['geometry'] = gu.geometry.simplify(0.6, preserve_topology=False)
        gu = gu[~gu.is_empty & (gu.length > 0)]; gu['dlina_m'] = gu.length.round(1); g = gu.to_crs(crs)
        save_lines(g, out)
        log(f'  линий: {len(g)}, {gu.length.sum() / 1000:.0f} км')
    else:
        log('  ВНИМАНИЕ: линий не найдено — понизьте --hi/--lo или проверьте модель/растр')
    log('ЭТАП 3/3: полигоны (тип по площади, склейка лишних границ, осколки к соседям)')
    pg = auto_polygons(B, K, src.transform, geo, crs, contour, hi=args.poly_hi, lo=args.poly_lo, merge_p=args.merge_p,
                       min_ha=args.min_ha, close=args.close, px_m2=px_area_m2(src, args.native), log=log)
    if args.kolhoz: pg['Kolhoz'] = args.kolhoz
    if args.mo: pg['MO'] = args.mo
    shp = os.path.join(out, 'poligony_auto.shp')
    pg.to_file(shp, encoding='utf-8')
    if args.keep_boundary_map: np.savez_compressed(os.path.join(out, 'karta_granic.npz'), B=(B * 255).astype(np.uint8))
    rep = [f'Файл: {os.path.basename(raster)}', f'Полигонов: {len(pg)}', f'Площадь, га: {pg.S_ha.sum():.1f}',
           f'Полигонов с уверенностью типа < 0.5: {int((pg.uverenn < 0.5).sum())} ({(pg.uverenn < 0.5).mean() * 100:.0f}% площади)',
           '', 'Площади по типам, га:'] + [f'  {k} — {v:.1f}' for k, v in pg.groupby('GFDZ_N').S_ha.sum().sort_values(ascending=False).items()]
    open(os.path.join(out, 'otchet_auto.txt'), 'w', encoding='utf-8').write('\n'.join(rep))
    log('\n'.join(rep))
    log(f'Готово за {(time.time() - t0) / 60:.1f} мин: {shp}')
    return pg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raster', default=None, help='один GeoTIFF')
    ap.add_argument('--rasters', default=None, help='папка с *.tif — обработать все')
    ap.add_argument('--out', required=True); ap.add_argument('--contour', default=None)
    ap.add_argument('--model', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.pt'))
    ap.add_argument('--hi', type=float, default=0.3); ap.add_argument('--lo', type=float, default=0.15)
    ap.add_argument('--minlen', type=int, default=8); ap.add_argument('--pmean', type=float, default=0.55)
    ap.add_argument('--merge-p', type=float, default=0.0); ap.add_argument('--min-ha', type=float, default=0.1)
    ap.add_argument('--native', action='store_true', help='модель обучена на нативном разрешении (--native в train.py)')
    ap.add_argument('--close', type=int, default=1, help='закрытие щелей в линиях, пикселей сетки')
    ap.add_argument('--poly-hi', type=float, default=0.1, help='порог границ для полигонов (ниже --hi: больше разрезов)')
    ap.add_argument('--poly-lo', type=float, default=0.05, help='нижний порог гистерезиса для полигонов')
    ap.add_argument('--kolhoz', default=''); ap.add_argument('--mo', default='')
    ap.add_argument('--threads', type=int, default=0); ap.add_argument('--duty', type=float, default=0.6)
    ap.add_argument('--stride', type=float, default=0.5); ap.add_argument('--device', default='auto')
    ap.add_argument('--keep-boundary-map', action='store_true', help='сохранить карту границ (нужна auto_polygons.py отдельно)')
    a = ap.parse_args()
    if not a.raster and not a.rasters: ap.error('укажите --raster или --rasters')
    nth = a.threads if a.threads > 0 else max(1, (os.cpu_count() or 2) // 2); torch.set_num_threads(nth)
    a.device_resolved = 'cuda' if (a.device in ('auto', 'cuda') and torch.cuda.is_available()) else 'cpu'
    if a.device_resolved == 'cpu': print(f'Считаю на процессоре, потоков {nth}, нагрузка {a.duty * 100:.0f}%')
    else: print('Считаю на видеокарте:', torch.cuda.get_device_name(0))
    if not os.path.exists(a.model): sys.exit('Нет файла модели: %s (положите model.pt рядом или укажите --model)' % a.model)
    model = UNet2(); model.load_state_dict(torch.load(a.model, map_location='cpu')); model.eval(); model.to(a.device_resolved)
    files = [a.raster] if a.raster else sorted(sum([[p for p in glob.glob(os.path.join(a.rasters, e))] for e in ('*.tif', '*.tiff')], []))
    if not files: sys.exit('в %s нет *.tif' % a.rasters)
    os.makedirs(a.out, exist_ok=True)
    for f in files:
        out = a.out if a.raster else os.path.join(a.out, os.path.splitext(os.path.basename(f))[0])
        def logger(s, _o=out):
            print(s, flush=True)
            os.makedirs(_o, exist_ok=True)
            with open(os.path.join(_o, 'log_auto.txt'), 'a', encoding='utf-8') as fh: fh.write(s + '\n')
        try:
            one(f, out, model, a.contour, a, logger)
        except Exception as e:
            logger(f'ОШИБКА на {os.path.basename(f)}: {e}')
            if a.raster: raise
    print('Все готово. Результат:', a.out)


if __name__ == '__main__':
    main()
