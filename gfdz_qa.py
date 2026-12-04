#!/usr/bin/env python3
"""Проверка оцифровки ГФДЗ по инструкции (неважно, кто оцифровывал: человек, программа или оба).

Что делает:
  1. приводит поля к схеме инструкции (FEATUREID, GFDZ_N, Kolhoz, MO, S_ha, Com_GFDZ, Melio_type),
     понимает старые/чужие названия полей (type, farm, district, comment, irrigate, area ...);
  2. проверяет названия угодий по списку инструкции (исправляет регистр/пробелы/известные синонимы);
  3. проверяет геометрию: невалидные, пустые, дубли, пересечения, дыры между полигонами,
     соседние полигоны одного типа (по инструкции их надо объединять), узкие щели-«огрехи»;
  4. проверяет атрибуты: пустые поля, единообразие Kolhoz/MO, Com_GFDZ у «Производственных и хозяйственных
     центров», Melio_type у мелиоративных систем и допустимые значения;
  5. пишет: <out>/<имя>_ispravlen.shp (приведённый к схеме, геометрия не меняется),
            <out>/QA_na_proverku.shp (+ .gpkg) — слой замечаний с кодом и описанием,
            <out>/otchet.txt — сводка.

Запуск:  python gfdz_qa.py --shp шейп.shp --out папка [--kolhoz "свх. Филатовский"] [--mo "Городской округ Сухой Лог"]
         [--raster растр.tif]   (необязательно: по растру отличаем дыры внутри карты от закрашенных чужих земель)
"""
import argparse, os, re, sys, glob
import numpy as np, pandas as pd, geopandas as gpd, shapely
from shapely import STRtree
from shapely.geometry import box

CLASSES = ['Пашня', 'Многолетние насаждения', 'Сенокосы', 'Пастбища', 'Залежь', 'Производственные и хозяйственные центры',
           'Защитные лесные насаждения', 'Площади покрытые сельскохозяйственными лесами', 'Иные сельскохозяйственные земли',
           'Мелиоративные системы и сооружения', 'Посторонние землепользования', 'Карьеры', 'Оленьи пастбища']
SYN = {'пастбище': 'Пастбища', 'мелиоративные системы': 'Мелиоративные системы и сооружения', 'мелиоративные системы и сооружение': 'Мелиоративные системы и сооружения',
       'посторонние землепользователи': 'Посторонние землепользования', 'сенокос': 'Сенокосы', 'залежи': 'Залежь',
       'защитные лесные насаждения (лесополосы)': 'Защитные лесные насаждения', 'лесополосы': 'Защитные лесные насаждения',
       'другие несельскохозяйственные угодья': 'Иные сельскохозяйственные земли'}   # последнее — допущение, помечается отдельным кодом
ASSUMED = {'другие несельскохозяйственные угодья'}
ALIAS = {'GFDZ_N': ['gfdz_n', 'type', 'tip', 'тип', 'угодье', 'ugodie', 'class', 'klass', 'vid'], 'Kolhoz': ['kolhoz', 'farm', 'khoz', 'хозяйство', 'колхоз'],
         'MO': ['mo', 'district', 'rayon', 'район', 'municip'], 'S_ha': ['s_ha', 'area', 'ploshad', 'площадь', 'sha'],
         'Com_GFDZ': ['com_gfdz', 'comment', 'com', 'коммент', 'комментарий'], 'Melio_type': ['melio_type', 'irrigate', 'melio', 'melioraciya', 'мелиорация'],
         'FEATUREID': ['featureid', 'fid', 'id', 'objectid']}
MELIO_OK = {'', 'Осушение', 'Орошение', 'Мелиорация'}


def norm(s):
    return re.sub(r'\s+', ' ', str(s)).strip()


def find_col(cols, key):
    low = {c.lower(): c for c in cols}
    for a in ALIAS[key]:
        if a in low: return low[a]
    return None


def read_any(path):
    for enc in (None, 'utf-8', 'cp1251'):
        try:
            g = gpd.read_file(path, encoding=enc) if enc else gpd.read_file(path)
            # проверка на «кракозябры»: если после чтения текстовые значения не содержат кириллицы вовсе, а есть символы вида Ï, Ð — пробуем cp1251
            txt = ' '.join(str(v) for c in g.columns if c != 'geometry' and g[c].dtype == object for v in g[c].dropna().head(50))
            if enc is None and re.search('[ÏÐÑÀ-ÿ]{3}', txt) and not re.search('[А-Яа-я]', txt): continue
            return g
        except Exception:
            continue
    return gpd.read_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--shp', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--kolhoz', default=''); ap.add_argument('--mo', default='')
    ap.add_argument('--raster', default=None); ap.add_argument('--min-hole-ha', type=float, default=0.02, help='минимальная дыра для отчёта, га')
    ap.add_argument('--tiny-ha', type=float, default=0.01, help='полигоны меньше этого — в слой «проверить» (вкрапления любой площади по инструкции допустимы)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rep = []
    def say(s=''): print(s, flush=True); rep.append(s)

    print('ЭТАП 1/4: читаю шейп и приводу поля к схеме инструкции', flush=True)
    g = read_any(a.shp); n0 = len(g)
    if g.crs is None: sys.exit('У шейпа нет системы координат.')
    say(f'Файл: {os.path.basename(a.shp)}; полигонов: {n0}; СК: {g.crs.to_string()}')
    if g.crs.to_epsg() != 4326: say('ВНИМАНИЕ: по инструкции файл должен быть в WGS-84 (EPSG:4326), перепроецировать его нельзя. Здесь СК другая — сообщите куратору/проверьте.')
    cols = [c for c in g.columns if c != 'geometry']
    src = {k: find_col(cols, k) for k in ALIAS}
    say('Соответствие полей: ' + ', '.join(f'{k} <- {v}' for k, v in src.items() if v) + ('; НЕ найдены: ' + ', '.join(k for k, v in src.items() if not v and k not in ('FEATUREID', 'S_ha')) if any(not v for k, v in src.items() if k not in ('FEATUREID', 'S_ha')) else ''))
    utm = g.estimate_utm_crs(); u = g.to_crs(utm)
    ga = u.area.values / 1e4
    G = list(u.geometry)   # геометрии в метрической СК: слой замечаний собирается только из них
    def col(k, default=''):
        return g[src[k]].astype(object).where(g[src[k]].notna(), None) if src[k] else pd.Series([None] * n0, index=g.index, dtype=object)
    raw_t = col('GFDZ_N'); Q = []
    def add(geom, code, txt, fid=-1, ha=None): Q.append(dict(geometry=geom, kod=code, opis=txt[:250], nom=int(fid), ga=None if ha is None else round(float(ha), 3)))

    # ---- названия угодий
    fixed, bad = [], 0
    for i, v in enumerate(raw_t):
        if v is None or norm(v) == '' or str(v) == 'nan': fixed.append(''); add(G[i], 'TIP_PUST', 'Не заполнен тип угодья (GFDZ_N)', i + 1, ga[i]); continue
        s = norm(v); m = {c.lower(): c for c in CLASSES}
        if s in CLASSES: fixed.append(s); continue
        if s.lower() in m: fixed.append(m[s.lower()]); continue
        if s.lower() in SYN:
            fixed.append(SYN[s.lower()])
            if s.lower() in ASSUMED: add(G[i], 'TIP_DOPUSHCH', f'Тип «{s}» заменён на «{SYN[s.lower()]}» по допущению — подтвердите', i + 1, ga[i])
            continue
        fixed.append(s); bad += 1; add(G[i], 'TIP_NEIZV', f'Тип «{s}» отсутствует в списке инструкции', i + 1, ga[i])
    changed = sum(1 for r, f in zip(raw_t, fixed) if r is not None and str(r) != f and f)
    say(f'Названия угодий: исправлено автоматически {changed}; не из списка инструкции {bad}; пустых {sum(1 for f in fixed if f == "")}')

    # ---- сборка приведённого слоя
    koz = col('Kolhoz').map(lambda v: '' if v is None else norm(v)); mo = col('MO').map(lambda v: '' if v is None else norm(v))
    com = col('Com_GFDZ').map(lambda v: '' if v is None else norm(v)); mel = col('Melio_type').map(lambda v: '' if v is None else norm(v))
    if src['Melio_type'] and set(mel.unique()) <= {'', 'Да', 'да', 'Нет', 'нет'}: mel = mel.map(lambda v: 'Мелиорация' if v.lower() == 'да' else '')
    if a.kolhoz: empty = (koz == ''); koz = koz.where(~empty, a.kolhoz); say(f'Kolhoz: пустых {int(empty.sum())} заполнено значением «{a.kolhoz}»')
    if a.mo: empty = (mo == ''); mo = mo.where(~empty, a.mo); say(f'MO: пустых {int(empty.sum())} заполнено значением «{a.mo}»')
    out = gpd.GeoDataFrame({'FEATUREID': np.arange(1, n0 + 1), 'GFDZ_N': fixed, 'Kolhoz': koz.values, 'MO': mo.values, 'S_ha': np.round(ga, 3),
                            'Com_GFDZ': com.values, 'Melio_type': mel.values}, geometry=g.geometry.values, crs=g.crs)
    P = list(u.geometry)

    print('ЭТАП 2/4: проверяю геометрию (пересечения, дыры, соседи одного типа)', flush=True)
    inv = [i for i, p in enumerate(P) if p is None or p.is_empty or not p.is_valid]
    for i in inv: add(G[i], 'GEOM_NEVALID', 'Пустая или невалидная геометрия: ' + (shapely.is_valid_reason(P[i]) if P[i] is not None and not P[i].is_empty else 'пустая'), i + 1, ga[i])
    say(f'Невалидных/пустых геометрий: {len(inv)}')
    Pv = [p if (p is not None and not p.is_empty and p.is_valid) else shapely.make_valid(p) if p is not None and not p.is_empty else shapely.Polygon() for p in P]
    wk = {}; dup = 0
    for i, p in enumerate(Pv):
        k = p.normalize().wkb
        if k in wk: dup += 1; add(G[i], 'DUBL', f'Полный дубль полигона {wk[k] + 1}', i + 1, ga[i])
        else: wk[k] = i
    say(f'Точных дублей: {dup}')
    T = STRtree(Pv); ov = []; same_nb = {}
    for i, p in enumerate(Pv):
        for j in T.query(p, predicate='intersects'):
            if j <= i: continue
            x = p.intersection(Pv[j])
            if x.area > 1.0: add(shapely.set_precision(x, 1e-9), 'PERESECH', f'Пересечение полигонов {i + 1} и {j + 1} ({fixed[i]} / {fixed[j]})', i + 1, x.area / 1e4); ov.append(x.area)
            elif x.length > 1.0 and fixed[i] == fixed[j] and fixed[i] != '':
                same_nb[(i, j)] = x.length
    say(f'Пересечений >1 м²: {len(ov)}, суммарно {sum(ov) / 1e4:.2f} га')
    # соседи одного типа: по инструкции объединять. Если у них разный Kolhoz/Melio_type/комментарий (склад и ферма, загон и гараж) — это осознанное разделение, не ошибка
    mg = 0
    for (i, j), L in same_nb.items():
        if out.Melio_type.iloc[i] == out.Melio_type.iloc[j] and out.Kolhoz.iloc[i] == out.Kolhoz.iloc[j] and out.Com_GFDZ.iloc[i].lower() == out.Com_GFDZ.iloc[j].lower():
            add(shapely.unary_union([Pv[i], Pv[j]]), 'OBJEDINIT', f'Соседние полигоны {i + 1} и {j + 1} одного типа «{fixed[i]}», общая граница {L:.0f} м: объединить, если не разделены объектом', i + 1, (ga[i] + ga[j])); mg += 1
    say(f'Соседей одного типа с одинаковым комментарием и общей границей >1 м (кандидаты на объединение): {mg}')
    U = shapely.union_all(Pv); parts = U.geoms if U.geom_type == 'MultiPolygon' else [U]
    holes = [shapely.Polygon(r) for q in parts for r in q.interiors]
    r = None
    if a.raster:
        import rasterio
        from rasterio.windows import Window
        from rasterio.features import rasterize
        r = rasterio.open(a.raster)
    cnt = 0; hs = 0.0; outside = 0
    for h in holes:
        if h.area < a.min_hole_ha * 1e4: continue
        black = None
        if r is not None:
            hg = gpd.GeoSeries([h], crs=utm).to_crs(r.crs).iloc[0]; bb = hg.bounds; c0, r1 = ~r.transform * (bb[0], bb[1]); c1, r0 = ~r.transform * (bb[2], bb[3])
            c0, r0, c1, r1 = int(max(c0, 0)), int(max(min(r0, r1), 0)), int(min(c1 + 1, r.width)), int(min(max(r0, r1) + 1, r.height))
            if c1 - c0 >= 2 and r1 - r0 >= 2:
                arr = r.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)); tf = r.window_transform(Window(c0, r0, c1 - c0, r1 - r0)); m = rasterize([(hg, 1)], out_shape=arr.shape, transform=tf).astype(bool)
                if m.sum() >= 4: black = float((arr[m] == 0).mean() if (arr == 0).mean() < 0.5 else (arr[m] > 0).mean())
        if black is not None and black > 0.6: outside += 1; continue   # залито чёрным: вне карты
        add(h, 'DYRA', 'Дыра между полигонами — не оцифровано' + ('' if black is None else f' (доля чернил на растре {black:.2f})'), -1, h.area / 1e4); cnt += 1; hs += h.area / 1e4
    say(f'Дыр внутри объединения ≥{a.min_hole_ha} га: {cnt}, суммарно {hs:.1f} га' + (f' (ещё {outside} закрашенных вне карты пропущено)' if outside else '') + ('' if r is not None else ' (растр не указан: чужие закрашенные земли отдельно не отфильтрованы)'))
    tiny = 0
    for i in range(n0):
        if ga[i] < a.tiny_ha: add(G[i], 'MELKIJ', f'Площадь {ga[i]:.4f} га < {a.tiny_ha} га: вкрапление или огрех (вкрапления любой площади по инструкции оцифровывают, огрехи нет)', i + 1, ga[i]); tiny += 1
    say(f'Очень мелких полигонов (< {a.tiny_ha} га): {tiny}')

    print('ЭТАП 3/4: проверяю атрибуты', flush=True)
    kk = out.Kolhoz.value_counts(); mm = out.MO.value_counts()
    say('Kolhoz: ' + '; '.join(f'«{k}» — {v}' for k, v in kk.items())); say('MO: ' + '; '.join(f'«{k}» — {v}' for k, v in mm.items()))
    if len(kk) > 1 or '' in kk.index:
        main_k = kk.index[0]
        for i in np.nonzero(out.Kolhoz.values != main_k)[0]: add(G[i], 'KOLHOZ', f'Kolhoz «{out.Kolhoz.iloc[i]}» отличается от основного «{main_k}»' if out.Kolhoz.iloc[i] else 'Kolhoz пустой', i + 1, ga[i])
    for i in np.nonzero(out.MO.values == '')[0]: add(G[i], 'MO_PUSTO', 'MO (муниципальный район) пустое', i + 1, ga[i])
    pxc = np.nonzero((out.GFDZ_N.values == 'Производственные и хозяйственные центры') & (out.Com_GFDZ.values == ''))[0]
    for i in pxc: add(G[i], 'KOMM_PHC', 'У «Производственных и хозяйственных центров» должна быть подпись объекта со схемы в Com_GFDZ', i + 1, ga[i])
    say(f'«Производственные и хозяйственные центры» без подписи: {len(pxc)}')
    badm = np.nonzero(~out.Melio_type.isin(MELIO_OK))[0]
    for i in badm: add(G[i], 'MELIO_ZNACH', f'Melio_type «{out.Melio_type.iloc[i]}» — допустимо только Осушение / Орошение (или Мелиорация, если направление не определить)', i + 1, ga[i])
    mc = np.nonzero((out.GFDZ_N.values == 'Мелиоративные системы и сооружения') & (out.Melio_type.values == ''))[0]
    for i in mc: add(G[i], 'MELIO_KANAL', 'У мелиоративной системы/канала обязательно должен быть тип мелиорации (Осушение/Орошение)', i + 1, ga[i])
    say(f'Мелиоративных систем без Melio_type: {len(mc)}; недопустимых значений Melio_type: {len(badm)}')
    rk = np.nonzero((out.Com_GFDZ.str.lower().str.startswith('рск')) & (out.GFDZ_N.values != 'Производственные и хозяйственные центры'))[0]
    for i in rk: add(G[i], 'KOMM_RSK', 'Комментарий «рск.» (раскорчёвки): по инструкции раскорчёвки игнорируются — проверьте, не выделен ли лишний полигон', i + 1, ga[i])
    say(f'Комментарий «рск.» вне ПХЦ: {len(rk)}')
    say('Площади по типам, га: ' + '; '.join(f'{k} — {v:.0f}' for k, v in out.groupby('GFDZ_N').S_ha.sum().sort_values(ascending=False).items()))

    print('ЭТАП 4/4: сохраняю результат', flush=True)
    name = os.path.splitext(os.path.basename(a.shp))[0]
    safe = re.sub(r'[^0-9A-Za-zА-Яа-яЁё_]+', '_', name) or 'shape'
    out.to_file(os.path.join(a.out, safe + '_ispravlen.shp'), encoding='utf-8')
    qa = gpd.GeoDataFrame(Q, geometry='geometry', crs=utm).to_crs(4326) if Q else gpd.GeoDataFrame({'kod': [], 'opis': [], 'nom': [], 'ga': []}, geometry=[], crs=4326)
    qa = qa[~qa.geometry.is_empty]
    if len(qa):
        # в шейпфайл годится только один тип: приводим всё к мультиполигонам (в .gpkg пишем как есть)
        qs = qa.copy(); qs['geometry'] = [shapely.MultiPolygon([shapely.Polygon(p.exterior, p.interiors)]) if p.geom_type == 'Polygon' else shapely.MultiPolygon([q for q in shapely.get_parts(p) if q.geom_type == 'Polygon']) for p in qs.geometry]
        qs = qs[~qs.geometry.is_empty]
        if len(qs): qs.to_file(os.path.join(a.out, 'QA_na_proverku.shp'), encoding='utf-8')
        qa.to_file(os.path.join(a.out, 'QA_na_proverku.gpkg'), driver='GPKG', layer='QA')
    say(''); say('ИТОГО замечаний по кодам: ' + ', '.join(f'{k} — {v}' for k, v in qa.kod.value_counts().items()) if len(qa) else 'Замечаний нет.')
    with open(os.path.join(a.out, 'otchet.txt'), 'w', encoding='utf-8') as f: f.write('\n'.join(rep))
    print('Готово. Результат:', a.out, flush=True)


if __name__ == '__main__': main()
