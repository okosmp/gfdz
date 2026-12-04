#!/usr/bin/env python3
"""Нарезка полигонов по ВАШИМ линиям реза + тип угодья из карты сети.

Использование (после gfdz_local.py, который кладёт karta_tipov.npy и karta_geo.json в папку результата):
  python cut_by_lines.py --contour kolhoz.shp --lines linii_moi.shp --karta result_dir --out cut_out [--kolhoz "клх. им. Ленина"] [--mo "Байкальский район"] [--keep-all]
Линии можно взять из linii_utm.shp и подправить в ArcMap (удалить лишние, дорисовать недостающие). Контур — шейп колхоза (внешняя граница).
Результат cut_out/poligony_cut.shp (EPSG:4326): GFDZ_N (по большинству пикселей карты типов), Kolhoz, MO, S_ha, Com_GFDZ, Melio_type, uverenn (доля пикселей выбранного типа в полигоне).
По инструкции смежные полигоны одного типа объединяются; --keep-all это отключает (останутся все вырезанные части).
"""
import argparse, os, json, numpy as np, shapely, geopandas as gpd
from shapely.ops import polygonize, unary_union
from rasterio.features import rasterize
from rasterio.transform import Affine
from pyproj import CRS

def close_dangling(ls, cont, d):
    """Достраивает висячие концы линий (не касающиеся других линий) до ближайшей линии/контура, если до неё не дальше d (в единицах СК).
    Это настоящее подтягивание к сегменту, а не только к вершине. Возвращает объединённую геометрию с узлами."""
    from shapely.geometry import LineString, Point
    base=unary_union(ls+[cont.boundary]); parts=[l for l in shapely.get_parts(shapely.line_merge(base)) if l.geom_type=='LineString']
    tree=shapely.STRtree(parts); add=[]
    for i,l in enumerate(parts):
        for pt in (Point(l.coords[0]),Point(l.coords[-1])):
            near=[j for j in tree.query(pt.buffer(d)) if j!=i]
            if any(parts[j].distance(pt)<d*1e-3 for j in near): continue      # конец уже соединён
            if cont.boundary.distance(pt)<d*1e-3: continue
            best=None
            for j in near:
                dd=parts[j].distance(pt)
                if dd<=d and (best is None or dd<best[0]): best=(dd,j)
            if best:
                q=parts[best[1]].interpolate(parts[best[1]].project(pt)); add.append(LineString([pt,q]))
    return unary_union([base]+add)

def absorb(g, min_ha):
    """поглощает полигоны меньше min_ha соседом с самой длинной общей границей (как делает человек с мелкими осколками);
    g — GeoDataFrame в метрической СК с колонками GFDZ_N, uverenn"""
    geoms = list(g.geometry); typ = list(g.GFDZ_N); conf = list(g.uverenn); alive = [True]*len(geoms); lim = min_ha*1e4
    for _ in range(12):
        tree = shapely.STRtree(geoms); order = sorted([i for i,x in enumerate(geoms) if alive[i] and x.area < lim], key=lambda i: geoms[i].area); ch = 0
        for i in order:
            if not alive[i] or geoms[i].area >= lim: continue
            best = None
            for j in tree.query(geoms[i].buffer(0.5)):
                if j == i or not alive[j]: continue
                L = geoms[i].boundary.intersection(geoms[j]).length
                if L > 0 and (best is None or L > best[0]): best = (L, j)
            if best: geoms[best[1]] = unary_union([geoms[best[1]], geoms[i]]); alive[i] = False; ch += 1
        if not ch: break
    keep = [i for i in range(len(geoms)) if alive[i]]
    return gpd.GeoDataFrame({'GFDZ_N':[typ[i] for i in keep],'uverenn':[conf[i] for i in keep]}, geometry=[geoms[i] for i in keep], crs=g.crs)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contour',required=True); ap.add_argument('--lines',required=True); ap.add_argument('--karta',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--min-ha',type=float,default=0.3,help='осколки меньше этой площади (га) присоединяются к соседу с самой длинной общей границей; 0 = не присоединять'); ap.add_argument('--lines-layer',default=None,help='имя слоя, если линии лежат в .gdb/.gpkg (по умолчанию linii или первый слой)'); ap.add_argument('--kolhoz',default=''); ap.add_argument('--mo',default=''); ap.add_argument('--keep-all',action='store_true'); ap.add_argument('--snap',type=float,default=5.0,help='достроить висячие концы линий до ближайшей линии/границы, если не дальше, м (0 = не достраивать)')
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    meta=json.load(open(os.path.join(a.karta,'karta_geo.json'))); crs=CRS.from_wkt(meta['crs']); T=Affine(*meta['transform']); xa,ya,cx,cy=meta['xa'],meta['ya'],meta['cx'],meta['cy']; CL=meta['classes']
    zf=os.path.join(a.karta,'karta_tipov.npz')
    if os.path.exists(zf): z=np.load(zf); C=z['tip']; P=z['p']
    else: C=np.load(os.path.join(a.karta,'karta_tipov.npy')); P=np.load(os.path.join(a.karta,'karta_tipov_p.npy'))
    H,W=C.shape
    if a.lines_layer is None and a.lines.lower().endswith(('.gdb','.gpkg')):
        import pyogrio; ls=[x[0] for x in pyogrio.list_layers(a.lines)]; a.lines_layer='linii' if 'linii' in ls else ls[0]; print('Слой линий:',a.lines_layer)
    cont=shapely.union_all(shapely.make_valid(gpd.read_file(a.contour).to_crs(crs).geometry.values)); lines=(gpd.read_file(a.lines,layer=a.lines_layer) if a.lines_layer else gpd.read_file(a.lines)).to_crs(crs)
    utm=gpd.GeoSeries([cont],crs=crs).estimate_utm_crs() if crs.is_geographic else crs
    # режем в метрической СК (UTM): 1) сливаем почти совпадающие рёбра (0.5 м), 2) достраиваем висячие концы до --snap м
    cu=gpd.GeoSeries([cont],crs=crs).to_crs(utm).iloc[0]; lu=[l for l in lines.to_crs(utm).geometry if not l.is_empty]
    U=unary_union(lu+[cu.boundary]); U=unary_union(shapely.snap(U,U,0.5))
    if a.snap>0: U=close_dangling([x for x in shapely.get_parts(U) if x.geom_type=='LineString'],cu,a.snap)
    # лицо polygonize может лишь частично лежать в контуре (линия выходит за границу) -> обрезаем по контуру
    polys_u=[]
    for face in polygonize(U):
        if not face.intersects(cu): continue
        if cu.contains(face) or face.difference(cu).area<1.0:   # лицо внутри контура (допуск 1 м2) - не трогаем
            if cu.contains(face.representative_point()): polys_u.append(face)
            continue
        cl=shapely.make_valid(face.intersection(cu))            # лицо частично за контуром - обрезаем
        polys_u.extend(x for x in shapely.get_parts(cl) if x.geom_type=='Polygon' and x.area>=1.0)
    cov=sum(x.area for x in polys_u)/cu.area if cu.area else 0
    print('Покрытие контура вырезанными частями: %.4f%% (контур %.2f га)'%(cov*100,cu.area/1e4))
    if cov<0.995: print('ВНИМАНИЕ: часть контура не покрыта (%.2f га) - проверьте линии/контур'%((1-cov)*cu.area/1e4))
    polys=list(gpd.GeoSeries(polys_u,crs=utm).to_crs(crs).geometry)
    print('вырезано частей:',len(polys))
    inv=~T
    def px(p):  # полигон -> пиксели карты типов (шаг 2 от сетки границ)
        cs=[(( (inv*(x,y))[0]-xa)*cx/2, ((inv*(x,y))[1]-ya)*cy/2) for x,y in p.exterior.coords]; return shapely.Polygon(cs)
    rows=[]; nout=0
    for p in polys:
        q=px(p); minx,miny,maxx,maxy=q.bounds; c0,c1,r0,r1=max(int(minx)-1,0),min(int(maxx)+2,W),max(int(miny)-1,0),min(int(maxy)+2,H)
        if c1<=c0 or r1<=r0: rows.append((p,'Иные сельскохозяйственные земли',0.0)); nout+=1; continue
        m=rasterize([(q,1)],out_shape=(r1-r0,c1-c0),transform=Affine(1,0,c0,0,1,r0)).astype(bool)
        if m.sum()==0: rc=min(max(int(q.centroid.y),0),H-1); cc=min(max(int(q.centroid.x),0),W-1); k=int(C[rc,cc]); rows.append((p,CL[k],float(P[rc,cc])/255)); continue
        v=C[r0:r1,c0:c1][m]; cnt=np.bincount(v,minlength=len(CL)); k=int(cnt.argmax()); rows.append((p,CL[k],float(cnt[k])/cnt.sum()))
    if nout: print('ВНИМАНИЕ: %d частей вне карты типов помечены "Иные сельскохозяйственные земли" (uverenn=0)'%nout)
    g=gpd.GeoDataFrame({'GFDZ_N':[r[1] for r in rows],'uverenn':[round(r[2],2) for r in rows]},geometry=[r[0] for r in rows],crs=crs)
    if not a.keep_all:
        # объединить смежные одного типа (по инструкции)
        d=g.dissolve(by='GFDZ_N',aggfunc={'uverenn':'mean'}).reset_index(); g=d.explode(index_parts=False).reset_index(drop=True)
        g['uverenn']=g.uverenn.round(2)
        if a.min_ha>0:
            n0=len(g); gu=absorb(g.to_crs(utm),a.min_ha); d=gu.dissolve(by='GFDZ_N',aggfunc={'uverenn':'mean'}).reset_index(); g=d.explode(index_parts=False).reset_index(drop=True).to_crs(crs); g['uverenn']=g.uverenn.round(2)
            print(f'мелкие осколки (<{a.min_ha} га) присоединены к соседям: было {n0} полигонов, стало {len(g)}')
    g['S_ha']=(g.to_crs(utm).area/1e4).round(3); g['Kolhoz']=a.kolhoz; g['MO']=a.mo; g['Com_GFDZ']=''; g['Melio_type']=''; g.insert(0,'FEATUREID',np.arange(1,len(g)+1))
    g=g[['FEATUREID','GFDZ_N','Kolhoz','MO','S_ha','Com_GFDZ','Melio_type','uverenn','geometry']]
    g.to_crs(4326).to_file(os.path.join(a.out,'poligony_cut.shp'),encoding='utf-8'); print('Полигонов:',len(g),' Готово:',os.path.join(a.out,'poligony_cut.shp'))
    print('Проверьте: мелких полигонов (<0.05 га): %d; с низкой уверенностью типа (<0.5): %d. Если частей мало, а линии должны были замкнуться, увеличьте --snap (например 10).'%(int((g.S_ha<0.05).sum()),int((g.uverenn<0.5).sum())))
if __name__=='__main__': main()
