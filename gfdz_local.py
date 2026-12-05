#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ГФДЗ: растр -> линии реза -> полигоны (тип угодья) без участия Claude. Запуск локально.
  python gfdz_local.py --raster карта_1bit.tif --out результат [--contour контур_колхоза.shp] [--model model.pt]
Результат в папке --out:
  linii.gpkg / linii.shp   - линии реза (EPSG:4326 и UTM-копия), поле p_gran = средняя вероятность границы
  poligony.shp             - полигоны (поля GFDZ_N, S_ha, uverenn), EPSG:4326
  proverka.png             - картинка для беглой проверки
Параметры линий: --hi/--lo (гистерезис, по умолчанию 0.6/0.4), --minlen (мин. длина в пикселях карты 2 м), --pmean.
"""
import argparse, os, sys, time, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import cv2
import rasterio, shapely, geopandas as gpd
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.features import shapes, rasterize
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects
from skimage.filters import apply_hysteresis_threshold
from pyproj import CRS, Transformer
from affine import Affine

N = 256; GROUND = 512.0; NC = 12
CL = ['Пашня','Сенокосы','Пастбища','Залежь','Иные сельскохозяйственные земли','Производственные и хозяйственные центры','Защитные лесные насаждения','Площади покрытые сельскохозяйственными лесами','Мелиоративные системы и сооружения','Многолетние насаждения','Посторонние землепользования','Карьеры']

NCH = 3   # входов у сети: плотность чернил (2 м), широкая плотность (контекст ~10 м), близость к чернилам

def blk(i, o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU())
class UNet2(nn.Module):
    def __init__(s, c=(16,32,48,64), out=1+NC, cin=NCH):
        super().__init__(); s.e=nn.ModuleList([blk(cin,c[0]),blk(c[0],c[1]),blk(c[1],c[2]),blk(c[2],c[3])]); s.u=nn.ModuleList([blk(c[3]+c[2],c[2]),blk(c[2]+c[1],c[1]),blk(c[1]+c[0],c[0])]); s.o=nn.Conv2d(c[0],out,1)
    def forward(s, x):
        f=[]
        for i,b in enumerate(s.e): x=b(x if i==0 else Fn.max_pool2d(x,2)); f.append(x)
        for i,b in enumerate(s.u): x=b(torch.cat([Fn.interpolate(x,scale_factor=2),f[2-i]],1))
        return s.o(x)

def detect_ink(src, bounds=None):
    """чернила = реже встречающееся значение в типичном окне: берём медиану по случайным окнам (устойчиво к чёрным полям вокруг карты)"""
    rng = np.random.RandomState(0); W,H = src.width, src.height; ws = min(512,W,H); fr=[]; mxv=1
    for _ in range(120):
        x0 = rng.randint(0,max(W-ws,1)); y0 = rng.randint(0,max(H-ws,1)); a = src.read(1,window=Window(x0,y0,ws,ws))
        mxv = max(mxv,int(a.max()))
        if (a!=a.flat[0]).any(): fr.append((a==0).mean())   # окна, в которых что-то нарисовано
    mx = 255 if mxv > 1 else 1
    return mx, (np.median(fr) < 0.5 if fr else True)   # inkzero: чернила = 0

def ink_mask(raw, mx, inkzero):
    """чернила = тёмные пиксели растра. Растр может быть 1-битным (0/1) или серым 8-битным (0..255):
    порог берём посередине шкалы, иначе на 8-битных сканах «чернилами» считались только пиксели ровно 0.
    Крупные сплошные чёрные пятна (фон вне листов карты, заливки) — не чернила: они не линии и только путают сеть."""
    th = 128.0 if mx > 1 else 0.5
    dark = (raw < th) if inkzero else (raw >= th)
    u8 = dark.astype(np.uint8)
    if u8.size == 0 or not u8.any(): return dark
    core = cv2.erode(u8, np.ones((5, 5), np.uint8))          # ополоснуть толстые пятна
    if not core.any(): return dark                            # всё тонкое — значит листовой фон не попал
    bg = cv2.dilate(core, np.ones((13, 13), np.uint8)) > 0   # вернуть фон вместе с краем
    out = dark & ~bg
    return out if out.any() else dark


def tile_inputs(src, x0, y0, wf, hf, mx, inkzero):
    """Три входных канала сети для плитки (256x256, 1 пиксель = 2 м):
      0) плотность чернил: доля чёрного в пикселе растра, сглаженная; линии не рвутся на «выпавших» пикселях;
      1) то же с сильным размытием (~10 м): контекст «здесь вообще густо нарисовано» (текст, штриховка, посёлок);
      2) близость к чернилам exp(-d/2): непрерывная подсказка, где именно проходит штрих (иначе при грубом растре
         линия «прыгает» между пикселями).
    Одна и та же функция при обучении (train.py) и при расчёте, иначе сеть видит растр по-разному.
    ВАЖНО: растр 1-битный, и rasterio с Resampling.average для него возвращает те же 0/1 — без реального усреднения.
    Поэтому читаем пиксели растра как есть и считаем плотность сами.
    Возвращает (массив NCHxNxN, доля чернил) или (None, 0.0), если окно не помещается в растр."""
    x0 = min(max(x0, 0), max(src.width - wf, 0)); y0 = min(max(y0, 0), max(src.height - hf, 0))
    ix, iy, iw, ih = int(round(x0)), int(round(y0)), max(1, int(round(wf))), max(1, int(round(hf)))
    ix = min(max(ix, 0), max(src.width - iw, 0)); iy = min(max(iy, 0), max(src.height - ih, 0))
    if iw > src.width or ih > src.height: return None, 0.0
    raw = src.read(1, window=Window(ix, iy, iw, ih))
    inkn = ink_mask(raw, mx, inkzero).astype(np.float32)
    fine = cv2.GaussianBlur(inkn, (0, 0), 0.7)
    ink = cv2.resize(fine, (N, N), interpolation=cv2.INTER_LINEAR)
    px_m = abs(src.transform.a) * (111320.0 * np.cos(np.radians((src.bounds.top + src.bounds.bottom) / 2)) if src.crs.is_geographic else 1.0)
    wide_sig = max(1.5, 12.0 / max(px_m, 0.5) / 2.0)   # размытие примерно на 12 м в пикселях растра
    wide = cv2.resize(cv2.GaussianBlur(inkn, (0, 0), wide_sig), (N, N), interpolation=cv2.INTER_LINEAR)
    near = np.exp(-ndi.distance_transform_edt(inkn < 0.5) / 2.0).astype(np.float32)
    near = cv2.resize(near, (N, N), interpolation=cv2.INTER_LINEAR)
    return np.stack([ink, wide, near]).astype(np.float32), float(inkn.mean())


def predict(src, model, bounds, mx, inkzero, stride=0.5, log=print, device='cpu', duty=1.0, contour=None, tta=False, native=False):
    """native=True: плитка — это N пикселей растра как есть, сетка результата равна сетке растра
    (1 пиксель = пиксель скана). native=False: плитка всегда 512 м, сетка результата 2 м."""
    lat = np.radians((src.bounds.top+src.bounds.bottom)/2); sx = abs(src.transform.a)*111320*np.cos(lat) if src.crs.is_geographic else abs(src.transform.a); sy = abs(src.transform.e)*110574 if src.crs.is_geographic else abs(src.transform.e)
    w = N if native else int(GROUND/sx); h = N if native else int(GROUND/sy); cx = N/w; cy = N/h; W,H = src.width, src.height
    if bounds is not None:
        c0,r0 = ~src.transform*(bounds[0],bounds[3]); c1,r1 = ~src.transform*(bounds[2],bounds[1]); xa,xb,ya,yb = max(int(c0),0),min(int(c1),W),max(int(r0),0),min(int(r1),H)
    else: xa,xb,ya,yb = 0,W,0,H
    CW = int((xb-xa)*cx)+N; CH = int((yb-ya)*cy)+N
    B = np.zeros((CH,CW),np.float32); Cn = np.zeros((CH,CW),np.uint8)
    K = np.zeros((NC,CH//2+N//2,CW//2+N//2),np.float16); Ck = np.zeros((CH//2+N//2,CW//2+N//2),np.uint8)
    stp = max(2,int(N*stride)//2*2); xs = list(range(0,max(CW-N,0)+1,stp)); ys = list(range(0,max(CH-N,0)+1,stp)); batch=[]; pos=[]; t0=time.time()
    wf = N/cx; hf = N/cy   # размер плитки в пикселях растра (дробный), позиции плиток на сетке карты — точные, без округлений
    import shapely.prepared as _sp
    pc = _sp.prep(contour) if contour is not None else None; tr_ = src.transform; bs = 32 if device!='cpu' else 16; ntot = len(xs)*len(ys); ndone = 0; tcalc = [0.0]
    def inside(x0,y0):
        if pc is None: return True
        X0,Y0 = tr_*(x0,y0); X1,Y1 = tr_*(x0+w,y0+h); return pc.intersects(shapely.geometry.box(min(X0,X1),min(Y0,Y1),max(X0,X1),max(Y0,Y1)))
    def flush():
        if not batch: return
        t1 = time.time()
        with torch.no_grad():
            xb_ = torch.tensor(np.array(batch)).to(device)
            if tta:   # ансамбль из 4 отражений: поднимает полноту, стоит вдвое больше времени
                outs = []
                for fd in ([], [2], [3], [2, 3]):
                    xi = xb_.flip(fd) if fd else xb_
                    if device != 'cpu':
                        with torch.autocast('cuda', dtype=torch.float16): oi = model(xi)
                        oi = oi.float()
                    else: oi = model(xi)
                    outs.append(oi.flip(fd) if fd else oi)
                o = torch.stack(outs).mean(0)
            elif device!='cpu':
                with torch.autocast('cuda',dtype=torch.float16): o = model(xb_)
                o = o.float()
            else: o = model(xb_)
            pb = torch.sigmoid(o[:,0]).cpu().numpy(); pk = Fn.avg_pool2d(torch.softmax(o[:,1:],1),2).cpu().numpy()
        dt = time.time()-t1; tcalc[0] += dt
        if duty < 0.999: time.sleep(dt*(1.0/duty-1.0))
        for pbb,pkk,(r,c) in zip(pb,pk,pos):
            B[r:r+N,c:c+N] += pbb; Cn[r:r+N,c:c+N] += 1; K[:,r//2:r//2+N//2,c//2:c//2+N//2] += pkk.astype(np.float16); Ck[r//2:r//2+N//2,c//2:c//2+N//2] += 1
        batch.clear(); pos.clear()
    for n,pr in enumerate(ys):
        for pc_ in xs:
            ndone += 1
            x0 = min(xa+pc_/cx, W-wf); y0 = min(ya+pr/cy, H-hf)
            if not inside(x0,y0): continue
            ink, ink_mean = tile_inputs(src,x0,y0,wf,hf,mx,inkzero)
            if ink is None or ink_mean < 0.002: continue
            batch.append(ink.astype(np.float32)); pos.append((pr,pc_))
            if len(batch)==bs: flush()
        el = time.time()-t0; eta = el/max(ndone,1)*(ntot-ndone)
        log(f'PROGRESS {ndone} {ntot} {el:.0f} {eta:.0f}')
        if n%5==0: log(f'  строка {n+1}/{len(ys)}, прошло {el/60:.1f} мин, осталось примерно {eta/60:.1f} мин')
    flush()
    B /= np.maximum(Cn,1); K /= np.maximum(Ck,1).astype(np.float16)
    return B, K, (xa,ya,cx,cy)

def trace(sk):
    pts = np.argwhere(sk); idx = {tuple(p):i for i,p in enumerate(pts)}; nb = [[] for _ in pts]
    for i,(r,c) in enumerate(pts):
        for dr in (-1,0,1):
            for dc in (-1,0,1):
                if (dr or dc) and (r+dr,c+dc) in idx: nb[i].append(idx[(r+dr,c+dc)])
    deg = np.array([len(x) for x in nb]); seen=set(); lines=[]
    def walk(a,b):
        path=[a,b]; seen.add((min(a,b),max(a,b)))
        while True:
            cur=path[-1]
            if deg[cur]!=2: break
            nxt=[k for k in nb[cur] if k!=path[-2]]
            if not nxt: break
            k=nxt[0]
            if (min(cur,k),max(cur,k)) in seen: break
            seen.add((min(cur,k),max(cur,k))); path.append(k)
        return path
    for a in [i for i in range(len(pts)) if deg[i]!=2]:
        for b in nb[a]:
            if (min(a,b),max(a,b)) not in seen: lines.append(walk(a,b))
    for i in range(len(pts)):
        for b in nb[i]:
            if (min(i,b),max(i,b)) not in seen and deg[i]==2: lines.append(walk(i,b))
    return [np.array([(pts[k][1],pts[k][0]) for k in p]) for p in lines if len(p)>=2]

def smooth_xy(xy, sigma=2.0):
    """сглаживание «лесенки» скелета: гауссово по вершинам, концы остаются на месте (узлы не разрываются)"""
    n = len(xy)
    if n < 5: return xy
    from scipy.ndimage import gaussian_filter1d
    closed = np.allclose(xy[0],xy[-1])
    if closed: pad = np.r_[xy[-n//2:-1],xy,xy[1:n//2]]; return gaussian_filter1d(pad,sigma,axis=0,mode='nearest')[n//2-1:n//2-1+n]
    k = int(3*sigma); a = 2*xy[0]-xy[1:k+1][::-1] if n>k else xy[:1]; b = 2*xy[-1]-xy[-k-1:-1][::-1] if n>k else xy[-1:]
    sm = gaussian_filter1d(np.r_[a,xy,b],sigma,axis=0,mode='nearest')[len(a):len(a)+n]; sm[0]=xy[0]; sm[-1]=xy[-1]; return sm

def lines_from_prob(B, T, geo, hi, lo, minlen, pmean):
    xa,ya,cx,cy = geo; m = apply_hysteresis_threshold(B,lo,hi); m = ndi.binary_closing(m,iterations=1); sk = skeletonize(m); out=[]; pm=[]
    for xy in trace(sk):
        if len(xy) < minlen: continue
        p = B[xy[:,1],xy[:,0]].mean()
        if p < pmean: continue
        xy = smooth_xy(xy.astype(float)); X = xa+(xy[:,0]+0.5)/cx; Y = ya+(xy[:,1]+0.5)/cy; out.append(np.array([T*(a,b) for a,b in zip(X,Y)])); pm.append(p)
    return [shapely.LineString(o) for o in out], pm

def polygons(B, K, T, geo, hi, lo, minpx, mask_poly=None):
    """полигоны: тип угодья по карте классов, разрезанной линиями границ; соседние области одного типа сливаются"""
    xa,ya,cx,cy = geo; H,W = B.shape; cls = np.zeros(B.shape,np.uint8)
    for r in range(0,H,800):
        a=max(r-8,0); b=min(r+800+8,H); sub=[]
        for i in range(NC):
            ks = np.kron(K[i,a//2:(b+1)//2+1].astype(np.float32),np.ones((2,2),np.float32))[:b-a,:W]
            if ks.shape[1] < W: ks = np.pad(ks,((0,0),(0,W-ks.shape[1])),mode='edge')
            sub.append(ndi.uniform_filter(ks,5))
        cls[r:min(r+800,H)] = np.stack(sub).argmax(0)[r-a:r-a+min(800,H-r)]+1
    bm = apply_hysteresis_threshold(B,lo,hi); bm = remove_small_objects(bm,20); cut = ndi.binary_dilation(skeletonize(bm),iterations=1)
    R = np.zeros(B.shape,np.int32); nxt=1
    for c in range(1,NC+1):
        lab,n = ndi.label((cls==c)&~cut); m = lab>0; R[m] = lab[m]+nxt-1; nxt += n
    sz = np.bincount(R.ravel()); small = (sz<200)[R]|(R==0)
    if (~small).any(): idx = ndi.distance_transform_edt(small,return_distances=False,return_indices=True); R = R[idx[0],idx[1]]
    votes = np.zeros((R.max()+1,NC+1),np.int64); np.add.at(votes,(R.ravel(),cls.ravel()),1); rc = votes.argmax(1); Cc = rc[R].astype(np.uint8)
    P = np.zeros(B.shape,np.int32); nxt=1
    for c in range(1,NC+1):
        lab,n = ndi.label(Cc==c); P[lab>0] = lab[lab>0]+nxt-1; nxt += n
    sz = np.bincount(P.ravel()); small = (sz<minpx)[P]|(P==0)
    if (~small).any(): idx = ndi.distance_transform_edt(small,return_distances=False,return_indices=True); P = P[idx[0],idx[1]]
    aff = T*Affine.translation(xa,ya)*Affine.scale(1/cx,1/cy)
    cc = np.zeros(P.max()+1,np.uint8); cc[P.ravel()] = Cc.ravel()
    rows=[]
    for geom,v in shapes(P,mask=(P>0),transform=aff):
        pg = shapely.geometry.shape(geom); k = int(cc[int(v)]); rows.append((pg,CL[k-1] if 1<=k<=NC else '',float(votes[int(v)].max()/max(votes[int(v)].sum(),1)) if False else 0))
    return rows

def classify_lines(g, par_lo=3, par_hi=25, par_frac=0.6, short=30, dens_r=150, dens_thr=140):
    """g: GeoDataFrame линий в метрической СК. Класс: osn (основная), vtoraya (параллельная вторая сторона дороги/двойной линии),
    posyolok (густая сеть коротких линий: посёлок, штриховка), korotkaya (<30 м). Линии НЕ удаляются, класс только помечает."""
    from shapely.ops import unary_union
    L=list(g.geometry); sidx=g.sindex; ln=np.array([l.length for l in L]); cls=['osn']*len(L)
    for i,l in enumerate(L):
        c=l.interpolate(0.5,normalized=True).buffer(dens_r); near=sidx.query(c); tot=sum(L[j].intersection(c).length for j in near)
        if tot/(np.pi*dens_r**2/1e4)>dens_thr and ln[i]<150: cls[i]='posyolok'; continue
        nb=[j for j in sidx.query(l.buffer(par_hi)) if j!=i and (ln[j]>ln[i] or (ln[j]==ln[i] and j<i))]
        if nb:
            U=unary_union([L[j] for j in nb]); band=U.buffer(par_hi).difference(U.buffer(par_lo))
            if l.intersection(band).length/max(l.length,1)>par_frac and l.length>=short: cls[i]='vtoraya'; continue
        if ln[i]<short: cls[i]='korotkaya'
    return cls

def save_lines(g, out, gu_shp=None):
    """основной результат — файловая база данных linii.gdb (быстро открывается в ArcMap); запасной — GeoPackage"""
    ok = False
    try:
        import shutil; d = os.path.join(out,'linii.gdb'); shutil.rmtree(d,ignore_errors=True)
        g.to_file(d,layer='linii',driver='OpenFileGDB'); ok = True; print('  сохранено: linii.gdb (слой linii)',flush=True)
    except Exception as e: print('  не удалось записать .gdb (%s), записываю GeoPackage'%e,flush=True)
    g.to_file(os.path.join(out,'linii.gpkg'),driver='GPKG',layer='linii'); print('  сохранено: linii.gpkg',flush=True)
    if gu_shp is not None: gu_shp.to_file(os.path.join(out,'linii_utm.shp')); print('  сохранено: linii_utm.shp',flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raster',required=True); ap.add_argument('--out',required=True); ap.add_argument('--contour',default=None,help='шейп с контуром колхоза (ограничивает область)')
    ap.add_argument('--model',default=os.path.join(os.path.dirname(os.path.abspath(__file__)),'model.pt'));     ap.add_argument('--hi',type=float,default=0.3); ap.add_argument('--lo',type=float,default=0.15)
    ap.add_argument('--minlen',type=int,default=8); ap.add_argument('--pmean',type=float,default=0.55); ap.add_argument('--minpoly',type=int,default=1200,help='мин. площадь полигона в пикселях карты (4 м2): 1200 ~ 0.5 га')
    ap.add_argument('--threads',type=int,default=0,help='потоков процессора (0 = половина ядер)'); ap.add_argument('--no-polygons',action='store_true')
    ap.add_argument('--keep-boundary-map',action='store_true',help='сохранить карту границ karta_granic.npy (120 МБ, для отладки)'); ap.add_argument('--shp',action='store_true',help='дополнительно сохранить линии в shapefile (тяжёлый и медленный формат)'); ap.add_argument('--device',default='auto',help='auto | cpu | cuda'); ap.add_argument('--duty',type=float,default=0.6,help='доля времени под нагрузкой 0.2..1 (меньше = прохладнее и медленнее)'); ap.add_argument('--stride',type=float,default=0.5,help='шаг плиток (0.5 = перекрытие, надёжнее; 1.0 = быстрее в 4 раза)')
    a = ap.parse_args(); nth = a.threads if a.threads>0 else max(1,(os.cpu_count() or 2)//2); torch.set_num_threads(nth); cv2.setNumThreads(nth); os.makedirs(a.out,exist_ok=True)
    dev = 'cuda' if (a.device in ('auto','cuda') and torch.cuda.is_available()) else 'cpu'
    if a.device=='cuda' and dev=='cpu': print('ВНИМАНИЕ: видеокарта недоступна для torch (установлена версия без CUDA), считаю на процессоре.')
    print('Считаю на видеокарте: '+torch.cuda.get_device_name(0) if dev=='cuda' else 'Считаю на процессоре, потоков: %d, нагрузка %.0f%%. (Если есть видеокарта NVIDIA, см. README: установка torch с CUDA.)'%(nth,a.duty*100 if True else 100))
    if dev=='cuda': a.duty = max(a.duty,0.8)
    src = rasterio.open(a.raster); T = src.transform; crs = src.crs
    if crs is None: sys.exit('У растра нет системы координат.')
    mx,inkzero = detect_ink(src); print('Чернила = 0' if inkzero else 'Чернила = 1 (инверсия)')
    bounds = None; contour = None
    if a.contour:
        c = gpd.read_file(a.contour).to_crs(crs); contour = shapely.union_all(c.geometry.values); bounds = contour.bounds
    model = UNet2(); model.load_state_dict(torch.load(a.model,map_location='cpu')); model.eval(); model.to(dev)
    print('ЭТАП 1/%d: сеть читает растр (загрузка модели и растра занимает 1-2 мин)'%(2 if a.no_polygons else 3),flush=True); B,K,geo = predict(src,model,bounds,mx,inkzero,stride=a.stride,device=dev,duty=a.duty,contour=contour); print('  сеть закончила, перехожу к линиям',flush=True)
    L,pm = lines_from_prob(B,T,geo,a.hi,a.lo,a.minlen,a.pmean)
    nst = 2 if a.no_polygons else 3
    print(f'ЭТАП 2/{nst}: найдено {len(L)} кандидатов в линии, отбираю внутри контура, сглаживаю, определяю класс линий',flush=True)
    g = gpd.GeoDataFrame({'p_gran':np.round(pm,3)},geometry=L,crs=crs)
    if contour is not None: g = g[g.intersects(contour)]
    utm = CRS.from_epsg(src.crs.to_epsg()) if src.crs.is_projected else g.estimate_utm_crs()
    gu=g.to_crs(utm); gu['geometry']=gu.geometry.simplify(0.6,preserve_topology=False); gu=gu[~gu.is_empty & (gu.length>0)]
    gu['klass']=classify_lines(gu); gu['dlina_m']=gu.length.round(1); g=gu.to_crs(crs)
    print(f'  линий после отбора: {len(g)}; суммарная длина {gu.length.sum()/1000:.0f} км. Сохраняю...',flush=True)
    save_lines(g, a.out, gu if a.shp else None)
    print(f'Линий: {len(g)}',flush=True)
    if not a.no_polygons:
        print('ЭТАП 3/3: строю черновые полигоны (сеть типов угодий + линии), это может занять несколько минут',flush=True); rows = polygons(B,K,T,geo,a.hi,a.lo,a.minpoly)
        pg = gpd.GeoDataFrame({'GFDZ_N':[r[1] for r in rows]},geometry=[r[0] for r in rows],crs=crs)
        if contour is not None: pg['geometry'] = pg.geometry.intersection(contour); pg = pg[~pg.is_empty]
        pg['S_ha'] = (pg.to_crs(utm).area/1e4).round(2); pg = pg[pg.S_ha>0.02]
        pg['Kolhoz']=''; pg['MO']=''; pg['Com_GFDZ']=''; pg['Melio_type']=''
        pg.to_crs(4326).to_file(os.path.join(a.out,'poligony.shp'),encoding='utf-8'); print(f'Полигонов: {len(pg)}')
    if a.keep_boundary_map: np.save(os.path.join(a.out,'karta_granic.npy'),(B*255).astype(np.uint8))   # только для отладки: ~120 МБ
    import json
    np.savez_compressed(os.path.join(a.out,'karta_tipov.npz'),tip=K.argmax(0).astype(np.uint8),p=(K.max(0)*255).astype(np.uint8))   # карта типов угодий, нужна для «Нарезать по моим линиям»
    json.dump({'xa':int(geo[0]),'ya':int(geo[1]),'cx':float(geo[2]),'cy':float(geo[3]),'transform':list(T)[:6],'crs':src.crs.to_wkt(),'classes':CL},open(os.path.join(a.out,'karta_geo.json'),'w'),ensure_ascii=False)
    print('Готово. Результат:',a.out)
if __name__=='__main__': main()
