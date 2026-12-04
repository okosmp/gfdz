import sys,json,numpy as np,cv2,rasterio
sys.path.insert(0,'.')
from selfcheck import load
from gfdz_local import detect_ink, ink_mask
from affine import Affine
from scipy import ndimage as ndi
from rasterio.features import rasterize
tag=sys.argv[1] if len(sys.argv)>1 else 'm15'
mapname=sys.argv[2] if len(sys.argv)>2 else 'kirova'
src,truth=load('user_data/pairs_ho/%s.tif'%mapname,'user_data/pairs_ho/%s.shp'%mapname)
B=np.load('user_data/eval_%s/%s_B.npy'%(tag,mapname)); geo=tuple(json.load(open('user_data/eval_%s/%s_geo.json'%(tag,mapname)))['geo'])
aff=src.transform*Affine.translation(geo[0],geo[1])*Affine.scale(1/geo[2],1/geo[3])
tb=rasterize([(p.boundary,1) for p in truth.geometry],out_shape=B.shape,transform=aff,fill=0,all_touched=True)>0
dt=ndi.distance_transform_edt(~tb)
mx,iz=detect_ink(src)
raw=src.read(1)
ink=ink_mask(raw,mx,iz).astype(np.uint8)
H,W=B.shape
inkg=cv2.resize(ink*255,(W,H),interpolation=cv2.INTER_LINEAR)   # up to B grid
print('ink frac at B grid %.4f  truth %.4f'%(inkg.mean()/255 if inkg.max()>1 else inkg.mean(), tb.mean()),flush=True)
m0=(cv2.dilate((inkg>100).astype(np.uint8),np.ones((3,3),np.uint8))>0).astype(np.uint8)
def rep(name,m):
    m=m>0
    if not m.any(): print(name,'пусто'); return
    dp=ndi.distance_transform_edt(~m)
    p4=(m&(dt<=2)).sum()/m.sum(); r4=(tb&(dp<=2)).sum()/tb.sum()
    p8=(m&(dt<=4)).sum()/m.sum(); r8=(tb&(dp<=4)).sum()/tb.sum()
    print('%-40s px %.4f 4m %.2f/%.2f/%.2f 8m %.2f/%.2f'%(name,m.mean(),p4,r4,2*p4*r4/max(p4+r4,1e-9),p8,r8),flush=True)
rep('чернила все',m0)
def line_open(m,L):
    out=np.zeros_like(m)
    for ang in range(0,180,15):
        k=np.zeros((L,L),np.uint8); a=np.deg2rad(ang); c=L//2
        kk=k
        cv2.line(k,(int(c-c*np.cos(a)),int(c-c*np.sin(a))),(int(c+c*np.cos(a)),int(c+c*np.sin(a))),1,3)
        out|=cv2.morphologyEx(m,cv2.MORPH_OPEN,k)
    return out
for L in (15,25,41):
    o=line_open(m0,L)
    rep('открытие линией %d px (%d м)'%(L,2*L),o)
    for th in (0.15,0.25,0.35):
        sel=o.astype(bool)&(ndi.maximum_filter(B,3)>th)
        rep('  открытие %d & B>%.2f'%(L,th),sel)
