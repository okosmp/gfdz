import sys,json,numpy as np
sys.path.insert(0,'.')
from selfcheck import load
from affine import Affine
from scipy import ndimage as ndi
from rasterio.features import rasterize
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize, remove_small_objects, binary_closing, disk
tag=sys.argv[1] if len(sys.argv)>1 else 'm15'
src,truth=load('user_data/pairs_ho/kirova.tif','user_data/pairs_ho/kirova.shp')
B=np.load('user_data/eval_%s/kirova_B.npy'%tag); geo=tuple(json.load(open('user_data/eval_%s/kirova_geo.json'%tag))['geo'])
aff=src.transform*Affine.translation(geo[0],geo[1])*Affine.scale(1/geo[2],1/geo[3])
tb=rasterize([(p.boundary,1) for p in truth.geometry],out_shape=B.shape,transform=aff,fill=0,all_touched=True)>0
dt=ndi.distance_transform_edt(~tb)
print('B mean %.3f max %.3f truth frac %.4f'%(B.mean(),B.max(),tb.mean()),flush=True)
def rep(name,m):
    if not m.any(): print(name,'пусто'); return
    dp=ndi.distance_transform_edt(~m)
    p4=(m&(dt<=2)).sum()/m.sum(); r4=(tb&(dp<=2)).sum()/tb.sum()
    p8=(m&(dt<=4)).sum()/m.sum(); r8=(tb&(dp<=4)).sum()/tb.sum()
    print('%-42s px %.4f 4m %.2f/%.2f/%.2f 8m %.2f/%.2f'%(name,m.mean(),p4,r4,2*p4*r4/max(p4+r4,1e-9),p8,r8),flush=True)
for hi,lo in ((0.3,0.12),(0.25,0.1),(0.2,0.08)):
    m=apply_hysteresis_threshold(B,lo,hi)
    rep('hyst %s/%s raw'%(lo,hi),m)
    c=ndi.binary_closing(m,iterations=2)
    rep('  +closing2',c)
    sk=skeletonize(c)
    rep('  +closing2+skel',sk)
    rep('  +closing2+skel+minlen30',remove_small_objects(sk,30))
