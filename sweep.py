import sys,json,numpy as np
sys.path.insert(0,'.')
from selfcheck import load
from affine import Affine
from scipy import ndimage as ndi
from rasterio.features import rasterize
src,truth=load('user_data/pairs_ho/kirova.tif','user_data/pairs_ho/kirova.shp')
B=np.load('user_data/eval_m15/kirova_B.npy'); geo=tuple(json.load(open('user_data/eval_m15/kirova_geo.json'))['geo'])
aff=src.transform*Affine.translation(geo[0],geo[1])*Affine.scale(1/geo[2],1/geo[3])
print('B mean %.3f max %.3f'%(B.mean(),B.max()),flush=True)
tb=rasterize([(p.boundary,1) for p in truth.geometry],out_shape=B.shape,transform=aff,fill=0,all_touched=True)>0
dt=ndi.distance_transform_edt(~tb)
np.save('user_data/eval_m15/kirova_dt.npy',dt)
print('dt done',flush=True)
for hi in (0.2,0.3,0.35,0.4,0.5,0.6):
    pr=B>=hi
    if not pr.any(): continue
    dp=ndi.distance_transform_edt(~pr)
    p4=(pr&(dt<=2)).sum()/pr.sum(); r4=(tb&(dp<=2)).sum()/tb.sum()
    p8=(pr&(dt<=4)).sum()/pr.sum(); r8=(tb&(dp<=4)).sum()/tb.sum()
    print('hi %.2f frac %.4f 4m %.2f/%.2f/%.2f 8m %.2f/%.2f'%(hi,pr.mean(),p4,r4,2*p4*r4/max(p4+r4,1e-9),p8,r8),flush=True)
