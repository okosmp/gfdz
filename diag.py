import os,sys,json,time
sys.path.insert(0,'.')
import numpy as np, rasterio, cv2
from scipy import ndimage as ndi
from rasterio.windows import Window
from rasterio.enums import Resampling
from affine import Affine
import shapely, geopandas as gpd
from selfcheck import load
from gfdz_local import detect_ink

d='user_data/stage1_kirova'
B=np.load(d+'/B.npy'); tb=np.load(d+'/tb.npy')
meta=json.load(open(d+'/geo.json')); geo=meta['geo']
src=rasterio.open('user_data/ho_one/kirova.tif')
print('B',B.shape,'src',src.width,src.height,'res',src.transform.a,src.transform.e, 'crs',src.crs)
xa,ya,cx,cy=geo
# render ink mask on B grid: window covering B
# grid pixel (r,c) -> raster pixel (xa + c/cx, ya + r/cy); cx = N/w  => raster px per grid px = 1/cx
sx=1/cx; sy=1/cy
print('raster px per grid px', sx, sy)
H,W=B.shape
w0=int(xa); h0=int(ya); ww=int(W*sx); hh=int(H*sy)
print('window',w0,h0,ww,hh)
t=time.time()
ink=(src.read(1,window=Window(w0,h0,min(ww,src.width-w0),min(hh,src.height-h0)),out_shape=(H,W),resampling=Resampling.average)<128).astype(np.uint8)
print('ink',ink.mean(),time.time()-t)
np.save(d+'/ink.npy',ink)
# stats
dt=ndi.distance_transform_edt(~tb)
print('truth px',tb.sum(),'ink px',ink.sum(),'ink&near_truth',((ink>0)&(dt<=2)).sum(),'frac ink near truth',((ink>0)&(dt<=2)).sum()/max(ink.sum(),1))
for th in (0.3,0.4,0.5,0.6,0.7,0.8,0.9):
    pr=B>=th
    print('th %.1f predpx=%d prec4=%.3f rec4=%.3f prec2=%.3f rec2=%.3f'%(th,pr.sum(),(pr&(dt<=2)).sum()/max(pr.sum(),1),(tb&(ndi.distance_transform_edt(~pr)<=2)).sum()/max(tb.sum(),1),(pr&(dt<=1)).sum()/max(pr.sum(),1),(tb&(ndi.distance_transform_edt(~pr)<=1)).sum()/max(tb.sum(),1)))
# crops png
def crop(r0,c0,s=900):
    g=(255-(ink[r0:r0+s,c0:c0+s]*180)).astype(np.uint8)
    img=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    T=tb[r0:r0+s,c0:c0+s]; P=B[r0:r0+s,c0:c0+s]
    img[T>0]=(0,180,0)
    m=P>0.6; img[m]=np.clip(img[m].astype(np.int16)+np.array([0,0,200]),0,255).astype(np.uint8)
    return img
# choose crop with high truth density
s=900
best=None
for r0 in range(0,H-s,400):
    for c0 in range(0,W-s,400):
        v=tb[r0:r0+s,c0:c0+s].mean()
        if best is None or v>best[0]: best=(v,r0,c0)
print('best crop',best)
v,r0,c0=best
cv2.imwrite(d+'/crop_truth.png',crop(r0,c0))
# second crop
cnt=0
for r0 in range(s,H-s,s*3):
    for c0 in range(s,W-s,s*3):
        if cnt>=2: break
        cv2.imwrite(d+'/crop_%d.png'%(cnt+1),crop(r0,c0)); cnt+=1
print('png written')
