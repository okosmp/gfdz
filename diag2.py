import os,sys,json,time
sys.path.insert(0,'.')
import numpy as np, rasterio, cv2
from scipy import ndimage as ndi
from rasterio.windows import Window
from rasterio.enums import Resampling
d='user_data/stage1_kirova'
B=np.load(d+'/B.npy'); tb=np.load(d+'/tb.npy')
meta=json.load(open(d+'/geo.json')); geo=meta['geo']
src=rasterio.open('user_data/ho_one/kirova.tif')
a=src.read(1,window=Window(0,0,2000,2000))
print('dtype',src.dtypes,'unique',np.unique(a)[:10], 'max',a.max(), 'mean',a.mean())
H,W=B.shape; xa,ya,cx,cy=geo; sx=1/cx; sy=1/cy
w0=int(xa); h0=int(ya)
raw=src.read(1,window=Window(w0,h0,min(int(W*sx),src.width-w0),min(int(H*sy),src.height-h0)),out_shape=(H,W),resampling=Resampling.average)
ink=(raw<0.5).astype(np.uint8) if raw.max()<=1 else (raw<128).astype(np.uint8)
print('raw max',raw.max(),'ink frac',ink.mean())
np.save(d+'/ink.npy',ink)
dt=ndi.distance_transform_edt(~tb)
print('truth px',tb.sum(),'ink px',ink.sum(),'frac ink near truth(4m)',((ink>0)&(dt<=2)).sum()/max(ink.sum(),1))
# ink density where B high
for th in (0.5,0.6):
    pr=B>=th; print('th',th,'predpx',pr.sum(),'on ink',(pr&(ink>0)).sum()/max(pr.sum(),1))
def crop(r0,c0,s=1000):
    g=(255-(ink[r0:r0+s,c0:c0+s]*200)).astype(np.uint8)
    img=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    T=tb[r0:r0+s,c0:c0+s]>0; P=B[r0:r0+s,c0:c0+s]>0.6
    img[P]=(0,0,255)
    img[T]=(0,190,0)
    return img
s=1000; best=None
for r0 in range(0,H-s,300):
    for c0 in range(0,W-s,300):
        v=tb[r0:r0+s,c0:c0+s].mean()
        if best is None or v>best[0]: best=(v,r0,c0)
_,r0,c0=best
cv2.imwrite(d+'/crop_truth.png',crop(r0,c0))
cv2.imwrite(d+'/crop_2.png',crop(max(0,H//2-s//2),max(0,W//2-s//2)))
cv2.imwrite(d+'/crop_3.png',crop(max(0,int(H*0.75)),max(0,int(W*0.5))))
print('crop at',r0,c0)
# Also a raw native-resolution crop for texture understanding
x0,y0=int(r0*sy)+w0,int(c0*sx)+h0
for name,(rr,cc) in {'raw1':(r0,c0)}.items():
    rr0=int(rr*sy); cc0=int(cc*sx)
    rr1=min(src.height,rr0+int(s*sy)); cc1=min(src.width,cc0+int(s*sx))
    img=src.read(1,window=Window(cc0,rr0,cc1-cc0,rr1-rr0))
    img=(img/img.max()*255).astype(np.uint8) if img.max()>1 else (img*255).astype(np.uint8)
    cv2.imwrite(d+'/'+name+'.png',img)
    print(name,img.shape)
