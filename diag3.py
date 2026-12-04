import os,sys,json
sys.path.insert(0,'.')
import numpy as np, rasterio, cv2
from scipy import ndimage as ndi
from rasterio.windows import Window
from rasterio.enums import Resampling
d='user_data/stage1_kirova'
B=np.load(d+'/B.npy'); tb=np.load(d+'/tb.npy')
geo=json.load(open(d+'/geo.json'))['geo']
src=rasterio.open('user_data/ho_one/kirova.tif')
H,W=B.shape; xa,ya,cx,cy=geo; sx=1/cx; sy=1/cy
w0=int(xa); h0=int(ya)
raw=src.read(1,window=Window(w0,h0,int(W*sx),int(H*sy)),out_shape=(H,W),resampling=Resampling.average)
ink=(raw>0.5).astype(np.uint8)   # black=1
print('ink frac',ink.mean())
np.save(d+'/ink.npy',ink)
dt=ndi.distance_transform_edt(~tb)
print('frac ink near truth(4m)',((ink>0)&(dt<=2)).sum()/ink.sum())
for th in (0.5,0.6):
    pr=B>=th; print('th',th,'predpx',pr.sum(),'on ink',(pr&(ink>0)).sum()/max(pr.sum(),1))
def crop(r0,c0,s=1000):
    g=(255-(ink[r0:r0+s,c0:c0+s]*200)).astype(np.uint8)
    img=cv2.cvtColor(g,cv2.COLOR_GRAY2BGR)
    P=B[r0:r0+s,c0:c0+s]>0.6; T=tb[r0:r0+s,c0:c0+s]>0
    img[P]=(0,0,255); img[T]=(0,190,0)
    return img
s=1000; best=None
for r0 in range(0,H-s,300):
    for c0 in range(0,W-s,300):
        v=tb[r0:r0+s,c0:c0+s].mean()
        if best is None or v>best[0]: best=(v,r0,c0)
_,r0,c0=best
cv2.imwrite(d+'/crop_truth.png',crop(r0,c0)); print('best',r0,c0)
cv2.imwrite(d+'/crop_2.png',crop(3000,2400))
# ink only big view
ink_small=cv2.resize((255-ink*200).astype(np.uint8),(W//10,H//10),interpolation=cv2.INTER_AREA)
cv2.imwrite(d+'/ink_all.png',ink_small)
tb_small=cv2.resize((tb*255).astype(np.uint8),(W//10,H//10),interpolation=cv2.INTER_AREA)
cv2.imwrite(d+'/tb_all.png',tb_small)
