import os,sys,json
sys.path.insert(0,'.')
import numpy as np, rasterio, cv2, shapely
from scipy import ndimage as ndi
from rasterio.windows import Window
from rasterio.features import rasterize
d='user_data/stage1_kirova'
tb=np.load(d+'/tb.npy'); B=np.load(d+'/B.npy')
geo=json.load(open(d+'/geo.json'))['geo']; xa,ya,cx,cy=geo
src=rasterio.open('user_data/ho_one/kirova.tif')
# render at native res, using grid->native mapping r/sy,c/sx
sy=1/cy; sx=1/cx   # native px per grid px
H,W=tb.shape
def crop_grid(r0,c0,gh,gw,name):
    rr0=int(r0*sy); cc0=int(c0*sx); rh=int(gh*sy); rw=int(gw*sx)
    img=src.read(1,window=Window(cc0+xa,rr0+ya,rw,rh))
    v=(img*255).astype(np.uint8) if img.max()>1 else (img*255).astype(np.uint8)
    out=cv2.cvtColor(v,cv2.COLOR_GRAY2BGR)
    T=cv2.resize((tb[r0:r0+gh,c0:c0+gw]*255).astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)>0
    out[T]=(0,180,0)
    cv2.imwrite(name,out); print(name,out.shape)
crop_grid(3000,2400,1000,1000,'user_data/stage1_kirova/nat_truth.png')
crop_grid(3000,2400,1000,1000,'user_data/stage1_kirova/nat_truth2.png')
# numeric: distance from truth px to ink (ink=0) at native
# compute for full native image (5745x3296) masks
raw=src.read(1)
ink=(raw==0)
print('native ink frac',ink.mean())
# truth grid -> native by sampling
Tg=tb
# distance from each truth pixel to ink, in grid units using grid's nearest mapping
ink_g=cv2.resize(ink.astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0
dt=ndi.distance_transform_edt(~ink_g)
v=dt[tb>0]
print('truth->ink dist px (2m grid): mean %.2f median %.2f p90 %.2f frac<=1 %.3f frac<=2 %.3f'%(v.mean(),np.median(v),np.percentile(v,90),(v<=1).mean(),(v<=2).mean()))
# how much ink is near truth (within 2 grid px)
dtt=ndi.distance_transform_edt(~(tb>0))
vin=dtt[ink_g]
print('ink->truth dist: frac<=1 %.3f <=2 %.3f <=4 %.3f'%((vin<=1).mean(),(vin<=2).mean(),(vin<=4).mean()))
# line width: skeleton length of ink at native
from skimage.morphology import skeletonize
sk=skeletonize(ink_g)
print('ink area',ink_g.sum(),'skeleton len',sk.sum(),'avg width',ink_g.sum()/max(sk.sum(),1))
