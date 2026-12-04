import sys,os,numpy as np,cv2,torch
sys.path.insert(0,'.')
from train import Pair
from gfdz_local import UNet2, NCH
p=Pair('user_data/pairs/kirova.tif' if os.path.exists('user_data/pairs/kirova.tif') else list(__import__('glob').glob('user_data/pairs/*.tif'))[0],
       None) if False else None
import glob
tif=glob.glob('user_data/pairs/*.tif')[0]; shp=tif[:-4]+'.shp'
p=Pair(tif,shp)
print('pair',os.path.basename(tif),'w,h',p.w,p.h,'cells',len(p.cells),'of',p.rows*p.cols)
rng=np.random.default_rng(0)
x=None
for i in range(60):
    b=batch=None
    t=p.tile(int(p.cells[0][1]*p.w), int(p.cells[0][0]*p.h), rng)
    if t is not None: x,b,c=t; break
print('tile',x.shape,x.dtype,'mean per ch',x.mean((1,2)),'boundary frac',(b>0).mean(),'classes',np.unique(c))
cv2.imwrite('/tmp/in0.png',(x[0]*255).astype(np.uint8)); cv2.imwrite('/tmp/in1.png',(x[1]*255).astype(np.uint8))
cv2.imwrite('/tmp/in2.png',(x[2]*255).astype(np.uint8)); cv2.imwrite('/tmp/tgt.png',(b*255).astype(np.uint8))
m=UNet2(); import torch
o=m(torch.tensor(x[None])); print('forward',o.shape)
print('NCH',NCH)
