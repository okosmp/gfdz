import sys,os,glob,numpy as np,cv2,torch
sys.path.insert(0,'.')
from train import Pair
from gfdz_local import UNet2, NCH
rng=np.random.default_rng(1)
for tif in ['user_data/pairs/svoboda50.tif','user_data/pairs/zlatoust.tif','user_data/pairs/kirova.tif']:
    p=Pair(tif,tif[:-4]+'.shp')
    print(os.path.basename(tif),'w,h',p.w,p.h,'cells',len(p.cells))
    got=0
    for i in range(200):
        r,c=p.cells[rng.integers(0,len(p.cells))]
        x0=int(min(max(c*p.w+rng.integers(0,p.w),0),max(p.src.width-p.w,1)))
        y0=int(min(max(r*p.h+rng.integers(0,p.h),0),max(p.src.height-p.h,1)))
        t=p.tile(x0,y0,rng)
        if t is None: continue
        x,b,cc=t
        png=np.hstack([np.vstack([x[0],x[1]]),np.vstack([x[2],b])])
        cv2.imwrite('/tmp/t_%s_%d.png'%(os.path.basename(tif)[:-4],got),(png*255).astype(np.uint8))
        print('  tile',x0,y0,'means',np.round(x.mean((1,2)),2),'b frac',round(float((b>0).mean()),4),'ink',round(float((x[0]>0.05).mean()),3))
        got+=1
        if got>=2: break
