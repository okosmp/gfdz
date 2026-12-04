import time,os,sys,json
sys.path.insert(0,'.')
import numpy as np, rasterio
from selfcheck import load
from rasterio.features import rasterize
from affine import Affine
src,truth=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
B=np.load('user_data/stage1_kirova/B.npy')
geo=tuple(json.load(open('user_data/stage1_kirova/geo.json'))['geo'])
aff=src.transform*Affine.translation(geo[0],geo[1])*Affine.scale(1/geo[2],1/geo[3])
t=time.time()
tb=rasterize([(p.boundary,1) for p in truth.geometry],out_shape=B.shape,transform=aff,fill=0,all_touched=True)>0
print('tb done',tb.shape,tb.mean(),time.time()-t,flush=True)
np.save('user_data/stage1_kirova/tb.npy',tb)
