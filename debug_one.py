import time, os, sys
sys.path.insert(0,'.')
import rasterio, geopandas as gpd, shapely
import numpy as np
from selfcheck import load
t0=time.time()
src,g=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
print('load done', time.time()-t0, 'polys', len(g), flush=True)
t0=time.time()
from gfdz_local import detect_ink
mx,inkz=detect_ink(src)
print('detect_ink', time.time()-t0, mx, inkz, flush=True)
t0=time.time()
contour=shapely.union_all(g.geometry.values)
print('union_all', time.time()-t0, flush=True)
from gfdz_local import UNet2, predict
import torch
model=UNet2(); model.load_state_dict(torch.load('user_data/m12/model.pt',map_location='cpu')); model.eval()
t0=time.time()
B,K,geo=predict(src,model,contour.bounds,mx,inkz,stride=0.8,device='cpu',contour=contour,log=lambda s: print(s,flush=True))
print('predict done', time.time()-t0, B.shape, flush=True)
