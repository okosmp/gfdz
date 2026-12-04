import time, os, sys, traceback
sys.path.insert(0,'.')
import rasterio, geopandas as gpd, shapely
import numpy as np
from selfcheck import load
src,g=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
print('load', len(g), flush=True)
from gfdz_local import detect_ink, UNet2, predict
import torch
mx,inkz=detect_ink(src)
contour=shapely.union_all(g.geometry.values)
model=UNet2(); model.load_state_dict(torch.load('user_data/m12/model.pt',map_location='cpu')); model.eval()
t=time.time(); B,K,geo=predict(src,model,contour.bounds,mx,inkz,stride=0.8,device='cpu',contour=contour,log=lambda s:None)
print('predict', B.shape, time.time()-t, flush=True)
from auto_polygons import auto_polygons
t=time.time()
try:
    pg=auto_polygons(B,K,src.transform,geo,src.crs,contour,hi=0.6,lo=0.4,merge_p=0.4,min_ha=0.5,log=lambda s: print(s,flush=True))
    print('auto_polygons done', len(pg), time.time()-t, flush=True)
    pg.to_file('user_data/ho_one_out/kirova_pred.shp', encoding='utf-8')
    print('saved', flush=True)
except Exception:
    traceback.print_exc()
    print('CRASH after', time.time()-t, flush=True)
