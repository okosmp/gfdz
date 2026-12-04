import time, os, sys, json
sys.path.insert(0,'.')
import numpy as np, shapely, geopandas as gpd
from selfcheck import load, polygon_scores
import rasterio
from auto_polygons import auto_polygons, boundary_mask
d=sys.argv[1]
B=np.load(d+'/B.npy'); K=np.load(d+'/K.npy'); meta=json.load(open(d+'/geo.json')); geo=tuple(meta['geo'])
contour=shapely.wkt.loads(open(d+'/contour.wkt').read())
src=rasterio.open('user_data/ho_one/kirova.tif')
_,truth=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
# params from argv
hi=float(sys.argv[2]); lo=float(sys.argv[3]); close=int(sys.argv[4]); bridge=int(sys.argv[5]); minobj=int(sys.argv[6]); merge=float(sys.argv[7]); minha=float(sys.argv[8])
t=time.time()
# monkeypatch boundary_mask by calling auto_polygons with close/min_obj/bridge via kwargs
pg=auto_polygons(B,K,src.transform,geo,src.crs,contour,hi=hi,lo=lo,close=close,bridge=bridge,min_obj=minobj,merge_p=merge,min_ha=minha,log=lambda s:None)
iou,s50,typ=polygon_scores(pg,truth)
print('RESULT hi=%s lo=%s close=%d bridge=%d minobj=%d merge=%s minha=%s -> polys=%d IoU=%.3f >=.5=%.0f%% type=%.0f%% time=%.0f'%(hi,lo,close,bridge,minobj,merge,minha,len(pg),iou,100*s50,100*typ,time.time()-t),flush=True)
