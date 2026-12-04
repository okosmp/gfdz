import time, os, sys, json, argparse
sys.path.insert(0,'.')
import numpy as np, shapely, geopandas as gpd
from selfcheck import polygon_scores, load
import rasterio
d=sys.argv[1]; hi=float(sys.argv[2]); lo=float(sys.argv[3]); merge=float(sys.argv[4]); minha=float(sys.argv[5])
B=np.load(d+'/B.npy'); K=np.load(d+'/K.npy'); meta=json.load(open(d+'/geo.json')); geo=tuple(meta['geo'])
contour=shapely.wkt.loads(open(d+'/contour.wkt').read())
src=rasterio.open('user_data/ho_one/kirova.tif')
# truth
_,truth=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
from auto_polygons import auto_polygons
t=time.time()
pg=auto_polygons(B,K,src.transform,geo,src.crs,contour,hi=hi,lo=lo,merge_p=merge,min_ha=minha,log=lambda s: print(s,flush=True))
print('ap done', len(pg), round(time.time()-t,1),flush=True)
iou,s50,typ=polygon_scores(pg,truth)
print('RESULT hi=%s lo=%s merge=%s minha=%s -> polys=%d IoU=%.3f >=.5=%.0f%% type=%.0f%%'%(hi,lo,merge,minha,len(pg),iou,100*s50,100*typ),flush=True)
pg.to_file('/tmp/pred_tune.shp',encoding='utf-8')
