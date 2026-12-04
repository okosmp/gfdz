import sys,json,numpy as np,shapely,rasterio
sys.path.insert(0,'.')
from selfcheck import load, polygon_scores
from auto_polygons import auto_polygons
tag,mapname,hi,lo,merge,minha=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6])
src,truth=load('user_data/pairs_ho/%s.tif'%mapname,'user_data/pairs_ho/%s.shp'%mapname)
B=np.load('user_data/eval_%s/%s_B.npy'%(tag,mapname)); K=np.load('user_data/eval_%s/%s_K.npy'%(tag,mapname))
geo=tuple(json.load(open('user_data/eval_%s/%s_geo.json'%(tag,mapname)))['geo'])
contour=shapely.union_all(truth.geometry.values)
pg=auto_polygons(B,K,src.transform,geo,src.crs,contour,hi=hi,lo=lo,merge_p=merge,min_ha=minha,log=lambda s: None)
iou,s50,typ=polygon_scores(pg,truth)
print('RESULT %s hi=%.2f lo=%.2f merge=%.2f minha=%.2f -> polys=%d IoU=%.3f >=.5=%.0f%% type=%.0f%% truth=%d'%(mapname,hi,lo,merge,minha,len(pg),iou,100*s50,100*typ,len(truth)),flush=True)
