import time, os, sys, json
sys.path.insert(0,'.')
import rasterio, geopandas as gpd, shapely, numpy as np, torch
from gfdz_local import detect_ink, UNet2, predict
tif=sys.argv[1]; shp=sys.argv[2]; out=sys.argv[3]
os.makedirs(out,exist_ok=True)
src=rasterio.open(tif); g=gpd.read_file(shp).to_crs(src.crs)
from selfcheck import load
src,g=load(tif,shp)
mx,inkz=detect_ink(src)
contour=shapely.union_all(g.geometry.values)
model=UNet2(); model.load_state_dict(torch.load('user_data/m12/model.pt',map_location='cpu')); model.eval()
t=time.time()
B,K,geo=predict(src,model,contour.bounds,mx,inkz,stride=0.8,device='cpu',contour=contour,log=lambda s:None)
print('predict',B.shape,time.time()-t,flush=True)
np.save(os.path.join(out,'B.npy'),B)
np.save(os.path.join(out,'K.npy'),K)
json.dump({'geo':list(geo),'crs':src.crs.to_wkt()},open(os.path.join(out,'geo.json'),'w'))
# save contour as wkt
open(os.path.join(out,'contour.wkt'),'w').write(contour.wkt)
# save truth shp path reference
print('saved',flush=True)
