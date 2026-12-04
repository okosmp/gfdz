import time, os, sys, json
sys.path.insert(0,'.')
import numpy as np, shapely, geopandas as gpd
from affine import Affine
from rasterio.transform import Affine as A
from scipy import ndimage as ndi
from rasterio.features import rasterize
d='user_data/stage1_kirova'
B=np.load(d+'/B.npy')
K=np.load(d+'/K.npy')
meta=json.load(open(d+'/geo.json'))
geo=tuple(meta['geo'])
contour=shapely.wkt.loads(open(d+'/contour.wkt').read())
print('B',B.shape,'contour area deg2',contour.area,flush=True)
from auto_polygons import boundary_mask
cut=boundary_mask(B,0.6,0.4,2,20,10)
print('cut frac',cut.mean(),flush=True)
xa,ya,cx,cy=geo
import rasterio
src=rasterio.open('user_data/ho_one/kirova.tif')
aff=src.transform*Affine.translation(xa,ya)*Affine.scale(1/cx,1/cy)
ins=rasterize([(contour,1)],out_shape=B.shape,transform=aff,fill=0)>0
print('ins frac',ins.mean(),flush=True)
cut=cut | ~ins
print('cut after contour frac',cut.mean(),flush=True)
lab0,n=ndi.label(~cut)
print('regions',n,flush=True)
# area of largest region in px
sz=np.bincount(lab0.ravel())
print('top region sizes', np.sort(sz)[-5:],flush=True)
print('total non-cut px', (~cut).sum(), 'of', cut.size,flush=True)
