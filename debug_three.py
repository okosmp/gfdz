import time, os, sys, traceback
sys.path.insert(0,'.')
import rasterio, geopandas as gpd, shapely
import numpy as np
from selfcheck import load
src,g=load('user_data/ho_one/kirova.tif','user_data/ho_one/kirova.shp')
from gfdz_local import detect_ink, UNet2, predict
import torch
mx,inkz=detect_ink(src)
contour=shapely.union_all(g.geometry.values)
model=UNet2(); model.load_state_dict(torch.load('user_data/m12/model.pt',map_location='cpu')); model.eval()
B,K,geo=predict(src,model,contour.bounds,mx,inkz,stride=0.8,device='cpu',contour=contour,log=lambda s:None)
H,W=B.shape
print('B',B.shape,'mem',B.nbytes/1e9,flush=True)
from auto_polygons import boundary_mask, fill_nearest, hard_classes, label_types, adjacency, _UF, _relabel
aff=None
from affine import Affine
xa,ya,cx,cy=geo
from rasterio.transform import Affine as A
aff = src.transform * Affine.translation(xa,ya)*Affine.scale(1/cx,1/cy)
cut=boundary_mask(B,0.6,0.4,2,20,10)
print('boundary_mask done', cut.shape, flush=True)
from rasterio.features import rasterize
ins=rasterize([(contour,1)],out_shape=(H,W),transform=aff,fill=0)>0
cut=cut | ~ins
print('ins done', flush=True)
from scipy import ndimage as ndi
lab0,n=ndi.label(~cut)
print('label', n, flush=True)
cls,cconf=hard_classes(K,H,W)
print('hard_classes1', cls.shape, flush=True)
lab=fill_nearest(lab0.astype(np.int32))
print('fill_nearest', flush=True)
# replicate split_type
pa=(512.0/256.0)**2
cls_m,cf_m=hard_classes(K,H,W,win=15)
print('hard_classes2', flush=True)
tip,conf=label_types(lab0,cls_m,n)
print('label_types1', flush=True)
cls_s=np.where(cconf>=0.55,cls,0)
key=lab.astype(np.int64)*(12+2)+cls_s.astype(np.int64)
uniq,inv=np.unique(key,return_inverse=True)
piece=(inv.reshape(H,W)+1).astype(np.int32)
parent=(uniq//(12+2)).astype(np.int32)
ar=np.bincount(piece.ravel(),minlength=len(uniq)+1)[1:]*pa/1e4
keep=ar>=0.5
newid=np.where(keep,np.arange(1,len(uniq)+1)+n,parent)
lab=newid[piece-1].astype(np.int32)
_,rid=np.unique(lab,return_inverse=True)
lab=(rid.reshape(H,W)+1).astype(np.int32); n=int(lab.max())
tip,conf=label_types(lab,cls_m,n)
print('split done n=',n,flush=True)
# merge
uf=_UF(n+1)
merged=0
for key,(L,S) in adjacency(lab,B).items():
    a,b=key//(n+1),key%(n+1)
    if a==0 or b==0 or a==b: continue
    # skip class text; just merge if L small? We'll skip merge to test memory
# small fragments
print('skip merge; n=',n,flush=True)
print('DONE stepwise', flush=True)
