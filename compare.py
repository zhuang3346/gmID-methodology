"""Assess interpolation candidates on the old, development-only Spectre records."""
import csv
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np


FIELDS = ('ids','gm','gds','gmbs','gm_id','intrinsic_gain','cgg','cgd','vdsat_magnitude')
VARIANTS = {
    'linear':('plain',False,False,False),
    'signed_log':('plain',True,False,False),
    'inverse_length':('inverse',False,False,False),
    'log_length':('log',False,False,False),
    'recomputed':('plain',False,True,False),
    'log_length_recomputed':('log',False,True,False),
    'signed_log_recomputed':('plain',True,True,False),
    'signed_log_inverse_length':('inverse',True,False,False),
    'signed_log_inverse_recomputed':('inverse',True,True,False),
    'same_bin_linear':('plain',False,False,True),
}


def interpolate(db, points, variant, axes_nonlinear=()):
    length, logarithmic, reconcile, same_bin = VARIANTS[variant]
    indices, frac = [], []
    for i, axis in enumerate(db.axes):
        z = points[:,i]
        upper = np.clip(np.searchsorted(axis,z),1,len(axis)-1)
        lower = upper-1
        lo, hi = axis[lower],axis[upper]
        if (i==0 and length=='log') or i in axes_nonlinear:
            t=(np.log(z)-np.log(lo))/(np.log(hi)-np.log(lo))
        elif i==0 and length=='inverse':
            t=(1/z-1/lo)/(1/hi-1/lo)
        else:
            t=(z-lo)/(hi-lo)
        indices.append((lower,upper))
        frac.append(t)
    verts, weights = [], []
    for bits in product((0,1),repeat=4):
        idx=tuple(indices[i][bit] for i,bit in enumerate(bits))
        verts.append(idx)
        weights.append(np.prod([frac[i] if bit else 1-frac[i] for i,bit in enumerate(bits)],axis=0))
    weights=np.asarray(weights)
    valid=(np.asarray([db.valid[idx] for idx in verts])|(weights==0)).all(axis=0)
    for i,axis in enumerate(db.axes):
        valid &= (points[:,i]>=axis[0]-1e-14)&(points[:,i]<=axis[-1]+1e-14)
    if same_bin:
        lo,hi=(db.axes[0][idx] for idx in indices[0])
        for boundary in (500e-9,1200e-9):
            valid &= ~((lo < boundary-1e-15)&(hi > boundary+1e-15))
    out={}
    for name in FIELDS:
        values=np.asarray([db.fields[name][idx] for idx in verts])
        y=np.where(weights!=0,values,0)*weights
        y=y.sum(axis=0)
        if logarithmic:
            same=((values>0).all(axis=0)|(values<0).all(axis=0))
            y[same]=np.sign(values[0,same])*np.exp((np.log(abs(values[:,same]))*weights[:,same]).sum(axis=0))
        out[name]=np.where(valid,y,np.nan)
    if reconcile:
        out['gm_id']=out['gm']/abs(out['ids'])
        out['intrinsic_gain']=out['gm']/out['gds']
    return out


def stats(error, mask):
    z=error[mask]
    finite=z[np.isfinite(z)]
    if not len(finite):
        return [len(z),len(z),None,None,None]
    return [len(z),len(z)-len(finite),float(np.mean(finite)),float(np.percentile(finite,95)),float(np.max(finite))]


def study(db,path):
    from shape_interp import SHAPES,predict
    q={}
    with path.open(newline='',encoding='utf-8') as file:
        for row in csv.DictReader(file):
            p=tuple(float(row[k]) for k in db.coordinates)
            q.setdefault(p,{})[row['parameter']]=row
    points=np.array(list(q))
    actual={key:np.array([float(row[key]['actual']) for row in q.values()]) for key in FIELDS}
    floor={key:np.array([float(row[key]['denominator_floor']) for row in q.values()]) for key in FIELDS}
    ota=np.array([row['ids']['inversion']=='moderate' and row['ids']['region']=='positive_margin' for row in q.values()])
    variants={}
    residual={}
    for name in list(VARIANTS)+list(SHAPES):
        out=interpolate(db,points,name) if name in VARIANTS else predict(db,points,name)
        e={key:abs(out[key]-actual[key])/np.maximum(abs(actual[key]),floor[key]) for key in FIELDS}
        residual[name]=e
        variants[name]={key:dict(all=stats(e[key],np.ones(len(ota),dtype=bool)),ota=stats(e[key],ota),
                                 low_ota=stats(e[key],ota&(points[:,2]<.1))) for key in FIELDS}
    reported=np.array([float(row['gds']['relative']) for row in q.values()])
    np.testing.assert_allclose(residual['linear']['gds'],reported,rtol=1e-8,atol=1e-12)
    strata={}
    for dimension,axis_name in enumerate(db.coordinates):
        strata[axis_name]={}
        for k in np.unique(points[:,dimension]):
            layer=ota&(points[:,dimension]==k)
            if layer.any():
                strata[axis_name][format(k,'.10g')]={f:stats(residual['linear'][f],layer)
                                                     for f in ('ids','gm','gds','intrinsic_gain')}
    # Discrete pure second differences on full four-D cells quantify which axis
    # has large local curvature. This is a diagnostic, not causal decomposition.
    curvature={}
    for key in ('ids','gm','gds','intrinsic_gain'):
        values=db.fields[key]
        measure=[]
        for i,a in enumerate(db.axes):
            ix=np.clip(np.searchsorted(a,points[:,i])-1,1,len(a)-2)
            nearest=[np.clip(np.searchsorted(axis,points[:,j]),0,len(axis)-1) for j,axis in enumerate(db.axes)]
            nearest[i]=ix
            here=values[tuple(nearest)]
            left=nearest.copy();left[i]=ix-1
            right=nearest.copy();right[i]=ix+1
            spacing=np.diff(a)
            proportion=spacing[ix-1]/(spacing[ix]+spacing[ix-1])
            chord=(1-proportion)*values[tuple(left)]+proportion*values[tuple(right)]
            measure.append(stats(abs(chord-here)/np.maximum(abs(here),floor[key]),ota))
        curvature[key]=dict(zip(db.coordinates,measure))
    return dict(variants=variants,strata=strata,local_curvature=curvature,
                stat_fields=['n','missing','mean','p95','max'],sample_use='V1 held-out Spectre is V2 development only')


if __name__=='__main__':
    project=Path(sys.argv[1])
    bundle=project/('gmID'+chr(26597)+chr(34920))
    sys.path.insert(0,str(bundle))
    from lookup import DeviceLUT
    all_results={}
    for dev in ('nmos','pmos'):
        db=DeviceLUT(bundle/'data'/'lut'/(dev+'_full.npz'))
        all_results[dev]=study(db,project/'reports'/(dev+'_lut_holdout_points.csv'))
        print(dev, 'grid and old Spectre results compared',flush=True)
        del db
    Path(sys.argv[2]).write_text(json.dumps(all_results,indent=2)+'\n',encoding='utf-8')
