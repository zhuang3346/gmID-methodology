"""Local monotone cubic interpolation in signed log space, with V1 masks."""
import numpy as np

from compare import FIELDS,interpolate


SHAPES={'cubic_drain':(2,), 'cubic_drain_length':(0,2),
        'cubic_drain_length_body':(0,2,3)}


def tangent(secant_left,secant_right,wleft,wright,fallback):
    ok=np.isfinite(secant_left)&np.isfinite(secant_right)
    same=ok&((secant_left>0)==(secant_right>0))&(secant_left!=0)&(secant_right!=0)
    out=np.where(ok,0.,fallback)
    with np.errstate(divide='ignore',invalid='ignore'):
        value=(wleft+wright)/(wleft/secant_left+wright/secant_right)
    return np.where(same,value,out)


def reduce_axis(values,nodes,z,cubic):
    expand=(slice(None),)+(None,)*(values.ndim-2)
    if not cubic:
        x1,x2=[a[expand] for a in nodes.T]
        y1,y2=values[:,0],values[:,1]
        t=(z[expand]-x1)/(x2-x1)
        return np.where(t==0,y1,np.where(t==1,y2,(1-t)*y1+t*y2))
    x0,x1,x2,x3=[a[expand] for a in nodes.T]
    y0,y1,y2,y3=[values[:,i] for i in range(4)]
    h0,h,h3=x1-x0,x2-x1,x3-x2
    t=(z[expand]-x1)/h
    d=(y2-y1)/h
    with np.errstate(divide='ignore',invalid='ignore'):
        dl=np.where(h0>0,(y1-y0)/h0,np.nan)
        dr=np.where(h3>0,(y3-y2)/h3,np.nan)
    m1=tangent(dl,d,2*h+h0,h+2*h0,d)
    m2=tangent(d,dr,2*h3+h,h3+2*h,d)
    result=(2*t**3-3*t**2+1)*y1+(t**3-2*t**2+t)*h*m1+(-2*t**3+3*t**2)*y2+(t**3-t**2)*h*m2
    result=np.clip(result,np.minimum(y1,y2),np.maximum(y1,y2))
    return np.where(t==0,y1,np.where(t==1,y2,result))


def predict(db,points,method):
    fallback=interpolate(db,points,'signed_log_inverse_recomputed')
    custom=SHAPES[method]
    indexes,coords,at=[],[],[]
    for i,axis in enumerate(db.axes):
        pos=points[:,i]
        hi=np.clip(np.searchsorted(axis,pos),1,len(axis)-1)
        lo=hi-1
        ids=[np.maximum(lo-1,0),lo,hi,np.minimum(hi+1,len(axis)-1)] if i in custom else [lo,hi]
        idx=np.column_stack(ids)
        indexes.append(idx)
        a=axis[idx]
        coords.append(-1/a if i==0 else a)
        at.append(-1/pos if i==0 else pos)
    selection=[]
    for axis,item in enumerate(indexes):
        shape=[len(points)]+[1]*4
        shape[axis+1]=item.shape[1]
        selection.append(item.reshape(shape))
    valid=db.valid[tuple(selection)]
    result={}
    for key in FIELDS:
        values=db.fields[key][tuple(selection)]
        sign=np.sign(fallback[key])
        same_sign=(np.sign(values)==sign[:,None,None,None,None])
        with np.errstate(divide='ignore',invalid='ignore'):
            y=np.where(valid&same_sign,np.log(abs(values)),np.nan)
        # Starting at VSB gives a fixed axis order and avoids NumPy axis moves.
        for axis in reversed(range(4)):
            y=np.moveaxis(y,axis+1,1)
            y=reduce_axis(y,coords[axis],at[axis],axis in custom)
        estimate=np.exp(y)*sign
        result[key]=np.where(np.isfinite(estimate)&np.isfinite(fallback[key]),estimate,fallback[key])
    result['gm_id']=result['gm']/abs(result['ids'])
    result['intrinsic_gain']=result['gm']/result['gds']
    return result
