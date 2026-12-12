"""Functions from the frozen V2.1 acceptance implementation."""
import numpy as np
from compare import FIELDS
from shape_interp import predict

def boundary(db,p):
    """Preserve each requested voltage as the barycenter of valid body layers."""
    p=np.asarray(p)
    vb=db.axes[3]
    upper=np.clip(np.searchsorted(vb,p[:,3]),1,len(vb)-1)
    lo,hi=vb[upper-1],vb[upper]
    t=(p[:,3]-lo)/(hi-lo)
    legal=(p[:,3]>=0)&(p[:,3]<=.6)&(p[:,1]>=0)&(p[:,2]>=.05)
    legal&=(p[:,1]+p[:,3]<=1.8+1e-12)&(p[:,2]+p[:,3]<=1.8+1e-12)
    first=p.copy();second=p.copy()
    first[:,3]=lo;second[:,3]=hi
    for axis in (1,2):
        second[:,axis]=np.minimum(p[:,axis],1.8-hi)
        first[:,axis]=np.minimum(p[:,axis]+t*(hi-lo),1.8-lo)
        # Leave both voltages at the requested value where the upper layer permits.
        keep=p[:,axis]<=1.8-hi
        first[keep,axis]=p[keep,axis]
        change=(~keep)&(t<1-1e-12)
        first[change,axis]=(p[change,axis]-t[change]*second[change,axis])/(1-t[change])
    for layer in (first,second):
        for i in (1,2):
            nodes=db.axes[i]
            ix=np.argmin(abs(layer[:,i,None]-nodes[None,:]),axis=1)
            hit=abs(nodes[ix]-layer[:,i])<1e-12
            layer[hit,i]=nodes[ix[hit]]
    a=predict(db,first,'cubic_drain_length_body')
    b=predict(db,second,'cubic_drain_length_body')
    result={}
    for key in FIELDS:
        x,y=a[key],b[key]
        with np.errstate(invalid='ignore',divide='ignore'):
            same=(x*y>0)
            blended=np.where(same,np.sign(x)*np.exp((1-t)*np.log(abs(x))+t*np.log(abs(y))),
                             (1-t)*x+t*y)
        result[key]=np.where(legal,np.where(t==0,x,np.where(t==1,y,blended)),np.nan)
    result['gm_id']=result['gm']/abs(result['ids'])
    result['intrinsic_gain']=result['gm']/result['gds']
    return result


def crossing(axis,ratio,density,target):
    exact=np.isclose(ratio,target,rtol=1e-10,atol=1e-10)
    hits=np.flatnonzero(exact)
    edge=np.flatnonzero(((ratio[1:]-target)*(ratio[:-1]-target)<0)&~exact[:-1]&~exact[1:])
    if len(hits)+len(edge)!=1:
        return float('nan')
    if len(hits):
        return density[hits[0]]
    i=edge[0]
    t=(target-ratio[i])/(ratio[i+1]-ratio[i])
    return density[i]+t*(density[i+1]-density[i])


def invert(w,density,target,method):
    # w in um; target is I expressed in uA because density is A/m.
    if method=='current_linear':
        current=w*density
        if not np.all(np.diff(current)>0) or not current[0]<=target<=current[-1]:
            return float('nan')
        return np.interp(target,current,w)
    def evaluate(v):
        if method=='density_log_width':
            d=np.interp(np.log(v),np.log(w),density)
        else:
            d=np.interp(-1/v,-1/w,density)
        return v*d
    left,right=w[0],w[-1]
    probes=np.linspace(left,right,41)
    if not np.all(np.diff([evaluate(p) for p in probes])>0) or not evaluate(left)<=target<=evaluate(right):
        return float('nan')
    for _ in range(35):
        mid=(left+right)/2
        if evaluate(mid)<target:
            left=mid
        else:
            right=mid
    return (left+right)/2
