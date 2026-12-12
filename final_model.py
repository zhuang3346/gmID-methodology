"""Portable NumPy runtime for the accepted V2.1 model."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from compare import FIELDS, interpolate
from frozen_helpers import boundary, crossing, invert
from lookup import DeviceLUT, LookupDomainError
from shape_interp import predict


BASE='cubic_drain_length_body'
DERIVED={
    'drain_current_magnitude','current_density','vdsat_margin_calc','saturation_proxy',
    'ft_approx','output_resistance','intrinsic_gain_db','body_effect_ratio','gds_id',
    'gm_per_width','gds_per_width','cgg_per_width','cgd_per_width',
}


class FinalLUT(DeviceLUT):
    def __init__(self,path,training=None):
        super().__init__(path)
        source=training or Path(path).with_name(self.metadata['device']+'_training.npz')
        with np.load(source,allow_pickle=False) as data:
            def mesh(name,fields):
                return SimpleNamespace(axes=tuple(data[name+'_axis'+str(i)] for i in range(4)),
                    valid=data[name+'_valid'],fields={key:data[name+'_'+key] for key in fields})
            self.patches={name:mesh(name,FIELDS) for name in ('train','expanded','geometry')}
            self.widths=data['widths']
            self.width_meshes=[mesh('w'+str(i),('ids','gm')) for i in range(len(self.widths))]
            for grid in self.width_meshes:
                unity=np.ones(grid.valid.shape)
                grid.fields.update({k:unity for k in FIELDS if k not in grid.fields})

    def exact_nodes(self,p):
        exact=np.ones(len(p),dtype=bool)
        indices=[]
        for i,nodes in enumerate(self.axes):
            j=np.clip(np.searchsorted(nodes,p[:,i]),1,len(nodes)-1)
            j=np.where(abs(nodes[j]-p[:,i])<abs(nodes[j-1]-p[:,i]),j,j-1)
            exact &= abs(nodes[j]-p[:,i])<1e-14
            indices.append(j)
        idx=tuple(indices)
        return exact & self.valid[idx],idx

    def optimized(self,p):
        estimate=predict(self,p,BASE)
        assigned=np.zeros(len(p),dtype=bool)
        for name in ('expanded','train','geometry'):
            mesh=self.patches[name]
            region=~assigned
            for i,axis in enumerate(mesh.axes):
                region &= (p[:,i]>=axis[0]-1e-14)&(p[:,i]<=axis[-1]+1e-14)
            if name=='train':
                region &= (p[:,0]<=500e-9+1e-15)|(p[:,0]>=1000e-9-1e-15)
            if not region.any():
                continue
            assigned |= region
            factors=interpolate(mesh,p[region],'signed_log')
            for key in FIELDS:
                f=factors[key]
                estimate[key][region]*=np.where(np.isfinite(f),f,1.)
        estimate['gm_id']=estimate['gm']/abs(estimate['ids'])
        estimate['intrinsic_gain']=estimate['gm']/estimate['gds']
        missing=~np.isfinite(estimate['ids'])
        if missing.any():
            border=boundary(self,p[missing])
            for key in FIELDS:
                estimate[key][missing]=border[key]
        exact,idx=self.exact_nodes(p)
        for key in FIELDS:
            estimate[key][exact]=self.fields[key][idx][exact]
        return estimate

    def lookup_many(self,p,keys):
        p=np.asarray(p,dtype=float).reshape(-1,4)
        asked=set(keys)
        result={}
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            if asked & (set(FIELDS)|DERIVED):
                core=self.optimized(p)
                result.update(core)
                current=abs(core['ids'])
                ref=self.metadata['width_m']
                gain=core['intrinsic_gain']
                margin=p[:,2]-core['vdsat_magnitude']
                result.update({
                    'current_density':current/ref,'drain_current_magnitude':current,
                    'vdsat_margin_calc':margin,'saturation_proxy':np.where(np.isfinite(margin),margin>0,np.nan),
                    'ft_approx':core['gm']/(2*np.pi*core['cgg']),
                    'output_resistance':1/core['gds'],'intrinsic_gain_db':20*np.log10(gain),
                    'body_effect_ratio':core['gmbs']/core['gm'],'gds_id':core['gds']/current,
                    **{key+'_per_width':core[key]/ref for key in ('gm','gds','cgg','cgd')},
                })
                exact,idx=self.exact_nodes(p)
                for key in asked&DERIVED:
                    result[key][exact]=self.fields[key][idx][exact]
        # Auxiliary model outputs were kept at V1 accuracy and use its strict mask.
        for key in asked-result.keys():
            vector=np.full(len(p),np.nan)
            for i,point in enumerate(p):
                try:
                    vector[i]=super()._at_point(key,point)
                except LookupDomainError:
                    pass
            result[key]=vector
        return {key:result[key] for key in keys}

    def _at_point(self,field,point):
        value=self.lookup_many([point],[field])[field][0]
        if not np.isfinite(value):
            raise LookupDomainError('Interpolation cell contains an invalid point for '+field)
        return int(value) if field in ('region','saturation_proxy') else float(value)

    def gate_curve(self,bias):
        length,drain,body=(bias[k] for k in (self.coordinates[0],*self.coordinates[2:]))
        axis=self.axes[1]
        return np.column_stack((np.full(len(axis),length),axis,np.full(len(axis),drain),np.full(len(axis),body)))

    def lookup_by_gmid(self,parameter,gm_id,branch=None,saturation=False,**bias):
        from lut_ui.characteristics import gate_solutions
        if not np.isfinite(gm_id) or gm_id<=0:
            raise ValueError('gm_id must be finite and positive')
        table=self.lookup_many(self.gate_curve(bias),('gm_id','vdsat_margin_calc'))
        gates,reasons=gate_solutions(self.axes[1],table['gm_id'],np.asarray([gm_id]),branch,
            table['vdsat_margin_calc'],'saturation' if saturation else 'all')
        if reasons[0]:
            explanations={'flat':'gm/ID equals the target across a flat gate interval',
                          'multiple':'Multiple gm/ID roots',
                          'no_root':'No gm/ID root in the requested operating domain'}
            raise LookupDomainError(explanations[reasons[0]])
        gate=float(gates[0])
        if parameter==self.coordinates[1]:
            return gate
        return self.lookup(parameter,**dict(bias,**{self.coordinates[1]:gate}))

    def width_curves(self,where):
        curves=[]
        with np.errstate(divide='ignore',invalid='ignore'):
            anchor=self.optimized(where)
            for mesh in self.width_meshes:
                factors=interpolate(mesh,where,'signed_log')
                ids=abs(anchor['ids'])*factors['ids']
                curves.append((ids,anchor['gm']*factors['gm']/ids))
        return curves

    def width_at_target(self,curves,gm_id,current):
        widths,currents=[],[]
        with np.errstate(invalid='ignore'):
            for w,(ids,ratio) in zip(self.widths,curves):
                value=crossing(self.axes[1],ratio,ids*1e6,gm_id)
                if value>0:
                    widths.append(w*1e6)
                    currents.append(value)
        if len(widths)<2:
            return float('nan')
        widths=np.asarray(widths)
        return invert(widths,np.asarray(currents)/widths,current*1e6,'current_linear')*1e-6

    def size_for_gm(self,gm,gm_id,branch=None,saturation=False,**bias):
        if not np.isfinite(gm) or gm<=0 or not np.isfinite(gm_id) or gm_id<=0:
            raise ValueError('请填写正的 gm 和 gm/ID。')
        current=gm/gm_id
        width=self.width_at_target(self.width_curves(self.gate_curve(bias)),gm_id,current)
        if not np.isfinite(width):
            raise LookupDomainError('没有能包围目标电流的实测宽度参考点。请检查偏置和目标，或用 Spectre 补测。')
        return current,width
