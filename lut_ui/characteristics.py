"""Trace measured sweep axes and invert gate curves without spanning invalid cells."""

from itertools import product
import math

import numpy as np

from lookup import LookupDomainError


COORDS = ('length', 'gate', 'drain', 'body')
VARIABLES = COORDS + ('gm_id', 'vov')
PARAMETERS = {
    'length': ('L', 'µm', 1e6), 'gate': ('VGS/VSG', 'V', 1),
    'drain': ('VDS/VSD', 'V', 1), 'body': ('VSB/VBS', 'V', 1),
    'vth': ('VTH 幅值', 'V', 1), 'vov': ('VOV', 'V', 1),
    'vgsteff': ('Vgsteff', 'V', 1), 'vdsat_magnitude': ('|VDSAT|', 'V', 1),
    'vdsat_margin_calc': ('饱和余量', 'V', 1),
    'drain_current_magnitude': ('ID 幅值', 'µA', 1e6),
    'current_density': ('ID/W', 'µA/µm', 1), 'gm': ('gm', 'µS', 1e6),
    'gds': ('gds', 'µS', 1e6), 'gmbs': ('gmbs', 'µS', 1e6),
    'gm_id': ('gm/ID', 'V⁻¹', 1), 'intrinsic_gain': ('gm/gds', 'V/V', 1),
    'intrinsic_gain_db': ('gm/gds', 'dB', 1), 'output_resistance': ('ro', 'kΩ', 1e-3),
    'body_effect_ratio': ('gmbs/gm', '', 1), 'gds_id': ('gds/ID', 'V⁻¹', 1),
    'ft_approx': ('近似 fT', 'GHz', 1e-9),
    'cgg': ('Cgg', 'fF', 1e15), 'cgs': ('Cgs', 'fF', 1e15),
    'cgd': ('Cgd', 'fF', 1e15), 'cgb': ('Cgb', 'fF', 1e15),
    'cgg_per_width': ('Cgg/W', 'fF/µm', 1e9), 'cgd_per_width': ('Cgd/W', 'fF/µm', 1e9),
    'square_vov': ('2/(gm/ID)', 'V', 1), 'sat_over_vov': ('|VDSAT|/VOV', '', 1),
}
JOIN_FIELDS = ('gm_id', 'current_density', 'intrinsic_gain', 'ft_approx',
               'vdsat_magnitude', 'vdsat_margin_calc')
DERIVATIONS = {'vov': ('gate','vth'), 'square_vov': ('gm_id',),
               'sat_over_vov': ('vdsat_magnitude','vov')}
VOV_FLOOR = 1e-3


def describe(device, field):
    label, unit, _ = PARAMETERS[field]
    return [label.split('/')[int(device == 'pmos')] if field in COORDS[1:] else label, unit]


def fields_for(keys):
    output = set(keys)
    for key in keys:
        if key in DERIVATIONS:
            output.update(fields_for(DERIVATIONS[key]))
    return output - set(DERIVATIONS) - set(COORDS)


def safe_div(numerator, denominator, minimum):
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(numerator, denominator, where=denominator>minimum,
                     out=np.full(denominator.shape,np.nan))


def derive(raw, coords):
    data = dict(raw, **dict(zip(COORDS, coords)))
    if 'vth' in data:
        data['vth'] = np.abs(data['vth'])
        data['vov'] = data['gate'] - data['vth']
    if 'gm_id' in data:
        data['square_vov'] = safe_div(2.,data['gm_id'],1e-9)
    if 'vov' in data and 'vdsat_magnitude' in data:
        data['sat_over_vov'] = safe_div(data['vdsat_magnitude'],data['vov'],VOV_FLOOR)
    return data


def trace(db, free_axis, fixed, fields):
    """Read each lattice line once and interpolate only between valid fixed-axis corners."""
    axes = db.axes
    size = len(axes[free_axis])
    if hasattr(db,'lookup_many'):
        coords=[axes[i] if i==free_axis else np.full(size,fixed[key]) for i,key in enumerate(COORDS)]
        p=np.column_stack(coords)
        output=db.lookup_many(p,set(fields)|{'ids'})
        valid=np.isfinite(output.pop('ids')) if 'ids' not in fields else np.isfinite(output['ids'])
        exact,_=db.exact_nodes(p)
        return output,coords,valid,'grid' if np.all(exact[valid]) else 'interpolated'
    requested = [slice(None) if index==free_axis else None for index in range(4)]
    corners = []
    for index, key in enumerate(COORDS):
        corners.append([(requested[index],1.)] if index==free_axis else
                       db._neighbors(axes[index], fixed[key]))
    valid = np.ones(size, dtype=bool)
    output = {name: np.zeros(size) for name in fields}
    for corner in product(*corners):
        indices, weights = zip(*corner)
        weight = math.prod(weights)
        valid &= db.valid[indices]
        for key, line in output.items():
            line += weight*db.fields[key][indices]
    for line in output.values():
        line[~valid] = np.nan
    coords = [axes[i] if i==free_axis else np.full(size,fixed[key]) for i,key in enumerate(COORDS)]
    return output, coords, valid, 'grid' if all(len(c)==1 for c in corners) else 'interpolated'


def gate_solutions(axis, values, targets, branch, margin=None, region='all'):
    exact = np.isclose(values[None,:], targets[:,None], atol=1e-10, rtol=1e-10)
    roots, messages = np.full(len(targets), np.nan), []
    for i,target in enumerate(targets):
        matches = exact[i]
        if np.any(matches[:-1] & matches[1:]):
            messages.append('flat')
            continue
        low, high = values[:-1]-target, values[1:]-target
        edge = np.flatnonzero((low*high<0)&~matches[:-1]&~matches[1:])
        hits = list(axis[matches])
        hits.extend(axis[edge] - low[edge]*(axis[edge+1]-axis[edge])/(high[edge]-low[edge]))
        # Match the selected saturation domain before deciding whether a solution is unique.
        if margin is not None and region!='all':
            sign = np.interp(hits,axis,margin)
            hits = [root for root,delta in zip(hits,sign)
                    if (delta>0 if region=='saturation' else delta<=0)]
        if not hits:
            messages.append('no_root')
        elif len(hits)>1 and branch is None:
            messages.append('multiple')
        else:
            roots[i] = max(hits) if branch=='highest_gate' else min(hits)
            messages.append('')
    return roots, messages


def setting(name, value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('请为 {} 输入有限数值。'.format(PARAMETERS[name][0]))
    if name in ('gm_id','vov') and value<=0:
        raise ValueError('反查目标必须大于零。')
    return value / PARAMETERS[name][2]


def analysis(db, values):
    device = values['device']
    scan, compare = values.get('scan'), values.get('compare')
    x, ys = values.get('x'), values.get('ys')
    if scan not in VARIABLES or compare not in VARIABLES+(None,):
        raise ValueError('请选择有效的扫描和比较变量。')
    slot = lambda key: 'gate' if key in ('gm_id','vov') else key
    if compare and slot(scan)==slot(compare):
        raise ValueError('扫描与比较变量不能同时确定同一个偏置。')
    if not isinstance(x,str) or x not in PARAMETERS or not isinstance(ys,list) or not 1<=len(ys)<=3:
        raise ValueError('请指定横轴和 1–3 个纵轴量。')
    if any(not isinstance(y,str) or y not in PARAMETERS for y in ys) or len(set(ys))!=len(ys):
        raise ValueError('纵轴参数无效或重复。')
    if len({PARAMETERS[y][1] for y in ys})>1:
        raise ValueError('同图多纵轴量应使用相同单位。')
    region, branch = values.get('region'), values.get('branch')
    if region not in ('all','saturation','nonpositive') or branch not in (None,'highest_gate','lowest_gate'):
        raise ValueError('请选择有效的工作区和反查策略。')
    bias = values.get('fixed')
    if not isinstance(bias,dict):
        raise ValueError('请填写固定偏置。')
    fixed = {key: setting(key,bias.get(key)) for key in COORDS if key not in (slot(scan),slot(compare))}
    selected = values.get('compare_values') if compare else [None]
    if not isinstance(selected,list) or not 1<=len(selected)<=8 or len(ys)*len(selected)>24:
        raise ValueError('请选择 1–8 个不同的比较值。')
    compare_si = [setting(compare,v) for v in selected] if compare else [None]
    if len(set(compare_si))!=len(compare_si):
        raise ValueError('比较值不能重复。')
    for key,value in fixed.items():
        db._neighbors(db.axes[COORDS.index(key)],value)
    if compare in COORDS:
        for value in compare_si:
            db._neighbors(db.axes[COORDS.index(compare)],value)
    reverse = scan if scan in ('gm_id','vov') else compare if compare in ('gm_id','vov') else None
    fields = fields_for([x]+ys+list(JOIN_FIELDS)+([reverse] if reverse else []))
    # A gate-axis search is required for inverse scans and inverse comparison targets.
    samples = db.axes[COORDS.index(scan)] if scan in COORDS else (
        np.arange(1,32.5,.5) if scan=='gm_id' else np.arange(.01,.601,.01))
    lines, counts = [], {}
    for compare_value, display in zip(compare_si,selected):
        fixed_line = dict(fixed)
        if compare in COORDS:
            fixed_line[compare] = compare_value
        if not reverse:
            raw, coords, valid, source = trace(db, COORDS.index(scan), fixed_line, fields)
            data = derive(raw, coords)
            statuses = [source if ok else 'invalid_domain' for ok in valid]
        else:
            statuses, rows = [], []
            for sample in samples if compare==reverse else [None]:
                if compare==reverse:
                    fixed_line[scan] = float(sample)
                raw, coords, _, source = trace(db,1,fixed_line,fields)
                model = derive(raw,coords)
                targets = np.asarray([compare_value] if compare==reverse else samples)
                margins = model['vdsat_margin_calc']
                roots, reasons = gate_solutions(db.axes[1],model[reverse],targets,branch,margins,region)
                for gate,reason in zip(roots,reasons):
                    row_coords = [float(gate) if key=='gate' else fixed_line[key] for key in COORDS]
                    rows.append(row_coords)
                    statuses.append(reason or ('grid' if source=='grid' and
                        np.any(np.isclose(db.axes[1],gate,rtol=0,atol=1e-12)) else 'interpolated'))
            coords = np.asarray(rows).T
            point_vectors = {key: np.full(len(statuses),np.nan) for key in fields}
            if hasattr(db,'lookup_many'):
                good=np.isfinite(coords[1])
                if good.any():
                    results=db.lookup_many(coords.T[good],fields)
                    for key,value in results.items():
                        point_vectors[key][good]=value
            for i,position in (() if hasattr(db,'lookup_many') else enumerate(zip(*coords))):
                if not math.isfinite(position[1]):
                    continue
                point = dict(zip(db.coordinates,position))
                for key,vector in point_vectors.items():
                    try:
                        vector[i] = db.lookup(key,**point)
                    except LookupDomainError:
                        pass
            data = derive(point_vectors,coords)
        margin = data['vdsat_margin_calc']
        for y in ys:
            rendered = []
            for i,status in enumerate(statuses):
                if status in ('grid','interpolated'):
                    if (region=='saturation' and not margin[i]>0) or (region=='nonpositive' and not margin[i]<=0):
                        status = 'region_filtered'
                    elif not (np.isfinite(data[x][i]) and np.isfinite(data[y][i])):
                        status = 'undefined_parameter'
                counts[status] = counts.get(status,0)+1
                numeric = [data[key][i]*PARAMETERS[key][2] for key in (x,y)+COORDS+JOIN_FIELDS]
                rendered.append([float(v) if np.isfinite(v) else None for v in numeric]+
                                [float(samples[i])*PARAMETERS[scan][2],status])
            prefix = ('{} = {:g} {} · '.format(describe(device,compare)[0],display,describe(device,compare)[1])
                      if compare else '')
            lines.append(dict(label=prefix+describe(device,y)[0],field=y,compare_value=display,points=rendered))
    return dict(lines=lines,counts=counts,x=describe(device,x),ys=[describe(device,y) for y in ys],
                scan=describe(device,scan),compare=describe(device,compare) if compare else None,
                fixed=[(describe(device,k)[0],v*PARAMETERS[k][2],describe(device,k)[1]) for k,v in fixed.items()],
                coordinate_labels=[describe(device,k)[0] for k in COORDS],
                reference='identity' if x=='vov' and ys==['vdsat_magnitude'] else None,
                device=device, process=db.metadata['process'], temperature=db.metadata['temperature_c'],
                width=db.metadata['width_m']*1e6)
