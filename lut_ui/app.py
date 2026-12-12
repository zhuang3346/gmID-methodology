"""Local gm/ID browser interface. Uses the existing lookup.py and NumPy."""

from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import math
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lookup import LookupDomainError
from final_model import FinalLUT
from lut_ui.characteristics import PARAMETERS, analysis, derive, describe


DEVICE_KEYS = {
    'nmos': ('VGS', 'VDS', 'VSB'),
    'pmos': ('VSG', 'VSD', 'VBS'),
}
GROUPS = (
    ('直流与偏置', ('gate','drain','body','drain_current_magnitude','current_density')),
    ('跨导与小信号', ('gm_id','gm','gds','gmbs','output_resistance','body_effect_ratio','gds_id')),
    ('增益与频率', ('intrinsic_gain','intrinsic_gain_db','ft_approx')),
    ('阈值与电压余量', ('vth','vov','vgsteff','square_vov','vdsat_magnitude','vdsat_margin_calc','sat_over_vov')),
    ('电容矩阵参数（保留模型符号）', ('cgg','cgs','cgd','cgb','cgg_per_width','cgd_per_width')),
)
SCALED = {'drain_current_magnitude','gm','gds','gmbs','cgg','cgd','cgs'}
EVIDENCE = json.loads(Path(__file__).with_name('evidence.json').read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def database(device):
    return FinalLUT(ROOT / 'data' / 'lut' / (device + '_full.npz'))


def number(values, field, label, minimum=0, positive=False):
    value = values.get(field)
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError('请填写有效的{}。'.format(label))
    if value < minimum or (positive and value == minimum):
        raise ValueError('{}必须{}。'.format(label, '大于零' if positive else '为非负值'))
    return value


def point_value(db, field, point):
    try:
        return db.lookup(field, **point)
    except LookupDomainError:
        return None


def readable_error(exc):
    message = str(exc)
    if message.startswith('Multiple gm/ID'):
        return '存在多个栅压解。请选择「最低栅压」或「最高栅压」，再查一次。'
    if message.startswith('No gm/ID root'):
        return '当前偏置下找不到符合条件的 gm/ID 工作点。请调整目标或检查饱和筛选。'
    if 'flat gate interval' in message:
        return '目标 gm/ID 落在平坦区间，无法确定唯一栅压。请微调目标值。'
    if 'outside' in message:
        return '有输入超出扫描范围。请检查 L 和偏置。'
    if 'invalid point' in message:
        return '四维插值缺少有效角点。请调整偏置，或用 Spectre 补测该工作点。'
    return message


def detailed_metrics(db, device, point, width, current=None, gm=None):
    coords = [point[key] for key in db.coordinates]
    raw_keys = {k for _, keys in GROUPS for k in keys}-{
        'gate','drain','body','vov','square_vov','sat_over_vov'}
    raw = {name: float(values[0]) for name,values in db.lookup_many([coords],raw_keys).items()}
    # Derived values stay null if any operand is unavailable.
    data = derive({name: value if value is not None else float('nan')
                   for name,value in raw.items()},coords)
    ref = db.metadata['width_m'] * 1e6
    scale = width / ref if width is not None else None
    groups = []
    for title, keys in GROUPS:
        rows = []
        for key in keys:
            label, unit = describe(device,key)
            value = data[key]*PARAMETERS[key][2]
            value = float(value) if math.isfinite(value) else None
            estimate = None
            if scale is not None and value is not None:
                if key in SCALED:
                    estimate = value*scale
                if key=='drain_current_magnitude':
                    estimate=current*PARAMETERS[key][2]
                if key=='gm':
                    estimate=gm*PARAMETERS[key][2]
                if key=='output_resistance':
                    estimate = value/scale
            rows.append([label,value,estimate,unit])
        groups.append([title,rows])
    warnings = []
    if width is not None:
        low, high = EVIDENCE['drawn_width_um']
        if not low<=width<=high:
            warnings.append('估算宽度超出模型分箱覆盖的绘制宽度范围（{}–{} µm）。'.format(low,high))
        guard = EVIDENCE['width_boundary_notice_um']
        crossed = [x for x in EVIDENCE['nominal_width_boundaries_um']
                   if min(width,ref)-guard<=x<=max(width,ref)+guard]
        if crossed:
            warnings.append('估算宽度接近或跨过名义分箱边界约 {} µm；实际边界含工艺角偏移。'.format(
                '、'.join(format(x,'g') for x in crossed)))
        tested = EVIDENCE['width_test_um']
        if not tested[0]<=width<=tested[-1]:
            warnings.append('估算宽度超出宽度对照范围 {}–{} µm。'.format(tested[0],tested[-1]))
        if device=='pmos' and width<1.2:
            warnings.append('PMOS 的 1 µm 宽度对照出现过 CMI-2426 模型告警。')
    return groups, ref, scale, warnings, float(data['vdsat_margin_calc'])


def query(values):
    if not isinstance(values, dict):
        raise ValueError('查询请求格式错误。')
    device = values.get('device')
    mode = values.get('mode')
    if not isinstance(device, str) or device not in DEVICE_KEYS or mode not in ('size', 'point'):
        raise ValueError('请选择器件和查询方式。')
    gate_key, drain_key, body_key = DEVICE_KEYS[device]
    length = number(values, 'length', '沟道长度', positive=True)
    drain = number(values, 'drain', drain_key)
    body = number(values, 'body', body_key)
    bias = {'L': length / 1e6, drain_key: drain, body_key: body}
    if not 0.18 <= length <= 2 or not 0 <= body <= 0.6 or drain < 0.05:
        raise ValueError('可用范围为 L 0.18–2 µm、反向体偏置 0–0.6 V、漏源电压至少 0.05 V。')
    if drain + body > 1.8 + 1e-12:
        raise ValueError('漏源电压与反向体偏置之和超过 1.8 V。')

    script = [
        'from final_model import FinalLUT',
        "d = FinalLUT('data/lut/{}_full.npz')".format(device),
    ]
    db = database(device)
    if mode == 'size':
        target = number(values, 'target', '目标 gm/ID', positive=True)
        gm = number(values, 'gm', '目标 gm', positive=True) / 1e6
        branch = values.get('branch')
        saturation = values.get('saturation')
        if branch not in (None, 'lowest_gate', 'highest_gate') or type(saturation) is not bool:
            raise ValueError('反查选项无效。')
        options = dict(bias, branch=branch, saturation=saturation)
        hint = values.get('gate_hint')
        if hint is None:
            gate = db.lookup_by_gmid(gate_key, target, **options)
        else:
            gate = number(values,'gate_hint','所选工作点的栅压')
            picked = dict(bias, **{gate_key:gate})
            if not math.isclose(db.lookup('gm_id', **picked),target, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError('选中的工作点与当前 gm/ID 不匹配，请重新选择。')
            if saturation and not db.lookup('vdsat_margin_calc', **picked)>0:
                raise ValueError('选中的工作点没有正饱和余量。')
        point = dict(bias, **{gate_key: gate})
        current,width = db.size_for_gm(gm,target,**options)
        cards = [
            ('初始宽度 W', width * 1e6, 'µm'),
            ('目标偏置电流 Iᴅ', current * 1e6, 'µA'),
            ('5 µm 参考栅压 ' + gate_key, gate, 'V'),
        ]
        if hint is None:
            script += [
                'bias = dict({})'.format(', '.join('{}={!r}'.format(k,v) for k,v in options.items())),
                "vg = d.lookup_by_gmid({!r}, {!r}, **bias)".format(gate_key, target),
                "current, width = d.size_for_gm({!r}, {!r}, **bias)".format(gm, target),
            ]
        else:
            script += [
                'vg = {!r}'.format(gate),
                'bias = dict({})'.format(', '.join('{}={!r}'.format(k,v) for k,v in options.items())),
                "current, width = d.size_for_gm({!r}, {!r}, **bias)".format(gm,target),
            ]
        script.append("print(vg, current * 1e6, width * 1e6)")
    else:
        gate = number(values, 'gate', gate_key)
        if gate + body > 1.8 + 1e-12:
            raise ValueError('栅源电压与反向体偏置之和超过 1.8 V。')
        point = dict(bias, **{gate_key: gate})
        target = db.lookup('gm_id', **point)
        cards = [
            ('跨导效率 gm/ID', target, 'V⁻¹'),
            ('漏极电流幅值 Iᴅ', db.lookup('drain_current_magnitude', **point) * 1e6, 'µA'),
            ('跨导 gm', db.lookup('gm', **point) * 1e6, 'µS'),
        ]
        script += [
            'bias = dict({})'.format(', '.join('{}={!r}'.format(k,v) for k,v in point.items())),
            "print(d.lookup('gm_id', **bias))",
            "print(d.lookup('drain_current_magnitude', **bias) * 1e6)",
            "print(d.lookup('gm', **bias) * 1e6)",
        ]
    groups, ref, scale, warnings, margin = detailed_metrics(db,device,point,
        width*1e6 if mode=='size' else None,current if mode=='size' else None,
        gm if mode=='size' else None)
    curve_values=db.lookup_many(db.gate_curve(bias),('gm_id',))['gm_id']
    curve=[(float(vg),float(g) if math.isfinite(g) else None) for vg,g in zip(db.axes[1],curve_values)]
    return dict(cards=cards, groups=groups, reference_width=ref, scale=scale, warnings=warnings,
                width_evidence={'nmos':2.60,'pmos':2.52}[device],
                margin=margin, curve=curve, marker=[gate,target],gate=gate_key,
                command='\n'.join(script))


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, data):
        self.send_bytes(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8'),
                        'application/json; charset=utf-8')

    def do_GET(self):
        assets = {'/':('index.html','text/html'), '/analysis.js':('analysis.js','application/javascript')}
        if self.path in assets:
            name, mime = assets[self.path]
            self.send_bytes(200, Path(__file__).with_name(name).read_bytes(),mime+'; charset=utf-8')
        elif self.path=='/catalogue':
            self.send_json(200,{device:{key:describe(device,key) for key in PARAMETERS}
                                for device in DEVICE_KEYS})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path not in ('/query','/analysis'):
            self.send_error(404)
            return
        if self.headers.get_content_type() != 'application/json':
            self.send_error(415)
            return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 4096:
                self.send_error(400)
                return
            values = json.loads(self.rfile.read(size))
            if self.path=='/analysis':
                if not isinstance(values,dict) or values.get('device') not in ('nmos','pmos'):
                    raise ValueError('请选择 NMOS 或 PMOS。')
                result = analysis(database(values['device']), values)
            else:
                result = query(values)
            self.send_json(200, result)
        except (ValueError, TypeError, OverflowError) as exc:
            self.send_json(422, {'error': readable_error(exc)})
        except (OSError, KeyError) as exc:
            print(exc, file=sys.stderr)
            self.send_json(500, {'error': '查表文件读取失败。请确认 NPZ 和同名 JSON 位于 data/lut。'})

    def log_message(self, format, *args):
        pass


def main():
    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        url = 'http://127.0.0.1:{}/'.format(server.server_port)
        print('gm/ID lookup: ' + url, flush=True)
        if '--no-browser' not in sys.argv:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
