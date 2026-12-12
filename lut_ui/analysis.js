/* Device characteristics on the same four-dimensional reference LUT. */
(() => {
'use strict';
const config = el('analysis-form');
const input = name => config.elements.namedItem(name);
const coordinates = ['length','gate','drain','body'];
const compareValues = {
  length:[.18,.24,.36,.5,.75,1,1.5,2], gate:[.35,.45,.55,.65,.8,1.0,1.2],
  drain:[.05,.1,.2,.3,.6,.9,1.2,1.8], body:[0,.1,.2,.3,.4,.5,.6],
  gm_id:[8,10,12,15,18,20,22], vov:[.025,.05,.1,.15,.2,.3],
};
const chosenDefaults = {length: compareValues.length, gate:[.45,.55,.65], drain:[.1,.3,.6,1.2],
  body:[0,.2,.4,.6], gm_id:[10,15,20], vov:[.05,.1,.2]};
const fixed = {length:.36, gate:.6, drain:.6, body:0};
const palette = ['#087466','#286ba9','#ad4f27','#6a528d','#8f670a','#bd4270','#32585b','#526524'];
const dash = ['', '8 4', '2 4', '9 4 2 4'];
const preset = [
  ['gm_id','current_density'], ['gm_id','intrinsic_gain'], ['gm_id','intrinsic_gain_db'],
  ['gm_id','ft_approx'], ['gm_id','vdsat_magnitude'], ['gm_id','cgg_per_width'],
  ['gm_id','cgd_per_width'], ['gm_id','body_effect_ratio'], ['gm_id','gds_id'],
  ['gm_id','gate'], ['gate','drain_current_magnitude'], ['gate','gm'], ['gate','gm_id'],
  ['drain','drain_current_magnitude','drain','length'], ['drain','gds','drain','length'],
  ['drain','intrinsic_gain','drain','length'], ['body','vth','body','length'],
  ['vov','vdsat_magnitude'], ['gate','sat_over_vov'],
  ['gm_id','model_comparison','gate',''],
  ['length','sat_over_vov','length','vov']
];
const modelYs = ['vdsat_magnitude','vov','square_vov'];
const short = {
  grid:'实扫网格', interpolated:'插值', invalid_domain:'缺少有效角点',
  undefined_parameter:'参数未定义', region_filtered:'工作区筛除',
  no_root:'无解', multiple:'多解', flat:'反查平坦区'
};
let catalogue, result, request, view, shown = [], hits = [], selected, dragging;
let compareKey = '';
const svg = el('plot');
const NS = 'http://www.w3.org/2000/svg';
const extent = {l:79,r:897,t:82,b:440};
const svgWidth=925;

const description = key => catalogue[input('device').value][key];
const label = key => description(key).filter(Boolean).join(' · ');
const updateSelect = (node, choices, value) => {
  node.replaceChildren(...choices.map(([key,title])=>{
    const choice=create('option',title); choice.value=key; return choice;
  }));
  if (choices.some(([key])=>key===value)) node.value=value;
};
const slot = key => ['gm_id','vov'].includes(key) ? 'gate' : key;
function persistFixed() {
  el('fixed-conditions').querySelectorAll('input').forEach(node => fixed[node.name] = node.value);
}
function parameterOptions(key) {
  return Object.keys(catalogue[input('device').value]).map(key=>[key,label(key)]);
}
function updateConditions(rebuildCompare=false) {
  const scan=input('scan').value;
  const compare=input('compare');
  updateSelect(compare,[['','单条曲线'],...Object.keys(compareValues)
    .filter(k=>slot(k)!==slot(scan)).map(k=>[k,label(k)])],compare.value);
  const key=compare.value;
  el('compare-options').hidden=!key;
  if (rebuildCompare || compareKey!==key) {
    el('compare-picks').replaceChildren(...(compareValues[key]||[]).map(v=>{
      const node=create('label',undefined,'check');
      const box=create('input'); box.type='checkbox'; box.value=v;
      box.checked=chosenDefaults[key].includes(v);
      node.append(box,document.createTextNode(format(v)));
      return node;
    }));
    input('custom').value='';
    compareKey=key;
  }
  el('analysis-branch').hidden=[scan,key].every(k=>!['gm_id','vov'].includes(k));
  el('fixed-conditions').replaceChildren(...coordinates
    .filter(k=>![slot(scan),slot(key)].includes(k))
    .map(k=>{
      const [name,unit]=description(k);
      const node=create('label',undefined,'field');
      const wrap=create('span',undefined,'box'), number=create('input');
      number.name=k; number.type='number'; number.step='any'; number.required=true;
      number.value=fixed[k];
      wrap.append(number,create('span',unit,'unit'));
      node.append(create('span',name),wrap);
      return node;
    }));
}
function applyPreset() {
  persistFixed();
  const index=Number(input('preset').value)-1;
  if (index<0) return;
  const [x,y,scan='gate',compare='length']=preset[index];
  input('x').value=x; input('y').value=y; input('scan').value=scan;
  updateConditions();
  input('compare').value=compare;
  updateConditions(true);
  el('reference').checked=x==='vov' && y==='vdsat_magnitude';
}
function setLabels() {
  const oldPreset=input('preset').value;
  updateSelect(input('preset'),[['0','自定义'],...preset.map(([x,y],i)=>[
    String(i+1), String(i+1).padStart(2,'0')+' · '+description(x)[0]+' → '+
    (y==='model_comparison'?'三种电压对比':label(y))
  ])],oldPreset || '2');
  updateSelect(input('x'),parameterOptions(),input('x').value);
  updateSelect(input('y'),[...parameterOptions(),['model_comparison','三种电压对比']],input('y').value);
  updateSelect(input('scan'),Object.keys(compareValues).map(k=>[k,label(k)]),input('scan').value);
  updateConditions();
}
function status(message,error=false) {
  const box=el('analysis-status');
  box.hidden = !message; box.textContent=message;
  box.classList.toggle('error',error);
}
function payload() {
  const compare=input('compare').value || null;
  const custom=input('custom').value.trim();
  let values=[];
  if (compare) {
    if (custom) {
      const parts=custom.split(/[,，]/).map(part=>part.trim());
      if (parts.some(v=>!v || !Number.isFinite(Number(v)))) throw new Error('请输入以逗号分隔的有效数值。');
      values=parts.map(Number);
    } else {
      values=Array.from(el('compare-picks').querySelectorAll(':checked'),node=>Number(node.value));
    }
  }
  const y=input('y').value;
  return {device:input('device').value, x:input('x').value, ys:y==='model_comparison'?modelYs:[y],
    scan:input('scan').value, compare, compare_values:values, preset:Number(input('preset').value),
    region:input('region').value, branch:input('branch').value || null,
    fixed:Object.fromEntries(Array.from(el('fixed-conditions').querySelectorAll('input'),
      node=>[node.name,node.valueAsNumber]))};
}
function axisScale(index) { return el(index?'yscale':'xscale').value; }
const transform = (v,i) => axisScale(i)==='log' ? Math.log10(v) : v;
const untransform = (v,i) => axisScale(i)==='log' ? 10**v : v;
function xyValid(p) {
  return (p[13]==='grid' || p[13]==='interpolated') &&
    p.slice(0,2).every((v,i)=>v!==null && (axisScale(i)!=='log' || v>0));
}
function automaticView() {
  const pairs = result.lines.flatMap((line,i)=>shown[i]?line.points.filter(xyValid):[]);
  if (!pairs.length) return null;
  return [0,1].map(i=>{
    const values=pairs.map(p=>transform(p[i],i));
    const low=Math.min(...values), high=Math.max(...values);
    const pad=(high-low)*.045 || (axisScale(i)==='log'?.15:Math.max(Math.abs(low)*.04,.005));
    return [low-pad,high+pad];
  });
}
function svgNode(tag, attrs, content) {
  const node=document.createElementNS(NS,tag);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
  if (content !== undefined) node.textContent=content;
  return node;
}
function displayAxis(a) { return a.filter(Boolean).join(' [')+(a[1]?']':''); }
function yAxis() {
  const [head,unit]=result.ys[0];
  return result.ys.length===1 ? displayAxis([head,unit]) : '电压 ['+unit+']';
}
function reportCounts(logSkipped) {
  const entries=Object.entries(result.counts).map(([key,value])=>short[key]+' '+value);
  if (logSkipped) entries.push('对数轴省略非正值 '+logSkipped);
  el('analysis-counts').textContent=entries.join(' · ')+
    (request.ys.includes('sat_over_vov')?'。VOV ≤ 1 mV 时不计算比值。':'')+
    (request.ys.includes('square_vov')?'。2/(gm/ID) 为理想强反型平方律参考。':'')+
    (request.ys.some(k=>['gds','intrinsic_gain','intrinsic_gain_db'].includes(k))?
      '。低漏源电压附近的增益和 gds 插值误差较大。':'');
}
function renderPlot() {
  if (!result) return;
  hits=[];
  const lines=result.lines.filter((_,i)=>shown[i]);
  const svgHeight=498+Math.ceil(lines.length/4)*22;
  svg.setAttribute('viewBox','0 0 '+svgWidth+' '+svgHeight);
  svg.setAttribute('width',svgWidth); svg.setAttribute('height',svgHeight);
  svg.replaceChildren(svgNode('rect',{width:svgWidth,height:svgHeight,fill:'#ffffff'}));
  function text(x,y,value,opts={}) {
    svg.append(svgNode('text',Object.assign({x,y,fill:'#172b27','font-family':'Segoe UI, Microsoft YaHei, sans-serif',
      'font-size':13},opts),value));
  }
  function line(x1,y1,x2,y2,opts={}) {
    svg.append(svgNode('line',Object.assign({x1,y1,x2,y2,stroke:'#dbe5e2'},opts)));
  }
  const horizontal=displayAxis(result.x), vertical=yAxis();
  const context=result.device.toUpperCase()+' · TSMC18RF · '+result.process.toUpperCase()+
    ' · '+result.temperature+' °C · Wref = '+format(result.width)+' µm';
  const fixedLabel=result.fixed.map(([key,value,unit])=>key+' = '+format(value)+' '+unit).join('   ·   ');
  text(extent.l,22,vertical+' vs '+horizontal,{'font-size':19,'font-weight':700});
  text(extent.l,43,context);
  text(extent.l,63,'扫描 '+result.scan[0]+(fixedLabel?'   ·   '+fixedLabel:''),{fill:'#526463'});
  let logSkipped=0;
  result.lines.forEach((series,i)=>{if (shown[i]) series.points.forEach(p=>{
    if ((p[13]==='grid'||p[13]==='interpolated')&&!xyValid(p)) logSkipped++;
  });});
  reportCounts(logSkipped);
  view=view || automaticView();
  if (!view) { text(extent.l,125,'当前设置没有可绘制的点。请检查工作区或坐标比例。'); return; }
  const axis=[ [extent.l,extent.r], [extent.b,extent.t] ];
  const coord=(v,i)=>axis[i][0]+(axis[i][1]-axis[i][0])*(v-view[i][0])/(view[i][1]-view[i][0]);
  const px=(v,i)=>coord(transform(v,i),i);
  for(let i=0;i<2;i++) {
    for (let k=0;k<=5;k++) {
      const at=view[i][0]+(view[i][1]-view[i][0])*k/5;
      const pixel=coord(at,i);
      if (i===0) {
        if (el('grid').checked) line(pixel,extent.t,pixel,extent.b);
        text(pixel,extent.b+19,format(untransform(at,i)),{'text-anchor':'middle'});
      } else {
        if (el('grid').checked) line(extent.l,pixel,extent.r,pixel);
        text(extent.l-8,pixel+4,format(untransform(at,i)),{'text-anchor':'end'});
      }
    }
  }
  svg.append(svgNode('rect',{x:extent.l,y:extent.t,width:extent.r-extent.l,
    height:extent.b-extent.t,fill:'none',stroke:'#77938b'}));
  text((extent.r+extent.l)/2,extent.b+40,horizontal+(axisScale(0)==='log'?' · log':''),{'text-anchor':'middle'});
  const middle=(extent.t+extent.b)/2;
  text(18,middle,vertical+(axisScale(1)==='log'?' · log':''),{'text-anchor':'middle',transform:'rotate(-90 18 '+middle+')'});
  const clip=svgNode('clipPath',{id:'chart-clip'});
  clip.append(svgNode('rect',{x:extent.l,y:extent.t,width:extent.r-extent.l,height:extent.b-extent.t}));
  svg.append(clip);
  const plot=svgNode('g',{'clip-path':'url(#chart-clip)'});
  svg.append(plot);
  const color=i=>palette[i%palette.length];
  if (result.reference && el('reference').checked) {
    const a=Math.max(untransform(view[0][0],0),untransform(view[1][0],1),0);
    const b=Math.min(untransform(view[0][1],0),untransform(view[1][1],1));
    if (b>a) {
      let referencePath='';
      for(let i=0;i<=50;i++){
        const v=a+(b-a)*i/50;
        referencePath+=(i?'L':'M')+px(v,0)+' '+px(v,1)+' ';
      }
      plot.append(svgNode('path',{d:referencePath,fill:'none',stroke:'#85735e','stroke-width':1.5,'stroke-dasharray':'6 5'}));
      text(extent.r,63,'参考线  |VDSAT| = VOV',{'text-anchor':'end',fill:'#6f5b48','font-size':12});
    }
  }
  let legendIndex=0;
  result.lines.forEach((series,i)=>{
    if (!shown[i]) return;
    let path='', segment=[];
    const finish=()=>{
      if (segment.length===1) plot.append(svgNode('circle',{cx:segment[0][0],cy:segment[0][1],r:3,fill:color(i)}));
      segment=[];
    };
    for (const p of series.points) {
      if (!xyValid(p)) {finish(); continue;}
      const sx=px(p[0],0),sy=px(p[1],1);
      path+=(segment.length?'L':'M')+sx.toFixed(2)+' '+sy.toFixed(2)+' ';
      segment.push([sx,sy]);
      if (sx>=extent.l&&sx<=extent.r&&sy>=extent.t&&sy<=extent.b) hits.push({sx,sy,p,i});
    }
    finish();
    plot.append(svgNode('path',{d:path,fill:'none',stroke:color(i),'stroke-width':2,
      'stroke-linejoin':'round','stroke-dasharray':dash[Math.floor(i/palette.length)%dash.length]}));
    const col=legendIndex%4, row=Math.floor(legendIndex/4), lx=extent.l+col*205, ly=498+row*22;
    line(lx,ly-4,lx+18,ly-4,{stroke:color(i),'stroke-width':2,'stroke-dasharray':dash[Math.floor(i/palette.length)%dash.length]});
    text(lx+23,ly,series.label,{'font-size':11});
    legendIndex++;
  });
  if (selected && shown[selected.i] && xyValid(selected.p)) {
    plot.append(svgNode('circle',{cx:px(selected.p[0],0),cy:px(selected.p[1],1),r:5,
      fill:'#d05227',stroke:'#ffffff','stroke-width':2}));
  }
}
function drawLegend() {
  el('legend').replaceChildren(...result.lines.map((line,i)=>{
    const button=create('button',undefined);
    button.type='button'; button.setAttribute('aria-pressed',String(shown[i]));
    const mark=create('i'); mark.style.setProperty('--swatch',palette[i%palette.length]);
    button.append(mark,document.createTextNode(line.label));
    button.addEventListener('click',()=>{shown[i]=!shown[i];button.setAttribute('aria-pressed',String(shown[i]));view=null;renderPlot();});
    return button;
  }));
}
function svgPoint(event) {
  return new DOMPoint(event.clientX,event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}
function nearestPoint(event) {
  const pos=svgPoint(event);
  let best=null, distance=14**2;
  for (const hit of hits) {
    const d=(hit.sx-pos.x)**2+(hit.sy-pos.y)**2;
    if (d<distance) {best=hit;distance=d;}
  }
  return best;
}
function details(hit) {
  const descriptors=[
    ...result.coordinate_labels.map((name,i)=>[name,i?'V':'µm']),
    ['gm/ID','V⁻¹'],['ID/W','µA/µm'],['gm/gds','V/V'],['近似 fT','GHz'],
    ['|VDSAT|','V'],['饱和余量','V']
  ];
  return descriptors.map(([name,unit],i)=>name+' '+format(hit.p[i+2])+' '+unit);
}
function selectPoint(hit) {
  selected=hit; renderPlot();
  el('selected-point').hidden=false;
  el('selected-list').replaceChildren(...details(hit).map(text=>create('div',text)));
  el('use-point').disabled=!(hit.p[6]>0 && hit.p[7]>0);
}
function moveView(dx,dy,original) {
  const shift=[-dx/(extent.r-extent.l),dy/(extent.b-extent.t)];
  view=original.map(([a,b],i)=>[a+(b-a)*shift[i],b+(b-a)*shift[i]]);
  renderPlot();
}
svg.addEventListener('pointerdown',e=>{
  if(!view || e.button!==0) return;
  const pos=svgPoint(e);
  dragging={x:pos.x,y:pos.y,view:view.map(pair=>pair.slice()),moved:false};
  svg.setPointerCapture(e.pointerId);
});
svg.addEventListener('pointermove',e=>{
  if (dragging) {
    const pos=svgPoint(e), dx=pos.x-dragging.x, dy=pos.y-dragging.y;
    if (dragging.moved || Math.hypot(dx,dy)>5) {
      dragging.moved=true; moveView(dx,dy,dragging.view); el('plot-tip').hidden=true; return;
    }
  }
  const hit=nearestPoint(e), tip=el('plot-tip');
  tip.hidden=!hit;
  if (!hit) return;
  tip.textContent=result.lines[hit.i].label+'\n'+
    displayAxis(result.x)+' '+format(hit.p[0])+' · '+format(hit.p[1])+'\n'+
    details(hit).slice(0,5).join(' · ');
  const bounds=el('plot-wrap').getBoundingClientRect();
  tip.style.left=Math.min(bounds.width-tip.offsetWidth-4,Math.max(0,e.clientX-bounds.left+12))+'px';
  tip.style.top=Math.max(0,e.clientY-bounds.top-tip.offsetHeight-12)+'px';
});
svg.addEventListener('pointerleave',()=>el('plot-tip').hidden=true);
svg.addEventListener('pointerup',e=>{
  if (dragging && !dragging.moved) { const hit=nearestPoint(e); if(hit) selectPoint(hit); }
  dragging=null;
});
svg.addEventListener('pointercancel',()=>dragging=null);
svg.addEventListener('wheel',e=>{
  if (!view) return;
  const pos=svgPoint(e);
  if(pos.x<extent.l||pos.x>extent.r||pos.y<extent.t||pos.y>extent.b) return;
  e.preventDefault();
  const scale=e.deltaY>0?1.19:.84;
  const share=[(pos.x-extent.l)/(extent.r-extent.l),(extent.b-pos.y)/(extent.b-extent.t)];
  const next=view.map(([a,b],i)=>{
    const center=a+share[i]*(b-a);
    return [center+(a-center)*scale,center+(b-center)*scale];
  });
  if (next.every(([a,b])=>b-a>1e-9 && b-a<1e9)) {view=next;renderPlot();}
},{passive:false});
el('use-point').addEventListener('click',()=>{if(selected)linkWorkpoint(result.device,selected.p);});
for (const key of ['xscale','yscale','grid','reference']) el(key).addEventListener('change',()=>{
  if(key.endsWith('scale')) view=null;
  renderPlot();
});
el('reset-view').addEventListener('click',()=>{
  view=null;
  ['xmin','xmax','ymin','ymax'].forEach(key=>el(key).value='');
  status('');renderPlot();
});
el('apply-range').addEventListener('click',()=>{
  const base=view || automaticView();
  if (!base) return status('先生成有数据的曲线。',true);
  const next=['x','y'].map((key,i)=>['min','max'].map((end,j)=>{
    const box=el(key+end);
    return box.value ? transform(box.valueAsNumber,i) : base[i][j];
  }));
  if (next.some(([a,b])=>!Number.isFinite(a)||!Number.isFinite(b)||a>=b)) {
    return status('坐标最小值必须小于最大值，对数范围必须为正。',true);
  }
  view=next;status('');renderPlot();
});

function download(name,blob) {
  const link=create('a'); link.download=name; link.href=URL.createObjectURL(blob);
  document.body.append(link); link.click(); link.remove();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
function plotString() {
  return new XMLSerializer().serializeToString(svg);
}
const fileBase=()=>result.device+'_gmID_'+request.x+'_vs_'+request.ys.join('-');
el('save-svg').addEventListener('click',()=>download(fileBase()+'.svg',
  new Blob([plotString()],{type:'image/svg+xml;charset=utf-8'})));
el('save-png').addEventListener('click',()=>{
  const blob=new Blob([plotString()],{type:'image/svg+xml;charset=utf-8'}), url=URL.createObjectURL(blob);
  const img=new Image();
  img.onload=()=>{
    const canvas=create('canvas'); canvas.width=img.naturalWidth*3;canvas.height=img.naturalHeight*3;
    canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
    canvas.toBlob(blob=>{if(blob) download(fileBase()+'.png',blob);},'image/png');
    URL.revokeObjectURL(url);
  };
  img.onerror=()=>{URL.revokeObjectURL(url);status('PNG 生成失败，请尝试 SVG 导出。',true);};
  img.src=url;
});
el('save-config').addEventListener('click',()=>download(fileBase()+'.json',new Blob([
  JSON.stringify({query:request,plot:{xscale:axisScale(0),yscale:axisScale(1),grid:el('grid').checked,
    reference:el('reference').checked,range:view?.map((pair,i)=>pair.map(v=>untransform(v,i))),
    visibleCurves:result.lines.filter((_,i)=>shown[i]).map(line=>line.label)}},null,2)
],{type:'application/json'})));
el('save-csv').addEventListener('click',()=>{
  const csv = items=>items.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',');
  const rows=[csv(['device','process','temperature_C','width_ref_um','series','x_parameter','x_unit',
    'x','y_parameter','y_unit','y','scan_variable','scan_unit','scan_value','compare_variable','compare_unit',
    'compare_value','fixed_biases',...result.coordinate_labels.map((name,i)=>name+(i?'_V':'_um')),
    'gm_id_per_V','ID_W_uA_per_um','gm_gds','ft_approx_GHz','vdsat_V','margin_V','status','plot_status'])];
  const yIndex = new Map(request.ys.map((name,i)=>[name,i]));
  result.lines.forEach((line,index)=>{
    if(!shown[index])return;
    for(const p of line.points) rows.push(csv([result.device,result.process,result.temperature,result.width,line.label,
      request.x,result.x[1],p[0],line.field,result.ys[yIndex.get(line.field)][1],p[1],request.scan,result.scan[1],p[12],
      request.compare,result.compare?.[1],line.compare_value,JSON.stringify(result.fixed),...p.slice(2,12),p[13],
      xyValid(p)?'shown':(p[13]==='grid'||p[13]==='interpolated')?'nonpositive_log_axis':'gap']));
  });
  download(fileBase()+'.csv',new Blob(['\ufeff',rows.join('\r\n'),'\r\n'],{type:'text/csv;charset=utf-8'}));
});
config.addEventListener('submit',async event=>{
  event.preventDefault();
  const button=el('draw');
  if (!catalogue||button.disabled) return;
  button.disabled=true;status('正在读取数据并生成曲线…');
  el('analysis-chart').hidden=true;el('selected-point').hidden=true;
  try {
    const next=payload();
    const response=await fetch('/analysis',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(next)});
    const data=await response.json();
    if(!response.ok)throw new Error(data.error||'分析失败。');
    request=next;result=data;shown=result.lines.map(()=>true);view=null;selected=null;
    const logY=['current_density','drain_current_magnitude','ft_approx','output_resistance'].includes(next.ys[0]);
    el('xscale').value='linear';el('yscale').value=logY?'log':'linear';
    el('analysis-chart').hidden=false;
    status('');drawLegend();renderPlot();
  } catch(error) {status(error.message,true);}
  finally {button.disabled=false;}
});
config.addEventListener('change',event=>{
  if (!catalogue) return;
  persistFixed();
  const name=event.target.name;
  if(name==='device')setLabels();
  if(name==='preset')applyPreset();
  if(['scan','compare','x','y'].includes(name)){
    input('preset').value='0';
    if(name==='scan'||name==='compare')updateConditions();
  }
});
fetch('/catalogue').then(response=>response.json()).then(data=>{
  catalogue=data;setLabels();applyPreset();
}).catch(()=>{status('参数菜单读取失败。请重新启动工具。',true);});
})();
