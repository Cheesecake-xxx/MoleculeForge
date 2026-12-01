import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Editor } from 'ketcher-react';
import { StandaloneStructServiceProvider } from 'ketcher-standalone';
import type { Ketcher } from 'ketcher-core';
import { Atom, ArrowRight, FlaskConical, RotateCcw, Save, Sparkles, Box, History, Download, AlertCircle, Check, Layers, Move3D } from 'lucide-react';
import 'ketcher-react/dist/index.css';
import './style.css';
import Intelligence, {DomainHint, type Domain, type Candidate} from './Intelligence';

type Prediction = {logS:number;model:string;warnings:string[];domain?:Domain};
type Molecule = {smiles:string;molfile:string;sdf:string;svg:string;descriptors:{mw:number;logp:number;tpsa:number;hbd:number;hba:number;rotatable:number;formula:string};conformer:{method:string;optimization:string}};
type Version = Molecule & {id:string;name:string;created:string;prediction?:Prediction};
type Preset = {name:string;label:string;smiles:string};
type ModelInfo = {name?:string;test_rmse?:number;test_mae?:number;test_size?:number;train_size?:number;validation_size?:number;parameters?:number;split?:string};
const provider = new StandaloneStructServiceProvider();
async function api<T>(path:string,structure?:string):Promise<T> {
  const response = await fetch('/api/'+path, structure===undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({structure})});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail==='string'?data.detail:'请求失败，请检查结构或后端服务。');
  return data;
}
function download(text:string,name:string,type:string){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}

function Viewer({molecule,mode}:{molecule?:Molecule;mode:string}) {
  const element=useRef<HTMLDivElement>(null);const [failure,setFailure]=useState('');
  useEffect(()=>{
    let active=true;let viewer:any;setFailure('');
    if (!molecule || !element.current) return;
    const observer=new ResizeObserver(()=>{viewer?.resize();viewer?.render()});observer.observe(element.current);
    import('3dmol/build/3Dmol.js').then((lib)=>{
      if(!active||!element.current)return;
      const mol=lib.default||lib;
      viewer=mol.createViewer(element.current,{backgroundColor:'#101d2b',antialias:true});
      viewer.addModel(molecule.sdf,'sdf');
      const style= mode==='sphere'?{sphere:{scale:.85}}:mode==='stick'?{stick:{radius:.18}}:{stick:{radius:.13},sphere:{scale:.27}};
      viewer.setStyle({},style);viewer.zoomTo();viewer.render();
    }).catch(()=>{if(active)setFailure('三维渲染加载失败，请确认浏览器支持 WebGL。')});
    return ()=>{active=false;observer.disconnect();viewer?.clear();element.current?.replaceChildren()};
  },[molecule?.sdf,mode]);
  return <><div className="mol-view" ref={element}/>{failure&&<div className="viewer-message">{failure}</div>}</>;
}

function App(){
  const [presets,setPresets]=useState<Preset[]>([]);const [selected,setSelected]=useState(0);
  const [versions,setVersions]=useState<Version[]>([]);const [currentId,setCurrentId]=useState('');const [compareId,setCompareId]=useState('');
  const [busy,setBusy]=useState('');const [error,setError]=useState('');const [dirty,setDirty]=useState(false);
  const [editor,setEditor]=useState<Ketcher>();const setting=useRef(false);const [mode,setMode]=useState('ball');
  const [info,setInfo]=useState<ModelInfo>({});const [manual,setManual]=useState('');
  const current=versions.find(v=>v.id===currentId);const baseline=versions.find(v=>v.id===compareId)||versions[0];
  const delta=current?.prediction&&baseline?.prediction?current.prediction.logS-baseline.prediction.logS:undefined;
  useEffect(()=>{Promise.all([api<Preset[]>('presets'),api<ModelInfo>('model')]).then(([p,m])=>{setPresets(p);setInfo(m)}).catch(()=>setError('后端连接失败。请启动 FastAPI 后刷新页面。'))},[]);
  async function setStructure(molfile:string){
    if(!editor)return;setting.current=true;
    try {await editor.setMolecule(molfile);setDirty(false)} finally {setting.current=false}
  }
  useEffect(()=>{if(current&&editor)void setStructure(current.molfile).catch(e=>setError(String(e)))},[editor]);
  useEffect(()=>{
    if(!editor)return;
    const change=()=>{if(!setting.current){setDirty(true);setError('')}};
    const subscriber=editor.editor.subscribe('change',change);
    return ()=>{editor.editor.unsubscribe('change',subscriber)};
  },[editor]);
  useEffect(()=>{if(presets.length)void loadPreset(0)},[presets]);
  async function loadPreset(index:number){
    setBusy('正在生成预置分子');setError('');setSelected(index);
    try {
      const mol=await api<Molecule>('analyze',presets[index].smiles);
      const v:Version={...mol,id:crypto.randomUUID(),name:presets[index].name+' · 原始',created:new Date().toLocaleTimeString()};
      try{v.prediction=await api<Prediction>('predict',mol.smiles)}catch(e){setError('三维构象已生成；'+(e as Error).message)}
      await setStructure(mol.molfile);setVersions([v]);setCurrentId(v.id);setCompareId(v.id);setDirty(false);setManual(mol.smiles);
    }catch(e){setError((e as Error).message)}finally{setBusy('')}
  }
  async function save(){
    setBusy('验证结构并生成三维构象');setError('');
    try{
      if(!editor)throw new Error('二维编辑器尚未就绪。');
      const structure=await editor.getMolfile();const mol=await api<Molecule>('analyze',structure);
      if(current?.smiles===mol.smiles){setDirty(false);return}
      const v:Version={...mol,id:crypto.randomUUID(),name:`${presets[selected]?.name||'分子'} · V${versions.length}`,created:new Date().toLocaleTimeString()};
      setVersions(vs=>[...vs,v]);setCurrentId(v.id);setDirty(false);setManual(mol.smiles);
    }catch(e){setError((e as Error).message);setDirty(true)}finally{setBusy('')}
  }
  async function predict(){
    if(!current||dirty)return;setBusy('GNN 正在 CPU 上推理');setError('');
    try{
      const prediction=await api<Prediction>('predict',current.smiles);
      setVersions(vs=>vs.map(v=>v.id===current.id?{...v,prediction}:v));
    }catch(e){setError((e as Error).message)}finally{setBusy('')}
  }
  async function restore(v:Version){setBusy('恢复版本');setError('');try{await setStructure(v.molfile);setCurrentId(v.id);setManual(v.smiles);setDirty(false)}catch(e){setError(String(e))}finally{setBusy('')}}
  async function importSmiles(){setBusy('载入 SMILES');setError('');try{await setStructure(manual);setDirty(true)}catch(e){setError(String(e))}finally{setBusy('')}}
  async function loadCandidate(c:Candidate,source:string){
    setBusy('验证候选并生成真实三维构象');setError('');
    try{
      const mol=await api<Molecule>('analyze',c.smiles);
      const prediction=await api<Prediction>('predict',mol.smiles);
      const parent=versions.find(v=>v.smiles===source);if(parent)setCompareId(parent.id);
      const v:Version={...mol,prediction,id:crypto.randomUUID(),name:`AI 候选 · V${versions.length}`,created:new Date().toLocaleTimeString()};
      await setStructure(mol.molfile);setVersions(vs=>[...vs,v]);setCurrentId(v.id);setDirty(false);setManual(mol.smiles);
      document.querySelector('.workbench')?.scrollIntoView({behavior:'smooth',block:'start'});
    }catch(e){setError((e as Error).message)}finally{setBusy('')}
  }
  const currentIndex=versions.findIndex(v=>v.id===currentId);
  return <div className="app">
    <header><div className="brand"><span className="brand-mark"><Atom size={26}/></span><div>Molecule<span>Forge</span><small>AI 分子智能设计实验室</small></div></div><div className="header-right"><span className="chip"><i/> LOCAL WORKSPACE</span><span className="cpu">CPU 推理 · 无需云服务</span></div></header>
    <main><div className="intro"><div><div className="eyebrow">MOLECULAR DESIGN WORKBENCH / 01</div><h1>从一个分子，探索新的可能。</h1><p>编辑结构，观察空间形态，用图神经网络探索水溶性的变化。</p></div><div className="workflow"><span>01 结构编辑</span><ArrowRight size={15}/><span>02 三维构象</span><ArrowRight size={15}/><span>03 AI 预测</span></div></div>
    <section className="library"><div className="library-label"><FlaskConical size={18}/><span>选择起始分子<small>PRESET LIBRARY</small></span></div><div className="preset-list">{presets.map((p,i)=><button key={p.label} disabled={!!busy} className={'preset '+(selected===i?'active':'')} onClick={()=>loadPreset(i)}>{p.name}<small>{p.label}</small></button>)}</div></section>
    {error&&<div className="error" role="alert"><AlertCircle size={18}/>{error}<button onClick={()=>setError('')}>关闭</button></div>}
    <div className="workbench">
      <section className="panel editor-panel"><div className="panel-title"><h2><span className="step">01</span>二维结构编辑</h2><span className="tag">KETCHER</span></div><div className="editor-wrap"><Editor staticResourcesUrl="/" structServiceProvider={provider} onInit={k=>{(window as Window & {ketcher?:Ketcher}).ketcher=k;setEditor(k)}} errorHandler={e=>setError(e)}/>{busy&&<div className="editor-lock"/>}</div><div className="editor-footer"><span className={dirty?'dirty':'saved'}>{dirty?'● 结构已修改，待生成构象':'✓ 当前结构已保存'}</span><div><button className="icon-button" title="恢复上一个版本" disabled={!!busy||(!dirty&&currentIndex<=0)||!current} onClick={()=>restore(dirty?current!:versions[currentIndex-1])}><RotateCcw size={16}/></button><button className="primary" disabled={!!busy||!editor} onClick={save}><Save size={15}/>保存并更新 3D</button></div></div></section>
      <section className="panel viewer-panel"><div className="panel-title"><h2><span className="step">02</span>三维分子空间</h2><Box size={17}/></div><div className="viewer-area">{current&&!dirty?<Viewer molecule={current} mode={mode}/>:<div className="viewer-message"><Atom size={42}/><p>{dirty?'结构已修改':'正在准备分子'}</p><small>{dirty?'保存并更新 3D 后查看真实构象':'由 RDKit 生成三维坐标'}</small></div>}<div className="viewer-caption"><span>{!dirty&&current?.descriptors.formula}</span><span>ETKDG v3</span></div></div><div className="viewer-footer"><div className="segmented">{[['ball','球棍'],['stick','棍状'],['sphere','空间填充']].map(([id,label])=><button key={id} className={mode===id?'active':''} onClick={()=>setMode(id)}>{label}</button>)}</div><span><Move3D size={14}/>拖动旋转 · 滚轮缩放</span></div></section>
      <section className="panel prediction-panel"><div className="panel-title"><h2><span className="step">03</span>AI 性质预测</h2><Sparkles size={17}/></div><div className="prediction-body"><div className="model-label"><i/> BOND-MPNN <span>CPU</span></div><div className="prediction-label">预测水溶性 <span>logS · mol/L</span></div><div className="prediction-value">{!dirty&&current?.prediction?current.prediction.logS.toFixed(2):'—'}<span>logS</span></div><div className="prediction-delta">{dirty?'请先保存修改后的分子':delta===undefined?'点击按钮进行真实 GNN 推理':`相较参考版本 ${delta>=0?'+':''}${delta.toFixed(2)} logS`}</div><button className="predict-button" disabled={!!busy||!current||dirty} onClick={predict}><Sparkles size={17}/>{busy==='GNN 正在 CPU 上推理'?'推理中…':'运行 AI 预测'}<ArrowRight size={17}/></button>{!dirty&&<DomainHint domain={current?.prediction?.domain}/>}<div className="descriptor-title">RDKit 规则计算值<span>非 AI 预测</span></div><div className="descriptors">{([['分子量','mw','g/mol'],['亲脂性','logp','LogP'],['极性表面积','tpsa','Å²'],['氢键供体 / 受体','hbd','HBD / HBA']] as const).map(([name,key,unit])=><div key={key}><label>{name}</label><strong>{current&&!dirty?(key==='hbd'?`${current.descriptors.hbd} / ${current.descriptors.hba}`:current.descriptors[key].toFixed(2)):'—'}</strong><small>{unit}</small></div>)}</div><p className="science-note">logS = log₁₀(水中摩尔溶解度)，数值越高表示预测越易溶解。结果仅用于课程研究，不代表药效、毒性或治疗能力。</p>{current?.prediction?.warnings.map(w=><p className="warning" key={w}>{w}</p>)}</div></section>
    </div>
    <Intelligence key={selected} smiles={current?.smiles} disabled={!!busy||dirty} onBusy={setBusy} onError={setError} onCandidate={loadCandidate}/>
    <section className="panel comparison"><div className="panel-title"><h2><Layers size={18}/>版本比较</h2><div className="compare-select"><label htmlFor="reference">参考版本</label><select id="reference" value={baseline?.id||''} onChange={e=>setCompareId(e.target.value)}>{versions.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select></div></div><div className="compare-content"><div className="structure-card"><span>REFERENCE / 参考</span>{baseline&&<img alt="参考分子二维结构" src={'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(baseline.svg)}/>}<small>{baseline?.name}</small></div><div className="comparison-table"><table><thead><tr><th>性质</th><th>参考版本</th><th>当前版本{dirty?'（待保存）':''}</th><th>变化 Δ</th></tr></thead><tbody>{[['GNN logS',baseline?.prediction?.logS,dirty?undefined:current?.prediction?.logS],['分子量 (g/mol)',baseline?.descriptors.mw,dirty?undefined:current?.descriptors.mw],['LogP · RDKit',baseline?.descriptors.logp,dirty?undefined:current?.descriptors.logp],['TPSA (Å²)',baseline?.descriptors.tpsa,dirty?undefined:current?.descriptors.tpsa]].map(([name,a,b])=><tr key={String(name)}><td>{name}</td><td>{typeof a==='number'?a.toFixed(2):'—'}</td><td>{typeof b==='number'?b.toFixed(2):'—'}</td><td className="delta">{typeof a==='number'&&typeof b==='number'?`${b-a>=0?'+':''}${(b-a).toFixed(2)}`:'—'}</td></tr>)}</tbody></table></div><div className="structure-card"><span>CURRENT / 当前</span>{current&&!dirty?<img alt="当前分子二维结构" src={'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(current.svg)}/>:<div className="pending-structure">待保存结构</div>}<small>{current?.name}</small></div></div></section>
    <div className="bottom-grid"><section className="panel history"><div className="panel-title"><h2><History size={17}/>实验记录</h2><span className="muted">当前会话 · {versions.length} 个版本</span></div><div className="history-items">{versions.map(v=><button key={v.id} disabled={!!busy} className={currentId===v.id?'active':''} onClick={()=>restore(v)}><span className="history-dot"/><div>{v.name}<small>{v.created} · {v.prediction?`logS ${v.prediction.logS.toFixed(2)}`:'尚未预测'}</small></div>{currentId===v.id&&<Check size={15}/>}</button>)}</div></section><section className="panel details"><div className="panel-title"><h2>结构与模型信息</h2><button className="text-button" disabled={!current||dirty} onClick={()=>current&&download(current.sdf,'moleculeforge.sdf','chemical/x-mdl-sdfile')}><Download size={14}/>导出 SDF</button></div><div className="details-body"><label htmlFor="smiles">SMILES 输入 / 导出</label><div className="smiles-input"><input id="smiles" value={manual} onChange={e=>setManual(e.target.value)} spellCheck={false}/><button disabled={!!busy||!editor||!manual.trim()} onClick={importSmiles}>载入编辑器</button></div><p>{info.name||'MoleculeForge Bond-MPNN'} · 3 层消息传递 · ESOL</p><small>{info.test_rmse!==undefined?`Scaffold 划分 · 测试 RMSE ${info.test_rmse.toFixed(3)} logS · MAE ${info.test_mae?.toFixed(3)} · 测试样本 ${info.test_size}`:'模型指标尚不可用，请先训练模型。'}</small><small>训练 / 验证 / 测试：{info.train_size??'—'} / {info.validation_size??'—'} / {info.test_size??'—'} · {info.parameters?.toLocaleString()??'—'} 参数</small></div></section></div>
    <footer><span>MoleculeForge <b> / </b> 让分子设计成为可交互的实验</span><span>RDKit · PyTorch · Ketcher · 3Dmol.js</span></footer>
    </main>{busy&&<div className="busy" role="status"><span className="spinner"/>{busy}</div>}
  </div>
}
createRoot(document.getElementById('root')!).render(<App/>);





