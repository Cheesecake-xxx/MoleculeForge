import {useEffect,useState} from 'react';
import {Sparkles,ScanEye,ArrowRight} from 'lucide-react';
export type Domain={max_similarity:number;nearest_smiles:string;warnings:string[];note:string};
export type Candidate={smiles:string;logS:number;delta:number;rule:string;svg:string;parent_similarity:number;domain:Domain};
type Explanation={smiles:string;svg:string;method:string;prediction:number;baseline_prediction:number;sum_attributions:number;completeness_residual:number;atoms:{index:number;element:string;score:number}[];note:string};
type Search={source_smiles:string;source_logS:number;goal:string;attempted:number;evaluated:number;strategy:string;note:string;candidates:Candidate[]};
async function request(path:string,body?:object){
 const r=await fetch('/api/'+path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const d=await r.json();if(!r.ok)throw new Error(typeof d.detail==='string'?d.detail:'AI 分析请求失败');return d;
}
const svgUrl=(svg:string)=>'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg);
export function DomainHint({domain}:{domain?:Domain}){
 if(!domain)return null;
 return <div className={'domain-hint '+(domain.warnings.length?'domain-caution':'')}><span>训练集最近邻相似度 <strong>{domain.max_similarity.toFixed(3)}</strong></span><small>Morgan / Tanimoto · 结构相似性，非置信度</small>{domain.warnings.map(w=><p key={w}>{w}</p>)}<details><summary>查看最相似训练分子与说明</summary><code>{domain.nearest_smiles}</code><small>{domain.note}</small></details></div>
}
export default function Intelligence({smiles,disabled,onBusy,onError,onCandidate}:{smiles?:string;disabled:boolean;onBusy:(s:string)=>void;onError:(s:string)=>void;onCandidate:(c:Candidate,source:string)=>Promise<void>}){
 const [explanation,setExplanation]=useState<Explanation>();const [show,setShow]=useState(false);
 const [goal,setGoal]=useState('increase');const [search,setSearch]=useState<Search>();const [progress,setProgress]=useState<{progress:number;stage:string;evaluated:number;total:number}>();
 useEffect(()=>{setExplanation(undefined);setShow(false)},[smiles]);
 async function explain(){
  if(!smiles)return;
  if(explanation){setShow(s=>!s);return}
  onBusy('计算 Integrated Gradients 原子归因');onError('');
  try{setExplanation(await request('explain',{structure:smiles}));setShow(true)}catch(e){onError((e as Error).message)}finally{onBusy('')}
 }
 async function optimize(){
  if(!smiles)return;onBusy('AI 局部搜索与 GNN 评分');onError('');setSearch(undefined);setProgress({progress:0,stage:'queued',evaluated:0,total:0});
  try{
   const {job_id}=await request('optimize',{structure:smiles,goal});
   const deadline=Date.now()+90000;
   while(true){
    const job=await request('optimize/'+job_id);setProgress(job);
    if(job.status==='error')throw new Error(job.error);
    if(job.status==='complete'){setSearch(job.result);break}
    if(Date.now()>deadline)throw new Error('等待优化结果超时，请稍后重新运行。');
    await new Promise(resolve=>setTimeout(resolve,450));
   }
  }catch(e){onError((e as Error).message)}finally{setProgress(undefined);onBusy('')}
 }
 return <section className="ai-lab"><div className="lab-heading"><div><span className="eyebrow">MODEL INSIGHT / DESIGN EXPLORATION</span><h2>理解预测，然后探索下一步。</h2></div><span className="lab-badge">REAL GNN · CPU ONLY</span></div>
 <div className="intelligence-grid"><section className="panel attribution-panel"><div className="panel-title"><h2><ScanEye size={18}/>GNN 原子贡献</h2><span className="tag">INTEGRATED GRADIENTS</span></div><div className="insight-body"><p>追踪原子输入特征对当前模型输出的归因，查看模型关注的位置。</p><button className="explain-button" disabled={disabled||!smiles} onClick={explain}><ScanEye size={16}/>{show?'关闭解释模式':explanation?'开启解释模式':'解释 AI 预测'}</button>
 {show&&explanation&&!disabled?<div className="attribution-result"><img className="attribution-image" alt="GNN 原子归因图，原子索引从零开始" src={svgUrl(explanation.svg)}/><div className="attribution-legend"><span>负归因 / 降低输出</span><i/><span>正归因 / 提高输出</span></div><small>蓝 → 白 → 橙；按当前分子的最大绝对归因归一化颜色。数值单位：logS。</small><div className="atom-scores">{explanation.atoms.map(a=><div key={a.index} title={`原子索引 ${a.index}，归因 ${a.score}`}><span>#{a.index} {a.element}</span><strong className={a.score>=0?'positive-score':'negative-score'}>{a.score>=0?'+':''}{a.score.toFixed(4)}</strong></div>)}</div><details><summary>方法与数值校验</summary><p>128 步梯形积分；仅积分原子特征，连接及键特征固定。零特征基线输出 {explanation.baseline_prediction.toFixed(4)}，当前预测 {explanation.prediction.toFixed(4)}；归因和 {explanation.sum_attributions.toFixed(4)}，积分残差 {explanation.completeness_residual.toExponential(2)}。</p><p>{explanation.note}</p></details></div>:<div className="insight-placeholder"><ScanEye size={30}/><span>{disabled?'先保存当前结构，或等待正在运行的分析':'点击解释按钮生成真实模型归因图'}</span><small>原子索引对应独立归因图，不对应编辑器的内部顺序</small></div>}
 <p className="scientific-caption">归因解释模型相对合成零基线的输出变化，不代表原子对真实水溶性的已验证因果贡献。</p></div></section>
 <section className="panel optimization-panel"><div className="panel-title"><h2><Sparkles size={18}/>AI 分子优化</h2><span className="tag">LOCAL SEARCH</span></div><div className="insight-body"><p>保留主要连接结构，通过一次局部编辑生成候选，再用现有 GNN 实际评分。</p><div className="optimization-controls"><select aria-label="优化目标" value={goal} onChange={e=>setGoal(e.target.value)} disabled={disabled}><option value="increase">提高模型预测水溶性</option><option value="decrease">降低模型预测水溶性</option></select><button className="primary" disabled={disabled||!smiles} onClick={optimize}><Sparkles size={15}/>开始 AI 优化</button></div>
 {progress&&<div className="search-progress" role="status"><div><span>{({queued:'准备搜索',generating:'生成与验证候选',scoring:'GNN 评分',complete:'完成'} as Record<string,string>)[progress.stage]||'搜索中'} · {progress.evaluated}/{progress.total}</span><strong>{progress.progress}%</strong></div><progress max={100} value={progress.progress}/></div>}
 {search?<><div className="search-summary"><strong>评估 {search.evaluated} 个合法候选</strong><span>{search.attempted} 次编辑提案 · {search.goal==='increase'?'提高':'降低'}预测 logS · 起点 {search.source_logS.toFixed(2)}</span><code title={search.source_smiles}>{search.source_smiles}</code></div><div className="candidate-grid">{search.candidates.map((c,i)=><article className="candidate-card" key={c.smiles}><div className="candidate-rank">CANDIDATE {String(i+1).padStart(2,'0')}<span>Δ {c.delta>=0?'+':''}{c.delta.toFixed(2)}</span></div><img alt={`候选分子 ${i+1}`} src={svgUrl(c.svg)}/><div className="candidate-score"><strong>{c.logS.toFixed(2)}<small> logS</small></strong><span>亲本相似度 {c.parent_similarity.toFixed(2)}</span></div><p>{c.rule}</p><small className={c.domain.warnings.length?'candidate-caution':''}>训练集相似度 {c.domain.max_similarity.toFixed(2)}{c.domain.warnings.length?' · 可能超出适用范围':''}</small><button disabled={disabled} onClick={()=>onCandidate(c,search.source_smiles)}>载入候选并比较<ArrowRight size={14}/></button></article>)}</div>{!search.candidates.length&&<p>本轮未找到满足目标的改善候选。可修改起始结构或切换目标重试。</p>}<details><summary>本轮搜索约束</summary><p>{search.strategy}</p></details></>:!progress&&<div className="insight-placeholder"><Sparkles size={30}/><span>选择目标，发现局部结构变化的预测影响</span><small>最多 96 个候选 · 单轮搜索 · 不训练新模型</small></div>}
 <p className="scientific-caption">{search?.note||'仅优化模型预测值，不保证实验水溶性提高。相似性提醒不是置信度；候选还需合成可行性和实验验证。'}</p></div></section></div></section>
}
