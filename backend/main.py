import json, logging
from functools import lru_cache
from pathlib import Path
import torch
import time, uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import Literal
from .intelligence import explain, optimize, domain
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .chemistry import PRESETS, analyze, parse
from .gnn import SolubilityMPNN, graph, batch_graphs

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parent
app = FastAPI(title='MoleculeForge',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=['http://localhost:5173','http://127.0.0.1:5173'],allow_methods=['GET','POST'],allow_headers=['Content-Type'])
class Structure(BaseModel):
    structure: str = Field(min_length=1,max_length=100000)

@lru_cache(maxsize=1)
def load_model():
    path = ROOT/'models'/'esol_mpnn.pt'
    if not path.exists(): raise HTTPException(503,'模型权重不存在，请先运行 python -m backend.train')
    saved = torch.load(path,map_location='cpu',weights_only=True)
    model = SolubilityMPNN(saved['hidden'],saved['layers']); model.load_state_dict(saved['state_dict']); model.eval()
    return model,saved

@app.get('/api/health')
def health():
    return {'status':'ok','device':'cpu','model_ready':(ROOT/'models'/'esol_mpnn.pt').exists()}
@app.get('/api/presets')
def presets(): return PRESETS
@app.get('/api/model')
def model_info():
    path = ROOT/'models'/'metrics.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'name':'MoleculeForge Bond-MPNN','ready':False}
@app.post('/api/analyze')
def molecule(request: Structure):
    try: return analyze(request.structure)
    except ValueError as e: raise HTTPException(422,str(e)) from e
    except Exception as e:
        logging.exception('Conformer generation failed')
        raise HTTPException(422,'RDKit 无法处理该结构或生成三维构象，请检查结构。') from e
@app.post('/api/predict')
def predict(request: Structure):
    try: mol = parse(request.structure)
    except Exception as e: raise HTTPException(422,str(e)) from e
    model,saved = load_model()
    with torch.inference_mode(): value = float(model(*batch_graphs([graph(mol)]))[0])*saved['std']+saved['mean']
    from rdkit import Chem
    warnings = []
    if any(a.GetAtomicNum() not in [1,6,7,8,9,15,16,17,35,53] for a in mol.GetAtoms()): warnings.append('包含训练特征中少见的元素，预测可靠性较低。')
    if mol.GetNumHeavyAtoms()>60: warnings.append('分子较大，可能超出训练分布。')
    applicability = domain(mol)
    return {'smiles':Chem.MolToSmiles(mol),'logS':round(value,4),'unit':'log10(mol/L)','model':'MoleculeForge Bond-MPNN','device':'cpu','warnings':warnings,'domain':applicability}

@app.post('/api/explain')
def attribution(request: Structure):
    model,saved=load_model()
    try: return explain(model,saved,request.structure)
    except (ValueError,RuntimeError) as e: raise HTTPException(422,str(e)) from e

class OptimizeRequest(Structure):
    goal: Literal['increase','decrease'] = 'increase'

jobs = {}
jobs_lock = Lock()
pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix='molecule-search')

@app.post('/api/optimize',status_code=202)
def start_optimization(request: OptimizeRequest):
    try: parse(request.structure)
    except ValueError as e: raise HTTPException(422,str(e)) from e
    model,saved=load_model()
    with jobs_lock:
        if any(j['status']=='running' for j in jobs.values()): raise HTTPException(429,'已有优化任务运行中，请等待完成。')
        while len(jobs)>=16: jobs.pop(next(iter(jobs)))
        job_id=uuid.uuid4().hex
        jobs[job_id]={'status':'running','stage':'queued','progress':0,'evaluated':0,'total':0}
    def update(**values):
        with jobs_lock: jobs[job_id].update(values)
    def run():
        started=time.monotonic()
        try:
            result=optimize(model,saved,request.structure,request.goal,update)
            update(status='complete',stage='complete',progress=100,result=result,elapsed=round(time.monotonic()-started,2))
        except Exception:
            logging.exception('Optimization failed')
            update(status='error',error='优化计算失败，请检查分子结构或查看后端日志。')
    pool.submit(run)
    return {'job_id':job_id}

@app.get('/api/optimize/{job_id}')
def optimization_status(job_id: str):
    with jobs_lock:
        if job_id not in jobs: raise HTTPException(404,'优化任务不存在或已过期，请重新运行。')
        return dict(jobs[job_id])

dist = ROOT.parent/'frontend'/'dist'
if dist.exists(): app.mount('/',StaticFiles(directory=dist,html=True),name='frontend')

