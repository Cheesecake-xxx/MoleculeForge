"""CPU explanations, training-domain similarity and bounded local molecular search."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, Draw, Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from .chemistry import parse
from .gnn import graph, batch_graphs

ROOT = Path(__file__).resolve().parent
FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def canonical_mol(structure):
    return parse(Chem.MolToSmiles(parse(structure)))

@lru_cache(maxsize=1)
def training_domain():
    smiles = json.loads((ROOT/'models/split.json').read_text())['train']
    mols = [parse(s) for s in smiles]
    return smiles, [FP.GetFingerprint(m) for m in mols], min(Descriptors.MolWt(m) for m in mols), max(Descriptors.MolWt(m) for m in mols)

def domain(mol):
    smiles, fps, low, high = training_domain()
    similarities = DataStructs.BulkTanimotoSimilarity(FP.GetFingerprint(mol), fps)
    i = int(np.argmax(similarities)); score = float(similarities[i])
    warnings = []
    if score < .4: warnings.append('可能超出模型适用范围：与训练集的结构相似性较低。')
    if not low <= Descriptors.MolWt(mol) <= high: warnings.append('分子量超出训练集范围。')
    if mol.GetNumHeavyAtoms()>60: warnings.append('大分子预测需要谨慎，可能偏离训练分布。')
    return {'max_similarity':round(score,4),'nearest_smiles':smiles[i], 'training_size':len(fps),
            'fingerprint':'Morgan radius=2, 2048 bits','threshold':.4,'warnings':warnings,
            'note':'结构相似性指标，不是预测置信度；0.4 为启发式提醒阈值，未经可靠性校准。'}

def score_mols(model, saved, mols):
    with torch.inference_mode():
        return (model(*batch_graphs([graph(m) for m in mols]))*saved['std']+saved['mean']).tolist()

def explain(model, saved, structure, steps=128):
    mol = canonical_mol(structure)
    x,edges,bonds,ids = batch_graphs([graph(mol)])
    # Conditional IG: fixed adjacency and bond features; zero atom-feature baseline.
    total = torch.zeros_like(x)
    with torch.enable_grad():
        for i in range(steps+1):
            inp = (x*(i/steps)).detach().requires_grad_(True)
            y = model(inp,edges,bonds,ids)[0]*saved['std']+saved['mean']
            grad = torch.autograd.grad(y,inp)[0]
            total += grad*(.5 if i in (0,steps) else 1)
        scores = (x*total/steps).sum(1).detach().tolist()
    with torch.no_grad():
        prediction = float(model(x,edges,bonds,ids)[0])*saved['std']+saved['mean']
        baseline = float(model(torch.zeros_like(x),edges,bonds,ids)[0])*saved['std']+saved['mean']
    scale = max(max(abs(s) for s in scores),1e-8)
    colors = {}
    for i,s in enumerate(scores):
        t = abs(s)/scale
        target = (.92,.35,.12) if s>=0 else (.15,.40,.84)
        colors[i] = tuple(1-t*(1-c) for c in target)
    drawer = rdMolDraw2D.MolDraw2DSVG(760,310)
    drawer.drawOptions().addAtomIndices = True
    drawer.drawOptions().useBWAtomPalette()
    drawer.DrawMolecule(mol,highlightAtoms=list(colors),highlightAtomColors=colors,highlightAtomRadii={i:.32 for i in colors})
    drawer.FinishDrawing()
    return {'smiles':Chem.MolToSmiles(mol),'molfile':Chem.MolToMolBlock(mol),'svg':drawer.GetDrawingText(),
        'method':'Integrated Gradients (atom features; fixed bonds)', 'steps':steps,'prediction':prediction,
        'baseline_prediction':baseline,'sum_attributions':sum(scores),'completeness_residual':prediction-baseline-sum(scores),
        'atoms':[{'index':i,'element':a.GetSymbol(),'score':scores[i]} for i,a in enumerate(mol.GetAtoms())],
        'note':'固定分子连接及键特征，将原子特征从零基线积分到当前输入。零基线不是真实分子；分数解释相对基线的模型输出差异，不代表真实水溶性的已验证因果贡献。索引为返回的 canonical SMILES / Molfile 中的 0 起始原子索引。'}

def generate_candidates(root, limit=96):
    original = Chem.MolToSmiles(root); seen = {original}; result = []; attempts = 0
    fp = FP.GetFingerprint(root)
    # Each proposal makes exactly one atom substitution or terminal group addition.
    for atom in root.GetAtoms():
        i,z = atom.GetIdx(),atom.GetAtomicNum()
        replacements = []
        if atom.GetFormalCharge()!=0: continue
        if atom.GetIsAromatic():
            if z==6 and atom.GetTotalNumHs()==1: replacements=[7]
        elif z in (6,7,8) and not atom.IsInRing(): replacements=[v for v in (6,7,8) if v!=z]
        elif z in (9,17,35): replacements=[9,17,8]
        proposals=[]
        for element in replacements:
            rw=Chem.RWMol(root); a=rw.GetAtomWithIdx(i); a.SetAtomicNum(element);a.SetNumExplicitHs(0);a.SetNoImplicit(False)
            proposals.append((rw,f'原子 {i}: {atom.GetSymbol()} → {Chem.GetPeriodicTable().GetElementSymbol(element)}'))
        if z==6 and atom.GetTotalNumHs()>0:
            for element,label in [(8,'羟基'),(7,'氨基'),(6,'甲基')]:
                rw=Chem.RWMol(root); j=rw.AddAtom(Chem.Atom(element));rw.AddBond(i,j,Chem.BondType.SINGLE)
                a=rw.GetAtomWithIdx(i);a.SetNumExplicitHs(0);a.SetNoImplicit(False)
                proposals.append((rw,f'原子 {i}: 添加{label}'))
        for rw,rule in proposals:
            attempts+=1
            if attempts>400: return result,attempts-1
            try:
                with rdBase.BlockLogs():
                    mol=rw.GetMol(); Chem.SanitizeMol(mol)
                    if any(a.GetFormalCharge()!=0 for a in mol.GetAtoms()): continue
                    smi=Chem.MolToSmiles(mol)
                    if smi in seen: continue
                    mol=parse(smi)
                seen.add(smi)
                similarity=DataStructs.TanimotoSimilarity(fp,FP.GetFingerprint(mol))
                if similarity<.25: continue
                result.append((mol,rule,similarity))
                if len(result)>=limit: return result,attempts
            except (ValueError, RuntimeError): continue
    return result,attempts

def optimize(model,saved,structure,goal,progress):
    root=canonical_mol(structure); original=score_mols(model,saved,[root])[0]
    progress(stage='generating',progress=10)
    proposals,attempts=generate_candidates(root)
    scored=[]
    for start in range(0,len(proposals),16):
        chunk=proposals[start:start+16]
        values=score_mols(model,saved,[p[0] for p in chunk])
        scored.extend([(v,*p) for v,p in zip(values,chunk)])
        progress(stage='scoring',evaluated=len(scored),total=len(proposals),progress=20+int(70*len(scored)/max(len(proposals),1)))
    direction=1 if goal=='increase' else -1
    scored.sort(key=lambda p:direction*p[0],reverse=True)
    cards=[]
    for value,mol,rule,similarity in scored:
        if direction*(value-original)<=1e-5: continue
        cards.append({'smiles':Chem.MolToSmiles(mol),'logS':value,'delta':value-original,'rule':rule,
            'parent_similarity':round(similarity,4),'domain':domain(mol),
            'svg':str(Draw.MolsToGridImage([mol],molsPerRow=1,subImgSize=(320,180),useSVG=True))})
        if len(cards)>=6: break
    return {'source_smiles':Chem.MolToSmiles(root),'source_logS':original,'goal':goal,'attempted':attempts,
        'evaluated':len(scored),'candidates':cards,'strategy':'单轮受约束局部搜索；每个候选仅一次原子替换或末端基团添加；保持环连接骨架；最多 96 个合法候选 / 400 次提案；亲本 Morgan 相似度 ≥ 0.25。',
        'note':'仅优化模型预测值，不保证实验水溶性提高。候选未经过合成可行性或稳定性验证；相似性较低时尤其需要谨慎。' }
