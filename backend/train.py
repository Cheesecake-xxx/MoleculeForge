"""python -m backend.train --epochs 180; no GPU or PyG required."""
import argparse, csv, hashlib, json, random, urllib.request
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from .gnn import SolubilityMPNN, graph, batch_graphs

ROOT = Path(__file__).resolve().parent
URL = 'https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv'
TARGET = 'measured log solubility in mols per litre'

def main():
    p = argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=180)
    p.add_argument('--seed',type=int,default=42); args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    data = ROOT/'data'/'delaney-processed.csv'; data.parent.mkdir(exist_ok=True)
    if not data.exists():
        print('Downloading ESOL from DeepChem...',flush=True)
        with urllib.request.urlopen(URL,timeout=60) as r: payload = r.read()
        data.write_bytes(payload)
    rows = list(csv.DictReader(data.open(encoding='utf-8')))
    samples, groups = [], {}
    seen = set()
    for row in rows:
        mol = Chem.MolFromSmiles(row['smiles'])
        if mol is None: raise ValueError('Invalid ESOL molecule')
        canonical = Chem.MolToSmiles(mol)
        if canonical in seen: continue
        seen.add(canonical)
        idx = len(samples); samples.append((graph(mol),float(row[TARGET]),canonical))
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        groups.setdefault(scaffold,[]).append(idx)
    # Whole scaffolds are disjoint; acyclic molecules share the empty scaffold.
    sets = [[],[],[]]; limits = [int(.8*len(samples)),int(.1*len(samples))]
    grouped = list(groups.values()); random.shuffle(grouped); grouped.sort(key=len,reverse=True)
    for group in grouped:
        dest = 0 if len(sets[0])+len(group)<=limits[0] else (1 if len(sets[1])+len(group)<=limits[1] else 2)
        sets[dest].extend(group)
    train, valid, test = sets
    mean = float(np.mean([samples[i][1] for i in train])); std = float(np.std([samples[i][1] for i in train]))
    def batch(indices):
        return batch_graphs([samples[i][0] for i in indices]), torch.tensor([(samples[i][1]-mean)/std for i in indices])
    def evaluate(indices):
        model.eval()
        with torch.no_grad():
            inputs,y = batch(indices); predictions = model(*inputs)
        return float(torch.sqrt(torch.mean((predictions-y)**2))*std),float(torch.mean(torch.abs(predictions-y))*std)
    model = SolubilityMPNN(); opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5)
    out = ROOT/'models'; out.mkdir(exist_ok=True)
    best = float('inf'); best_epoch = 0
    for epoch in range(1,args.epochs+1):
        model.train(); order = train.copy(); random.shuffle(order); losses = []
        for start in range(0,len(order),64):
            inputs,y = batch(order[start:start+64]); opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(*inputs),y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); losses.append(loss.item())
        rmse, _ = evaluate(valid)
        if rmse<best:
            best=rmse; best_epoch=epoch
            torch.save({'state_dict':model.state_dict(),'mean':mean,'std':std,'hidden':64,'layers':3},out/'esol_mpnn.pt')
        if epoch==1 or epoch%10==0: print(f'Epoch {epoch:03d} loss={np.mean(losses):.4f} val_RMSE={rmse:.3f} best={best:.3f}',flush=True)
    model.load_state_dict(torch.load(out/'esol_mpnn.pt',map_location='cpu',weights_only=True)['state_dict'])
    rmse,mae = evaluate(test)
    metrics = {'name':'MoleculeForge Bond-MPNN','task':'ESOL aqueous solubility','units':'log10(mol/L)',
        'architecture':'3 bond-aware message passing layers + GRU updates + mean/sum pooling; hidden=64',
        'dataset':'MoleculeNet ESOL (Delaney)','source':URL,'dataset_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
        'split':'80/10/10 approximate scaffold split; canonical SMILES deduplicated',
        'seed':args.seed,'samples':len(samples),'raw_rows':len(rows),'train_size':len(train),'validation_size':len(valid),'test_size':len(test),
        'epochs':args.epochs,'best_epoch':best_epoch,'validation_rmse':best,'test_rmse':rmse,'test_mae':mae,
        'baseline_test_rmse':float(np.sqrt(np.mean([(samples[i][1]-mean)**2 for i in test]))),
        'parameters':sum(p.numel() for p in model.parameters()),'device':'cpu','trained_at':datetime.now(timezone.utc).isoformat()}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    (out/'split.json').write_text(json.dumps({name:[samples[i][2] for i in indices] for name,indices in zip(['train','validation','test'],sets)},indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__': main()
