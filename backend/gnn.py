"""Bond-aware message passing, pure PyTorch; inference always uses CPU."""
import torch
from torch import nn
from rdkit import Chem

ELEMENTS = [1, 6, 7, 8, 9, 15, 16, 17, 35, 53]
FEATURES = len(ELEMENTS) + 7

def graph(mol):
    features = []
    for a in mol.GetAtoms():
        features.append([float(a.GetAtomicNum() == z) for z in ELEMENTS] + [
            float(a.GetAtomicNum() not in ELEMENTS), a.GetDegree()/4,
            a.GetFormalCharge()/3, float(a.GetIsAromatic()),
            a.GetTotalNumHs()/4, a.GetMass()/100, float(a.IsInRing())])
    edges, bonds = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = [float(b.GetBondTypeAsDouble() == v) for v in (1, 2, 3, 1.5)]
        f += [float(b.GetIsConjugated()), float(b.IsInRing())]
        edges.extend([(i,j),(j,i)]); bonds.extend([f,f])
    return (torch.tensor(features, dtype=torch.float32),
            torch.tensor(edges, dtype=torch.long).reshape(-1,2).T.contiguous(),
            torch.tensor(bonds, dtype=torch.float32).reshape(-1,6))

def batch_graphs(graphs):
    xs, es, bs, ids = [], [], [], []
    offset = 0
    for i, (x,e,b) in enumerate(graphs):
        xs.append(x); es.append(e+offset); bs.append(b)
        ids.append(torch.full((len(x),), i, dtype=torch.long)); offset += len(x)
    return torch.cat(xs), torch.cat(es,1), torch.cat(bs), torch.cat(ids)

class SolubilityMPNN(nn.Module):
    def __init__(self, hidden=64, layers=3):
        super().__init__()
        self.embed = nn.Linear(FEATURES, hidden)
        self.messages = nn.ModuleList([nn.Sequential(nn.Linear(hidden+6,hidden),nn.SiLU(),nn.Linear(hidden,hidden)) for _ in range(layers)])
        self.updates = nn.ModuleList([nn.GRUCell(hidden,hidden) for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(hidden*2,64),nn.SiLU(),nn.Dropout(0.1),nn.Linear(64,1))

    def forward(self,x,edges,bonds,ids):
        h = torch.relu(self.embed(x))
        src, dst = edges
        for message, update in zip(self.messages,self.updates):
            agg = torch.zeros_like(h)
            agg.index_add_(0,dst,message(torch.cat([h[src],bonds],1)))
            h = update(agg,h)
        n = int(ids.max())+1
        sums = h.new_zeros(n,h.shape[1]); sums.index_add_(0,ids,h)
        counts = torch.bincount(ids,minlength=n).to(h.dtype).unsqueeze(1)
        return self.readout(torch.cat([sums/counts,sums/10],1)).squeeze(1)
