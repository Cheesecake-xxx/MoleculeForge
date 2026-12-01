import math
import pytest
import torch
from fastapi.testclient import TestClient
from rdkit import Chem
from .main import app
from .chemistry import PRESETS
from .gnn import graph, batch_graphs

client = TestClient(app)

def test_presets_have_real_conformers_and_roundtrip():
    for preset in PRESETS:
        response = client.post('/api/analyze',json={'structure':preset['smiles']})
        assert response.status_code == 200, response.text
        data = response.json(); mol = Chem.MolFromMolBlock(data['sdf'],removeHs=False)
        assert mol is not None and mol.GetConformer().Is3D()
        coords = mol.GetConformer().GetPositions()
        assert coords[:,2].std() > .01
        assert data['descriptors']['mw'] > 0
        back = client.post('/api/analyze',json={'structure':data['molfile']})
        assert back.status_code == 200 and back.json()['smiles']==data['smiles']

@pytest.mark.parametrize('structure',['invalid','C(C)(C)(C)(C)C','','CCO.CC'])
def test_invalid_structures(structure):
    assert client.post('/api/analyze',json={'structure':structure}).status_code==422

def test_actual_inference_and_edit_comparison():
    predictions = []
    for smiles in ['CCO','CCCCO','Cn1c(=O)c2c(ncn2C)n(C)c1=O']:
        result = client.post('/api/predict',json={'structure':smiles})
        assert result.status_code==200,result.text
        data = result.json(); assert data['device']=='cpu' and math.isfinite(data['logS'])
        assert client.post('/api/predict',json={'structure':smiles}).json()['logS']==data['logS']
        predictions.append(data['logS'])
    assert len(set(predictions))==3

def test_graph_prediction_is_invariant_to_atom_order_and_batch():
    from .main import load_model
    model,_ = load_model(); mol=Chem.MolFromSmiles('CC(=O)Oc1ccccc1C(=O)O')
    reordered=Chem.RenumberAtoms(mol,list(reversed(range(mol.GetNumAtoms()))))
    with torch.inference_mode():
        p=model(*batch_graphs([graph(mol),graph(reordered)]))
        single=model(*batch_graphs([graph(mol)]))
    assert torch.allclose(p[0],p[1],atol=1e-5)
    assert torch.allclose(p[:1],single,atol=1e-5)
