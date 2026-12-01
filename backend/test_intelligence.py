import time
import pytest
from fastapi.testclient import TestClient
from rdkit import Chem
from .main import app,load_model
from .intelligence import explain,domain,training_domain,score_mols,canonical_mol

client=TestClient(app)

def test_integrated_gradients_mapping_and_completeness():
    model,saved=load_model()
    a=explain(model,saved,'CCO'); b=explain(model,saved,'OCC')
    mol=Chem.MolFromSmiles(a['smiles'])
    assert len(a['atoms'])==mol.GetNumAtoms()
    assert [v['element'] for v in a['atoms']]==[v.GetSymbol() for v in mol.GetAtoms()]
    assert [v['score'] for v in a['atoms']]==pytest.approx([v['score'] for v in b['atoms']],abs=1e-6)
    assert abs(a['completeness_residual'])<.05
    assert any(abs(v['score'])>.001 for v in a['atoms'])
    assert a['prediction']==pytest.approx(score_mols(model,saved,[mol])[0],abs=1e-5)

def test_domain_uses_only_training_partition():
    smiles,_,_,_=training_domain()
    result=domain(canonical_mol(smiles[0]))
    assert result['training_size']==893
    assert result['max_similarity']==1.0

@pytest.mark.parametrize('goal,direction',[('increase',1),('decrease',-1)])
def test_search_jobs_valid_candidates_and_real_ranking(goal,direction):
    source='CC(=O)Oc1ccccc1C(=O)O'
    response=client.post('/api/optimize',json={'structure':source,'goal':goal})
    assert response.status_code==202,response.text
    job_id=response.json()['job_id']; deadline=time.monotonic()+20
    while True:
        job=client.get('/api/optimize/'+job_id).json()
        if job['status']!='running': break
        assert time.monotonic()<deadline
        time.sleep(.05)
    assert job['status']=='complete',job
    result=job['result']; assert 1<result['evaluated']<=96
    assert result['attempted']<=400
    cards=result['candidates']; assert cards
    values=[direction*c['logS'] for c in cards]; assert values==sorted(values,reverse=True)
    model,saved=load_model()
    for c in cards:
        mol=canonical_mol(c['smiles']);assert len(Chem.GetMolFrags(mol))==1
        assert abs(mol.GetNumHeavyAtoms()-13)<=1
        assert direction*c['delta']>0 and c['parent_similarity']>=.25
        assert score_mols(model,saved,[mol])[0]==pytest.approx(c['logS'],abs=1e-5)
    assert client.post('/api/optimize',json={'structure':'invalid','goal':goal}).status_code==422
