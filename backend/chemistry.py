from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors, Draw

PRESETS = [
    {'name':'咖啡因','label':'Caffeine','smiles':'Cn1c(=O)c2c(ncn2C)n(C)c1=O'},
    {'name':'阿司匹林','label':'Aspirin','smiles':'CC(=O)Oc1ccccc1C(=O)O'},
    {'name':'布洛芬','label':'Ibuprofen','smiles':'CC(C)Cc1ccc(C(C)C(=O)O)cc1'},
    {'name':'对乙酰氨基酚','label':'Paracetamol','smiles':'CC(=O)Nc1ccc(O)cc1'},
    {'name':'乙醇','label':'Ethanol','smiles':'CCO'},
    {'name':'苯甲酸','label':'Benzoic acid','smiles':'O=C(O)c1ccccc1'},
]

def parse(structure):
    mol = Chem.MolFromMolBlock(structure,removeHs=True) if ('M  END' in structure or 'V3000' in structure) else Chem.MolFromSmiles(structure.strip())
    if mol is None or mol.GetNumAtoms()==0: raise ValueError('结构无效或为空，请检查原子价态、化学键和环闭合。')
    if mol.GetNumHeavyAtoms()>150: raise ValueError('MVP 支持最多 150 个重原子，请使用小分子。')
    if len(Chem.GetMolFrags(mol))!=1: raise ValueError('请保留一个连通分子，暂不支持混合物或分离的盐。')
    Chem.SanitizeMol(mol)
    return mol

def describe(mol):
    return {'mw':round(Descriptors.MolWt(mol),3),'logp':round(Crippen.MolLogP(mol),3),
        'tpsa':round(rdMolDescriptors.CalcTPSA(mol),3),'hbd':rdMolDescriptors.CalcNumHBD(mol),
        'hba':rdMolDescriptors.CalcNumHBA(mol),'rotatable':rdMolDescriptors.CalcNumRotatableBonds(mol),
        'formula':rdMolDescriptors.CalcMolFormula(mol)}

def analyze(structure):
    mol = parse(structure); smiles = Chem.MolToSmiles(mol)
    flat = Chem.Mol(mol); AllChem.Compute2DCoords(flat)
    svg = Draw.MolsToGridImage([flat],molsPerRow=1,subImgSize=(300,170),useSVG=True)
    mol3d = Chem.AddHs(mol); params = AllChem.ETKDGv3(); params.randomSeed=42; params.maxIterations=1000
    if AllChem.EmbedMolecule(mol3d,params)!=0: raise ValueError('ETKDG 三维构象生成失败，请简化结构后重试。')
    optimization = 'ETKDG only'
    if AllChem.MMFFHasAllMoleculeParams(mol3d):
        code = AllChem.MMFFOptimizeMolecule(mol3d,maxIters=300); optimization = 'MMFF94 converged' if code==0 else 'MMFF94 iteration limit'
    elif AllChem.UFFHasAllMoleculeParams(mol3d):
        code = AllChem.UFFOptimizeMolecule(mol3d,maxIters=300); optimization = 'UFF converged' if code==0 else 'UFF iteration limit'
    return {'smiles':smiles,'molfile':Chem.MolToMolBlock(flat),'sdf':Chem.MolToMolBlock(mol3d),
        'svg':str(svg),'descriptors':describe(mol),'conformer':{'method':'RDKit ETKDGv3','optimization':optimization,'seed':42}}
