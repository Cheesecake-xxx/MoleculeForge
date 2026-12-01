# MoleculeForge

基于图神经网络与三维分子可视化的本地 AI 分子设计实验室。包含真实 CPU Bond-MPNN 推理、原子归因和受约束分子优化，无需 API Key。

![MoleculeForge 原子归因与 AI 分子优化](artifacts/phase2-insights.png)

## 第二阶段：解释与目标引导搜索

原模型和权重保持不变。启动后在工作台下方使用新增 AI 分析区：

- 点击“解释 AI 预测”：128 步梯形积分 Integrated Gradients，固定连接与键特征，从全零原子特征基线积分到当前输入；展示带 0 起始原子索引的独立 RDKit SVG 与每原子 logS 归因值。橙色为正、蓝色为负，按当前分子最大绝对归因缩放。可关闭、重新开启。方法详情显示基线输出、归因和与数值残差。零特征基线是合成输入，分数不是实验因果贡献，归因图索引对应其 canonical SMILES，不对应 Ketcher 内部顺序。
- 选择提高或降低预测水溶性，点击“开始 AI 优化”：单轮局部搜索，只作一次 C/N/O/卤素替换、芳香 C→N，或在有氢的碳上添加羟基、氨基、甲基。不删除原环连接骨架；RDKit 校验、canonical SMILES 去重、过滤带电候选和亲本相似度低于 0.25 的候选。最多 400 次提案、96 个合法候选、批量 CPU GNN 评分，返回最多 6 个沿目标改善的候选。没有改善时如实返回空结果。后台任务接口报告实际阶段与已评估数量；同时最多运行一个搜索任务，内存保留最近 16 个任务。
- 点击候选卡片“载入候选并比较”：另行生成真实 ETKDG 构象，失败则保留当前版本并显示错误；成功后新增历史版本，以搜索起点为参考自动比较。候选仅通过结构合法性筛查，未保证稳定、可合成或实验水溶性改善。
- 预测面板与候选卡片展示到 **893 个 ESOL 训练分子** 的最大 Morgan Tanimoto 相似度（radius 2，2048 位），不使用验证/测试分子。低于 0.4 时提醒可能超出适用范围；此阈值是启发式，未经校准，不是置信度或准确率。可展开最近邻 SMILES 与说明。

新增接口：`POST /api/explain`、`POST /api/optimize`（structure、goal=increase/decrease）、`GET /api/optimize/{job_id}`；原 `POST /api/predict` 增加 domain 字段。

验证：`python -m pytest backend/test_core.py backend/test_intelligence.py -q`；服务启动后在 frontend 中运行 `node smoke-phase2.mjs`，检查归因切换、相似性、搜索、候选载入、三维及源分子比较。无需重新训练或安装依赖。

本地 AI 分子设计实验室：React + TypeScript + Ketcher + 3Dmol.js / FastAPI + RDKit + CPU PyTorch。无需账号、API Key 或 GPU。首次安装需联网，安装后应用和模型均在本机运行。

## 启动（Windows PowerShell）

当前目录已经安装依赖、训练模型。直接运行：

```powershell
cd D:\MoleculeForge
powershell -ExecutionPolicy Bypass -File start.ps1
```

打开 http://127.0.0.1:8000 。此方式由 FastAPI 同时提供构建后的前端和 API，只需一个终端。Ctrl+C 停止。

新环境要求 Python 3.11–3.13、Node.js 22+，执行：

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
powershell -ExecutionPolicy Bypass -File start.ps1
```

已在 Python 3.13 / Node.js 26 / Windows 上验证。依赖锁定见 `frontend/package-lock.json`、`backend/requirements-lock.txt`；后者为本次 Windows CPU 环境快照。开发时也可分两个终端运行：

```powershell
# 终端一，在项目根目录
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
# 终端二
cd frontend
npm.cmd run dev
```

开发前端地址 http://127.0.0.1:5173 ，通过 Vite 代理访问 API。API 文档 http://127.0.0.1:8000/docs 。

## 使用

1. 点击咖啡因、阿司匹林、布洛芬、对乙酰氨基酚、乙醇或苯甲酸。加载真实 RDKit 构象，并预测原始版本。
2. 在 Ketcher 中用原子、化学键、橡皮擦工具修改结构。也可在底部输入 SMILES 并载入编辑器。
3. 点击“保存并更新 3D”。RDKit 验证结构，ETKDGv3 生成构象，使用 MMFF94/UFF 优化。失败时显示错误，不展示为新构象。
4. 点击“运行 AI 预测”，执行本机 GNN 前向计算。
5. 查看二维结构、预测 logS、分子量、LogP、TPSA 的版本差异。下拉框切换参考版本；点击历史记录恢复任意版本，回退按钮恢复前一版本。
6. 可导出带三维坐标的 SDF。历史记录保存在当前页面会话中；刷新页面或切换预置分子会开始新实验。

## 真实模型与训练

```powershell
.\.venv\Scripts\python.exe -m backend.train --epochs 180 --seed 42
```

数据：[MoleculeNet ESOL / DeepChem Delaney](https://github.com/deepchem/deepchem/blob/master/deepchem/molnet/load_function/delaney_datasets.py)，原始 1128 行，按 canonical SMILES 去重后 1117 个分子。标签为 **measured log solubility in mols per litre**，不使用 CSV 的 ESOL 规则预测列。

模型为纯 PyTorch Bond-MPNN：17 维原子特征、6 维键特征、3 层键感知消息传递、GRU 更新、均值和求和池化、MLP 回归，110465 个可训练参数。模型输入只有分子图，RDKit 分子量/LogP/TPSA 不参与预测。

训练使用 CPU、AdamW、标准化标签、固定随机种子。按 Bemis–Murcko 骨架分组划分训练 / 验证 / 测试（893 / 111 / 113），空骨架的无环分子保持在同一组；同一 canonical SMILES 不跨集合。验证集选择最优权重，测试集只在训练结束评估。

本次实际训练 180 轮：测试 RMSE **0.9197 logS**，MAE **0.6751**；训练标签均值基线测试 RMSE **2.4515**。单次小数据集划分的结果不代表外部验证表现。

- 权重：`backend/models/esol_mpnn.pt`
- 数据来源、SHA256、模型参数和真实评估：`backend/models/metrics.json`
- 可审计的划分：`backend/models/split.json`
- 数据缓存：`backend/data/delaney-processed.csv`

重新训练后重启后端以载入新权重。权重缺失时 API 返回 503，仍可编辑结构、生成三维构象及计算描述符。

logS = log10(溶解度 / mol·L⁻¹)。数值越高表示预测溶解度越高。GNN 结果是模型估计，非实验测量；不表示药效、毒性或治疗能力。三维构象为可复现的计算构象，不是实验结构；MMFF/UFF 未收敛时 API 会如实标记迭代上限。MVP 仅支持单个连通的小分子，最多 150 个重原子。

## 核心验证

```powershell
.\.venv\Scripts\python.exe -m pytest backend/test_core.py -q
cd frontend
npm.cmd run build
# 已启动 8000 服务且安装本机 Edge 时
node smoke.mjs
```

后端覆盖全部预置分子、真实三维坐标和 Molfile 往返、非法结构拒绝、真实 CPU 推理、编辑前后结果变化、原子顺序与批处理不变性。浏览器检查载入、编辑器导入、更新构象、预测、对比及版本恢复。

后续可完善：跨会话实验保存与导入、集成模型及适用域/不确定性、更多训练划分和外部分子评估。上游 Ketcher 的包体较大，首次页面加载需解析本地编辑器资源。
