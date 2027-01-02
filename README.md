# 基于 RAG 的轻量级企业工艺生成系统（Craft-RAG）

> 中国科学技术大学软件学院 · 研究生「软件工程实践」项目（选题一）  
> **一句话定位**：把机械加工工艺手册（PDF）变成可检索、可核对、防幻觉的知识库，支持自然语言多轮工艺问答与页码级溯源，并打通「DXF 轮廓 → 多工况参数表核对 → 自动分层粗精车 NC 生成与二维刀路回放」闭环。

---

## 一、核心亮点与已验证指标

| 指标 / 能力 | 实测结果 | 证据文档 |
|---|---|---|
| **文档解析与表格保护** | PyMuPDF + pdfplumber（无边线修复、合并单元格继承、跨页续表）；支持 4 份权威手册 36 页（217 条目）及网页端在线上传解析预览与向量复用式增量入库 | [样本索引](docs/轴类车削样本索引.md) · [M2 记录](docs/M2-分块与双索引.md) |
| **混合检索消融收益** | **4 文档 36 页 217 条扩展库（26 题全量四路消融）**：仅 BM25 **15/26（57.7%，MRR=0.41）** → 仅稠密 **22/26（84.6%，MRR=0.76）** → RRF 混合 **23/26（88.5%）** → 混合+重排 **24/26（92.3%，MRR=0.90，证据条目 75/130）** | [四路消融原件](docs/验收样例/扩展36题/四路消融汇总.json) · [M3/M4 记录](docs/M4-重排序.md) |
| **防幻觉与逐页人工评估** | 标定低分早退防线（`0.005`）+ 服务端引用绑定 + 数值硬校验；**24 题基线 100%/100%**；**36 题扩展+多轮全量逐页核对：参数/事实 34/36（94.4%）、引用支持 35/36（97.2%）、超纲拒答 4/4（0.42–0.48 s 早退）** | [36题人工评分](docs/验收样例/扩展36题/人工评分_36题.csv) · [验收报告](docs/项目验收报告.md) |
| **轻量级与响应速度** | 单机无 GPU 运行，36 题问答进程峰值内存 **214.75 MiB**；中位耗时 **2.01 s**、P95 **6.73 s**、最大 **7.70 s**（36/36 ≤ 15 s），服务错误 **0** | [36题统计原件](docs/验收样例/扩展36题/metrics.json) |
| **CAD → 多工况 NC 闭环** | 毫米级开放 DXF 读取 → 三菱 B196C 负角/7°正角多工况动态检索核对 → 单道精车或**自动分层粗+精车规划** → Haas G 代码生成 → 理想刀尖防穿料回放与**粗/精双色 SVG 刀路预览** | [本地使用与验收](docs/本地使用与验收.md) · [程序样例](docs/验收样例/O0701.nc) |
| **开源领域 RAG 调研** | 系统对比 MedRAG、RAGFlow、Dify/FastGPT 与 Craft-RAG，结合场景完成工程取舍 | [调研与对比报告](docs/开源领域RAG调研与对比报告.md) |

---

## 二、快速启动（本地演示）

要求 **Python 3.12**。在仓库根目录执行：

```bash
# 1. 创建虚拟环境并安装依赖
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

# 2. 配置密钥（.env 已被 gitignore，不会入库）
cp -n .env.example .env
# 编辑 .env，填写中科大 API Key 与硅基流动 API Key

# 3. 连通性自检与单元测试
.venv/bin/python scripts/check_api.py
.venv/bin/python -m unittest discover -s tests -v

# 4. 启动四页签网页工作台（监听 http://127.0.0.1:7861）
.venv/bin/python demo.py
```

常用命令行入口：

```bash
# 工艺问答（支持 --mode rerank / hybrid / dense / bm25）
.venv/bin/python ask.py '论文中的传动轴，粗车和精车分别用哪台机床？' --json
.venv/bin/python ask.py 'MC6015 FP 每转进给量是多少？' --mode bm25

# 增量追加或移除知识库 PDF
.venv/bin/python ingest.py --add data/raw_pdfs/Haas-Mill-NGC-2025.pdf --pages 249,410,414,415,433,438
.venv/bin/python ingest.py --remove Haas-Mill-NGC-2025.pdf

# 生成多刀粗+精车 NC 程序与工序卡（含二维 SVG 刀路回放）
.venv/bin/python nc_job.py examples/深余量多刀阶梯轴.dxf examples/多刀工单_MC6025.json

# 四路检索消融与端到端/多轮验收
.venv/bin/python eval_retrieval.py --full-ablation --dataset data/eval/扩展验收与多轮测试.jsonl
.venv/bin/python evaluate_system.py --dataset data/eval/扩展验收与多轮测试.jsonl --out output/acceptance/v2
.venv/bin/python scripts/score_reviews.py docs/验收样例/人工评分.csv
```

---

## 三、企业级竖版侧边栏工作台

采用深色固定竖版侧边导航栏 + 顶部上下文面包屑栏的工业级工作台架构，覆盖四大核心模块：

1. **工艺检索与问答**：多轮对话追问、4 种检索策略一键切换、三菱风格双栏参数规范卡片（DIN 工业数字高亮 + 直达 PDF 原页）、可折叠「检索追踪与分阶段耗时」（多阶段耗时比例条 + 精排置信度进度条），支持一键导出 Markdown 溯源报告。
2. **数控工艺与编程**：内置 3 套多工况预设模板（S45C 负角单道精车 / S45C MC6025 多刀粗精车 / SS400 7°正角精车）与 4 个 DXF 样件（含圆弧安全防错样例），实时渲染带深色 HUD 顶栏、45° 工程剖面线与 G54 基准靶标的 CAD 二维刀路仿真，配合 4 联深色数控参数读数条（DRO）、可复制 NC 代码视图与文件下载。
3. **工艺知识库**：4 联高阶 KPI 指标卡与带结构占比条的规程资产表；支持网页上传 PDF 并指定页码（如 `1-5,19`）做**解析预览**、**向量复用式增量入库**以及**零嵌入开销移除文档**。
4. **系统与模型配置**：支持会话内热切换生成/重排 API 与模型（内置 `qwen3.8-flash-next`、`glm-5.3-flash`、`Qwen2.5-7B` 快捷预设），提供 3 引擎实时连通性诊断矩阵（逐项展示实测握手延迟与状态）。

---

## 四、技术栈

| 模块 | 选型 |
|---|---|
| 语言与运行环境 | Python 3.12（单机无 GPU，峰值内存 ~213 MiB） |
| RAG 编排与校验 | 纯 Python 透明自研链路 + Pydantic 强结构校验 + 服务端数值核对 |
| 向量数据库 / 稠密嵌入 | Chroma（本地持久化余弦索引）+ `BAAI/bge-m3`（1024 维） |
| 稀疏检索与融合 | `rank_bm25`（BM25Okapi + `jieba` 牌号保留分词）+ RRF（k=60） |
| 重排序 | `BAAI/bge-reranker-v2-m3`（API / 本地 `FlagEmbedding` 双后端） |
| PDF 解析 | PyMuPDF + pdfplumber（开放边框修复、合并单元格传播、跨页续表） |
| 生成大模型 | 默认 `qwen3.8-flash-next`（中科大统一 API，OpenAI 兼容，支持网页热切换） |
| CAD / NC 交付 | `ezdxf` 轮廓解析 + 确定性 Haas 后处理 + 二维理想刀尖回放与 SVG 渲染 |
| Web 界面 | Gradio 四页签工业工作台 |

---

## 五、目录结构与文档导航

```text
craft-rag/
├── app.py / demo.py                 # Gradio 四页签工作台入口（默认端口 7861）
├── ingest.py / search.py / ask.py   # 增量建库 / 多模式检索 / 问答 CLI
├── nc_job.py / parse_pdf.py         # NC 工单导出 / PDF 解析 CLI
├── eval_retrieval.py / evaluate_system.py  # 四路检索消融与单/多轮端到端评测
├── src/
│   ├── parsing/parser.py            # PDF 正文、表格修复与跨页续表
│   ├── retrieval/                   # chunks.py / store.py / fusion.py / rerank.py
│   ├── generation/                  # pipeline.py（低分早退+数值校验）/ lookup.py
│   ├── nc/turning.py                # 多工况参数匹配、分层粗精车、回放校验与 SVG
│   └── model_settings.py            # 会话级模型配置与友好错误诊断
├── examples/                        # 两阶/三阶/深余量多刀/圆弧拦截 DXF 与 3 套工况工单
├── data/eval/                       # 6 题开发集 / 24 题基线集 / 36 题扩展及多轮测试集
├── tests/                           # 单元测试与回归测试（全量通过）
├── docs/
│   ├── 阶段技术总结报告.md            # 系统设计、创新点与核心实验结果总览
│   ├── 开源领域RAG调研与对比报告.md    # MedRAG / RAGFlow / Dify 与本项目横向对比
│   ├── 项目验收报告.md               # 端到端实测、人工评分与覆盖率说明
│   ├── 本地使用与验收.md             # 启动、网页操作、工单约定与评测复现手册
│   ├── 轴类车削样本索引.md           # 4 份公开权威手册来源与选页登记
│   ├── M0~M4 里程碑验证文档          # 环境、分块双索引、混合检索、重排逐阶段记录
│   └── 验收样例/                     # 24 题逐页人工评分.csv、answers.jsonl、metrics.json、O0701.nc
├── 项目主体/技术路线/                 # 调研报告、需求规格、概要设计说明书（v2.0 含 UML）、选型方案
├── 学习资料/RAG核心概念/              # 7 篇 RAG 核心概念通俗笔记
└── 学校要求与提交材料/                # 选题文档、开题报告、开题答辩 PPT 与问答准备
```

---

## 六、开发进度

- [x] 第 1 阶段：RAG 核心概念梳理、调研报告、需求规格说明书、概要设计说明书（含 UML）、开题答辩
- [x] M0–M4：环境与接口验证、PDF 解析、分块与双索引、混合检索 RRF、Cross-encoder 重排
- [x] P0：通用表格增强、向量复用式增量建库、网页「知识库管理」、低分早退防线、推理透明面板、24 题逐页人工评分、36 题扩展及多轮评测集
- [x] P1：多工况三菱参数表动态匹配、自动分层粗车+精车规划、粗/精双色 SVG 刀路实时回放、多工况工单模板与演示 DXF
- [x] P2：开源领域 RAG 调研对比报告、概要设计说明书 v2.0 与代码全面对齐、阶段技术总结报告与 README 完善
- [x] 4 文档 36 页（217 条）完整双索引重建、26 题全量四路消融与 36 题单/多轮端到端联测及逐页人工评分汇总
