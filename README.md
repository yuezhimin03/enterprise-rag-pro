# enterprise-rag-pro · 企业知识库 RAG Pro

面向企业内部知识库场景的 RAG 系统：混合检索（BM25 + 向量 + RRF 融合）、交叉特征重排、文档级 ACL 前置过滤、chunk 级引用溯源、低置信拒答、增量索引，以及一套可一键运行的标注评测体系。标准库零依赖离线可跑；配置 DeepSeek 环境变量后自动切换为大模型生成。

> **个人项目声明**：作者为 2026 届应届生，这是个人学习/求职项目，不是生产系统。仓库内 13 篇示例企业文档（人事/财务/IT/研发/销售/法务/行政/产品）为**虚构内容**，评测集为作者自建小样本标注集（44 题），指标只反映该小样本上的表现，不代表生产环境效果。无任何真实企业数据、用户数据或业务指标。

## 架构

```
文档 (txt/md + frontmatter ACL)
  │  标题层级感知切分（heading_path、重叠窗口）
  ▼
增量索引 IncrementalIndex ── 文档 hash 变更检测，只重建变更文档
  │                            （chunk / 向量 / manifest 可持久化 JSON）
  ▼
ACL 前置过滤 ── 越权 chunk 不进入候选集（不是检索后过滤）
  ▼
混合检索 ── 自建 BM25（中文 unigram+bigram） + 向量检索（可插拔 Embedding）
  │          RRF（Reciprocal Rank Fusion, k=60）融合两路排名
  ▼
重排 ── 交叉特征重排（覆盖率/标题/标题路径/短语/BM25/向量加权）
  │      可插拔真实 cross-encoder reranker 接口
  ▼
置信门 ── 重排分 / 查询覆盖率低于阈值 → 拒答（阈值可配）
  ▼
生成 ── DeepSeek（环境变量接入）或离线抽取式生成
  │      Prompt 带引用约束；生成后校验引用覆盖率，LLM 故障自动回退抽取式
  ▼
答案 + chunk 级引用 + 来源分数明细（Web UI / CLI / HTTP API）
```

## 核心功能

| 模块 | 实现 | 说明 |
|---|---|---|
| 文档管线 | `chunking.py` | txt/md 加载、frontmatter 元数据（部门/角色/可见性）、标题层级感知切分、段落打包 + 超长段落重叠窗口切分 |
| 增量索引 | `index.py` | 文档 hash（内容+ACL+标题）变更检测；未变更文档跳过切分与向量化；删除文档自动驱逐；`last_stats` 给出 added/updated/unchanged/removed/reembedded 统计，有测试证明只重建变更部分 |
| BM25 | `bm25.py` | 从零实现 Okapi BM25（k1=1.5, b=0.75），中文 unigram+bigram 分词（`tokenize.py`） |
| 向量检索 | `embeddings.py` | 默认确定性 hash 向量基线（**非语义 embedding，如实标注**）；`EmbeddingProvider` 协议 + `CallableEmbedding` 适配器可插拔真实语义模型（如 bge / embedding API） |
| 融合 | `retrieval.py` | RRF 融合 BM25 与向量两路排名，避免分数尺度归一化问题 |
| 重排 | `rerank.py` | 离线交叉特征重排（query×chunk 交互特征加权，权重显式可测）；`Reranker` 协议 + `CallableReranker` 可插拔真实 cross-encoder |
| ACL | `models.py` + `retrieval.py` | 文档级权限（部门/角色/可见性），**检索前过滤**：越权文档不进候选集、不参与打分、不出现在来源中（有测试） |
| 引用溯源 | `generation.py` | 答案逐句带 `[chunk_id]` 引用；引用覆盖率校验（只认有效 chunk_id，句号后引用正确归属）；覆盖率过低自动补引最佳来源 |
| 低置信拒答 | `pipeline.py` | 重排分与查询覆盖率双阈值（`PipelineConfig` 可配），低于阈值明确拒答而非编造 |
| 生成 | `generation.py` | DeepSeek（OpenAI 兼容 `/chat/completions`，仅读环境变量）+ 离线抽取式生成；Prompt 模板带引用与拒答约束；LLM 调用失败自动回退抽取式 |
| 评测 | `evaluation.py` + `eval/` | 自建 44 题标注集（38 可答，含 6 题口语化改写；6 应拒答），一键输出 Recall@1/3/5、MRR、拒答准确率、误拒率、引用覆盖率、引用命中率 |
| Web UI / CLI | `server.py` + `static/` + `cli.py` | 标准库 HTTP 服务 + 原生 JS 问答页（部门/角色切换演示 ACL、来源分数明细、一键评测）；CLI 支持 ingest/search/ask/eval/serve |

## 快速开始

零依赖，Python ≥ 3.11：

```bash
# 构建索引（打印增量统计）
python3 -m enterprise_rag_pro ingest

# CLI 问答（离线抽取式生成）
python3 -m enterprise_rag_pro --offline ask "年假有几天，上限是多少？" --department 人事

# 演示 ACL：销售部门问财务受限文档 → 拒答且来源中无该文档
python3 -m enterprise_rag_pro --offline ask "薪酬核算双人复核流程是什么？" --department 销售 --roles sales

# Web 问答页
python3 -m enterprise_rag_pro serve --port 8000   # 打开 http://127.0.0.1:8000

# 一键评测
python3 -m enterprise_rag_pro eval --out eval/results.json

# 单元测试（44 个，标准库 unittest）
python3 -m unittest discover -s tests -v

# Docker
docker build -t enterprise-rag-pro . && docker run -p 8000:8000 enterprise-rag-pro
```

## DeepSeek 接入

代码只从环境变量读取凭据，**任何 Key 都不写进代码、README、日志或示例**：

```bash
export DEEPSEEK_API_KEY="<your-key>"        # 必填才启用大模型生成
export DEEPSEEK_MODEL="deepseek-flash"      # 可选，默认值
export DEEPSEEK_BASE_URL="https://api.deepseek.com"  # 可选，默认值
python3 -m enterprise_rag_pro ask "年假有几天？" --department 人事
```

- 未设置 `DEEPSEEK_API_KEY` 时自动使用离线抽取式生成，全功能可运行。
- `--offline` 可强制离线模式；评测命令默认离线，保证结果可复现。
- LLM 调用失败（网络/超时）自动回退抽取式生成，不让请求整体失败。
- 生成后仍做引用覆盖率校验；模型输出「根据现有资料无法回答」时按拒答处理。

## 评测方法与实际结果

- **数据集**：`eval/questions.jsonl`，作者自建标注集 44 题：38 题可答（每题标注期望文档与提问部门，含 6 题口语化改写题，如「出差住酒店公司最多报多少钱？」），6 题应拒答（天气/股票/菜谱等知识库外问题）。
- **指标**：Recall@1/3/5、MRR（文档级，基于重排后 top-5）、拒答准确率、误拒率、引用覆盖率（答案句子带有效引用的比例）、引用命中率（引用 chunk 所属文档命中期望文档的比例）。
- **运行**：`python3 -m enterprise_rag_pro eval --out eval/results.json`（离线模式，确定性可复现）。

实际运行结果（2026-12-31 本地实测，`eval/results.json` 为完整报告）：

| 指标 | 数值 |
|---|---|
| Recall@1 / @3 / @5 | 1.000 / 1.000 / 1.000 |
| MRR | 1.000 |
| 拒答准确率（6 题） | 1.000 |
| 误拒率（38 题） | 0.000 |
| 引用覆盖率 | 1.000 |
| 引用命中率 | 1.000 |

**如何看待满分**：这是小样本自建集，13 篇虚构文档主题彼此分离、问题与文档用词接近，满分是预期内的，只证明管线（切分→检索→重排→拒答→引用）在该数据集上闭环正确，**不证明泛化能力**。真实场景需用真实文档与真实用户问题扩充标注集（尤其同义改写、跨文档、多跳问题），并接入语义 embedding 后再对比指标变化——这正是评测体系存在的意义：换 embedding/reranker/阈值时用同一套指标做回归对比。

## 局限性（诚实标注）

- **默认向量是 hash 词法基线，不是语义 embedding**：只对共享词元的文本敏感，同义改写召回有限。已预留 `EmbeddingProvider` 接口，接入真实模型后管线不变。
- **离线重排是规则交叉特征**，不是 cross-encoder；已预留 `Reranker` 接口。
- **离线生成是抽取式**（原文句子拼接），流畅度与综合能力不及 LLM；DeepSeek 模式下为生成式，但引用质量依赖模型遵循 Prompt，覆盖率校验只能发现「没引用」，不能验证「引用是否真正支撑该句」（未做 NLI 式蕴含校验）。
- **分词为 unigram+bigram**，无词典分词，长尾专有名词切分粗糙。
- **索引为内存 + JSON 持久化**，无向量数据库；文档量大时需换 ANN 索引与增量 BM25。
- **ACL 为演示级**：部门/角色由请求参数传入，未接真实身份认证（SSO/JWT）；生产环境必须由服务端从登录态注入，不可信任客户端传参。
- 评测集为自建小样本（见上），无真实用户问题分布。

## 项目结构

```
enterprise_rag_pro/
  models.py      Document/Chunk/UserContext/Answer，ACL 判定
  tokenize.py    中文 unigram+bigram + 英文分词
  chunking.py    frontmatter 解析、标题层级感知切分、文档 hash
  embeddings.py  EmbeddingProvider 协议、hash 基线、Callable 适配器
  bm25.py        自建 BM25
  index.py       增量索引（变更检测/驱逐/持久化）
  retrieval.py   ACL 前置过滤 + BM25/向量 + RRF 融合
  rerank.py      Reranker 协议、交叉特征重排、Callable 适配器
  generation.py  Prompt 模板、抽取式生成、DeepSeek 接入、引用校验
  pipeline.py    检索→重排→置信门→生成→引用校验编排
  evaluation.py  Recall@k/MRR/拒答/引用指标与评测运行器
  server.py      标准库 HTTP 服务（/、/api/health、/api/ask、/api/eval）
  cli.py         ingest/search/ask/eval/serve
sample_docs/     13 篇虚构企业文档（多部门，含受限文档测 ACL）
eval/            questions.jsonl（44 题标注集）+ results.json（实测报告）
tests/           44 个 unittest（切分/增量/BM25/融合/重排/ACL/拒答/引用/指标/HTTP）
static/          原生 JS Web 问答页
Dockerfile · .github/workflows/ci.yml · pyproject.toml · LICENSE (MIT)
```

## License

MIT
