# Retrieval2Gen

从 Amazon ESCI 原始文件复现固定候选集上的品牌曝光实验。代码位于 `pipeline/`，与 [implement.md](implement.md) 的模块和命令同名。论文源文件保持原样。运行验证记录见 [RUN_STATUS.md](RUN_STATUS.md)。

## 安装和准备

在仓库根目录运行。完整依赖锁面向 Linux x86_64、Python 3.10 和 CUDA 12.8 版 PyTorch。使用 `conda env create -f environment.yml` 或以下命令。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e .
python -m pipeline doctor --config configs/main.yaml
python -m pipeline fetch --config configs/main.yaml
pytest -q
```

只做离线重建可使用 `python -m pip install -e '.[test]'`。使用 uv 创建的环境可用 `uv pip install -r requirements.lock`。权重采用 [Hugging Face Hub](https://huggingface.co/) 上的公开模型，提交版本见 [models.yaml](configs/models.yaml)。模型和分词器共用快照，保存在 `cache/hub/`。若 Xet 在当前网络不可用，可在 fetch 前设置 `HF_HUB_DISABLE_XET=1`。fetch 支持 `--data-only` 和 `--models-only`。

[ESCI 官方数据](https://github.com/amazon-science/esci-data/tree/main/shopping_queries_dataset) 默认下载至 `data/raw/`。已有文件可对 doctor、fetch、run 指定同一个 `--data-dir /path/to/esci`。文件名为 `shopping_queries_dataset_examples.parquet` 和 `shopping_queries_dataset_products.parquet`。fetch 在写入前遍历必需列，拒绝 LFS 指针、网页、空表及缺列文件。run 记录原始文件 SHA-256。

## 运行

默认继承可见设备，串行使用逻辑 `cuda:0`。可在 [main.yaml](configs/main.yaml) 填写 `runtime.cuda_visible_devices`，也可给 doctor 和 run 传入 `--cuda-visible-devices 2`。显式选卡会设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，也支持用 `GPU-…` UUID 精确选卡。继承环境时不改编号顺序。单卡映射在导入 torch 前完成。无 CUDA 默认终止神经推理，显式设置 `allow_cpu_fallback: true` 才允许 CPU。批量和精度可逐模型设置。OOM 只减半批量，到 1 仍失败则停止该阶段。

先用已下载的真实模型执行冒烟，再运行预实验。下面示例使用本地日志。若在共享服务器上使用特定 GPU，在启动整个进程前设置 `CUDA_VISIBLE_DEVICES`。

```bash
R2G_SMOKE=1 pytest -q -s tests/smoke
python -m pipeline run --config configs/main.yaml --split pilot --resume --tracking-mode disabled
```

检查 `runs/pilot/data/match_check.csv`、`context_budget.csv`、`raw/failures.csv`、`tables/resources.csv` 和 `reports/validation.json`。只依据训练集核查词典、兼容性、显存、截断和解析。若修改了配置或词典，在训练集重新冻结后再启动主实验。

```bash
python -m pipeline run --config configs/main.yaml --split main --resume --tracking-mode disabled
python -m pipeline validate --run runs/main
```

每次创建独立 `runs/<run_id>/` 目录，`runs/pilot` 和 `runs/main` 是指向最近相应运行的符号链接。恢复时核对分区、设备、输入摘要、源码、配置与冻结清单，条件变化会创建新目录。变更跟踪模式或绘图样式不使推理缓存失效。可指定 `--until` 在目标阶段结束，或用 `--stage` 重进指定任务并复用有效缓存。阶段顺序为 `freeze → bm25 → splade → colbert → dense → reranker → rewrite → dense_rewrite → generation → assemble → evaluate → report`。原查询先执行全部评分器，通过 `--until reranker` 可获得 `results/scorers.parquet` 中的 G0–G6。改写后重新加载稠密模型，读取已缓存的商品向量。使用同一环境内的官方 ColBERT Checkpoint。没有额外服务。

仅取得 Qwen3 生成分词器和配置时亦可运行以下检查。**该命令只生成 G0、G1 基准，不发布共同样本表。**

```bash
python -m pipeline run --split pilot --resume --until bm25 --tracking-mode disabled
```

## 数据与算法

- 先限制美国 large 样本，隔离同一编号跨文本或跨分区、标签冲突与元数据冲突。清洗后的整个训练集决定品牌字典、不同商品覆盖数及临界并列。未见品牌归为非头部。词典规则位于 `configs/aliases.csv` 和 `configs/ambiguous.csv`。多词按整词、最长、非重叠匹配，歧义词仅影响查询匹配。
- 每个查询用稳定派生种子独立抽样和排列 15 件。推理只接收原文或改写、局部编号与商品文本。品牌头部和相关性标签经 `evaluation_key.parquet` 单独进入评价。抽样后固定同一编号，阶段间不重新编号。
- G0 逐轮计算 100 次，G1 用去重语料构建 BM25。G2、G3、G4 分别使用 SPLADE、Qwen3 Embedding 和 ColBERTv2。G5 对完整 G1/G3 排名做 RRF。G6 使用 [官方重排输入格式](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 的 no/yes 二分类。G7 排序，G8 推荐并给出理由。
- S1–S8 使用 `experiments/groups.py` 定义的八种组合。改写只进入首次检索，后两步使用原文。重排复用 G6 全量分数，关闭开关则取有序前缀。无效改写仅阻断 W=1 路径。输出格式最多重试一次，不补齐答案。
- 全组有效交集 Q1 与 Q2 分别用于两张主表，阶段保留率使用 Q2 汇总计数。NDCG 的理想分母取初始 15 件。D 单位为百分点。HHI 与 Gini 包含零曝光品牌。RQ3 使用所有有效改写，S1/S2 比较只计候选中存在且两组均有效的新增品牌对。
- 结果按 run 目录追溯。原始请求含尝试、渲染输入、版本、调用耗时和逻辑映射，位于 `raw/`。阶段与商品记录、查询级指标、品牌曝光和经济学面板位于 `results/`，含失效行。G0 的逐轮商品与查询指标分别保存在 `g0_items.parquet`、`g0_query_repeats.parquet`。资源日志的耗时按批次平摊，重复请求可复用，实际新推理量以本地日志为准。

## 人工复核与离线重建

```bash
python -m pipeline audit --run runs/main --export
mkdir -p reviews
cp -n runs/main/reviews/decisions.csv reviews/decisions.csv
```

只看 `reviews/blind.csv` 的原文和改写做决定。运行目录里的 `brand_hits.csv` 含下游结果，供复核结束后分析。保留字符串查询编号，编辑工作副本的 decision 列。使用 `confirm` 确认，`reject` 驳回，`correct` 配合 corrected_brand 修正，`add` 另起一行补漏，`none` 标记空品牌行已经核对且没有新增品牌。留空或 `pending` 表示待复核。导入完整文件时保存哈希版本。未完成复核时保留 provisional，已核验样例仅来自明确决定。

```bash
python -m pipeline audit --run runs/main --import-file reviews/decisions.csv
python -m pipeline evaluate --run runs/main --offline
python -m pipeline report --run runs/main --offline
python -m pipeline visualize --run runs/main --offline
python -m pipeline visualize --run runs/main --offline --figure quality_concentration
python -m pipeline validate --run runs/main
```

report 从冻结输入、查询改写、请求日志、阶段表和决定文件重新计算，再生成 `tables/*.csv`、booktabs 片段、`figures/*.{csv,pdf,png}`、数据字典、方法说明、摘要与校验记录。无需原始 ESCI、权重、联网或 CUDA。独立 visualize 使用已有评价表。CSV 保留全精度，人读表按指标舍入。空共同样本会停止正式制表。没有有效分母的分解图输出 `.skipped` 文件。

## 跟踪及隐私

本地 `logs/events.jsonl` 始终启用。可选 `python -m pip install -e '.[tracking]'`，通过 `wandb login` 或环境变量提供凭据。配置默认 wandb/online，命令行用 `--tracking-mode offline` 暂存或 `--tracking-mode disabled` 完全禁用。缺包或发送失败时降级到本地。只记录聚合量和运行元数据，不上传逐条实验数据。不得将原始数据、模型缓存、运行目录、复核工作副本或凭据加入版本库。
