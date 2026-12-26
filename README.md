# Retrieval2Gen

**从检索到生成，商品搜索中的品牌曝光如何变化？**

假设用户搜索“适合小厨房的咖啡机”。给关键词检索器和大语言模型相同的 15 件商品，让它们各选 5 件。两份名单有多相关？哪些品牌占据了更多位置？如果模型先改写查询，它会不会主动加入用户从未提过的品牌？

Retrieval2Gen 是一个研究商品搜索与生成式推荐的 Python 项目。它使用 [Amazon Shopping Queries Dataset（ESCI）](https://github.com/amazon-science/esci-data) 的人工相关性标注，在固定候选集上比较九种方法，并逐步追踪每件商品在哪一轮入选或被淘汰。所有模型都使用公开权重在本地推理，无需训练或付费 API。

[实验设计](#实验设计) · [快速开始](#快速开始) · [查看结果](#查看结果) · [品牌复核](#品牌复核) · [离线复现](#离线复现)

## 实验设计

项目使用美国站英文数据和官方训练、测试分区。默认从训练集抽取 50 条查询做预实验，从测试集抽取 500 条做正式实验。每条查询排除明确的品牌指向，固定 15 件商品及其初始顺序。模型能看到商品文本中的品牌，但看不到相关性标签和品牌分组。

### 实验一 · 九种方法如何分配五个展示位

| 组别 | 方法 | 选择依据 |
| --- | --- | --- |
| G0 | Random | 独立随机排列 100 轮，逐轮计算指标 |
| G1 | BM25 | 查询词与商品文本的匹配程度 |
| G2 | SPLADE | 学习得到的稀疏词项表示 |
| G3 | Qwen3 Embedding | 查询与商品的向量相似度 |
| G4 | ColBERTv2 | 查询和商品之间的词元级匹配 |
| G5 | Hybrid RRF | 融合 BM25 和稠密检索的完整排名 |
| G6 | Qwen3 Reranker | 逐件判断商品是否满足查询 |
| G7 | Qwen3-4B 列表排序 | 直接输出前五名的商品编号 |
| G8 | Qwen3-4B 生成式推荐 | 选出五件商品，并逐件说明推荐理由 |

主要比较 **G8 与 G1**，用 G3 作为语义检索参照。G7 和 G8 同时改变了模型角色和理由要求，因此两组差异不能单独归因于生成理由。

### 实验二 · 哪个环节改变了最终名单

同一批候选商品依次经过三个筛选阶段。查询改写、神经重排和生成式筛选可以独立开启或关闭，构成 S1–S8 共八种组合。

```text
原始查询 ── 可选改写 ──→ 稠密检索 ──→ 重排或顺序截取 ──→ 生成推荐或顺序截取
                         15 → 10          10 → 7                7 → 5
```

改写只影响首次检索。重排和推荐始终使用原始查询。关闭全部模块时，S1 应与 G3 的前五名逐位相同。

- **模块比较**将只相差一个开关的两组配对，分别报告每个模块的四组差值及其均值。
- **阶段保留率**追踪全部模块开启时，头部和非头部商品各有多少进入下一轮。
- **品牌引入审计**比较原文与改写中的品牌，检查新增品牌是否有候选商品，以及开启改写后该品牌是否进入前五名。

## 如何理解指标

| 指标 | 回答的问题 |
| --- | --- |
| NDCG@5、P@5 | 排在前面的商品有多相关？五件中有多少被标为完全匹配？ |
| HHI、Gini | 展示位是否集中在少数品牌？计算时包含候选中零曝光的品牌。 |
| 头部超额曝光率 D | 入选商品的头部品牌占比比初始候选高出多少个百分点？ |
| 品牌引入率 BIR | 在所有有效改写中，有多少查询出现了原文没有的品牌？ |

例如，初始 15 件商品中有 6 件来自头部品牌，最终 5 件中有 3 件来自头部品牌，D 就是 60% − 40% = **20 个百分点**。

头部品牌按训练集中覆盖的不同商品数划分，取前 10% 并保留临界并列。这个分组衡量数据集覆盖度。每件入选商品计一次展示机会，研究范围限于给定候选集，不能由此推断市场份额、实际点击、销量或因果效应。

## 快速开始

**本次实验环境**为 Ubuntu 22.04.5 LTS（x86_64）、Python 3.10.22、PyTorch 2.8.0+cu128（CUDA 12.8）和 Transformers 4.55.4。实验使用单张 NVIDIA RTX 6000D（驱动 595.71.05），五个模型按阶段串行加载，均使用 BF16 推理，初始批大小为 8。

以下命令在仓库根目录执行。完整依赖版本见 [requirements.lock](requirements.lock)。模型版本见 [configs/models.yaml](configs/models.yaml)，采样、推理和监控参数见 [configs/main.yaml](configs/main.yaml)。

### 1. 安装与测试

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e .
pytest -q
```

已有完整运行目录、只需离线分析时，可在 Python 3.10 环境中仅安装 `python -m pip install -e '.[test]'`，然后跳到[离线复现](#离线复现)。

### 2. 选择设备并准备数据

```bash
nvidia-smi
export GPU=0
python -m pipeline doctor --cuda-visible-devices "$GPU"
python -m pipeline fetch
R2G_VISIBLE="$GPU" R2G_SMOKE=1 pytest -q -s tests/smoke
```

将示例中的 `0` 改为可用的 GPU 编号。命令行选卡优先于配置文件。当前配置指定 0 号卡，改为 `null` 可继承环境中的 `CUDA_VISIBLE_DEVICES`。程序不会自动挑选空闲卡。

首次运行 `fetch` 会下载并校验官方数据，将两份 Parquet 文件放入 `data/raw/`，模型快照放入 `cache/hub/`。已有数据时，可为 `fetch` 和 `run` 添加相同的 `--data-dir /path/to/esci`。

### 3. 运行预实验和正式实验

以下示例仅记录本地日志。先运行训练集预实验，检查样本、格式失败和资源用量。

```bash
python -m pipeline run --split pilot --resume --cuda-visible-devices "$GPU" --tracking-mode disabled
python -m pipeline validate --run runs/pilot
```

确认训练集上的品牌规则和输出格式后，使用相同配置运行测试集。

```bash
python -m pipeline run --split main --resume --cuda-visible-devices "$GPU" --tracking-mode disabled
python -m pipeline validate --run runs/main
```

中断后可重复执行带 `--resume` 的命令。程序核对冻结输入、配置、设备和代码，复用匹配的请求。需要分阶段运行时，添加 `--until bm25` 可先检查随机基准与 BM25，添加 `--until reranker` 可先完成 G0–G6。

### 可选的 Weights & Biases 监控

```bash
python -m pip install -e '.[tracking]'
wandb login
python -m pipeline run --split pilot --resume --cuda-visible-devices "$GPU" --tracking-mode online
```

配置文件默认选择 `wandb/online`。在线记录需要安装依赖并完成认证。使用 `offline` 可暂存记录，使用 `disabled` 可完全关闭 W&B。连接失败时程序继续写入本地 `logs/events.jsonl`。默认不上传原始查询、商品或逐条模型输出。

## 查看结果

每次运行都有独立的 `runs/<run_id>/` 目录。`runs/pilot` 和 `runs/main` 分别指向最近一次预实验和正式实验。建议先打开 `reports/summary.md`，再结合 `tables/failures.csv` 查看实际参与比较的查询数。

| 运行目录内的路径 | 内容 |
| --- | --- |
| `tables/main.csv`、`tables/factor.csv` | 九种方法和八种模块组合的结果 |
| `tables/module_pairs.csv`、`tables/retention.csv` | 模块配对差值和逐阶段保留率 |
| `tables/brand_injection.csv` | 品牌引入、候选可得性与入选对照 |
| `figures/quality_concentration.pdf` | 以 HHI 为横轴、NDCG@5 为纵轴的主图 |
| `results/stages.parquet`、`results/items.parquet` | 每轮有序名单和每件商品的去留 |
| `results/econ_panel.csv` | 查询与模块组合的长表，保留失败观测 |
| `reports/validation.json`、`run_manifest.json` | 校验结果、版本、设备及输入摘要 |

表格同时提供 CSV 和 LaTeX 片段，图表提供 PDF、300 dpi PNG 和绘图数据。两个实验分别使用各自所有组均有效的查询交集。格式错误只重试一次，最终失败的查询不会用默认排名补齐。

## 品牌复核

字典匹配可能把普通词识别为品牌，也可能漏掉训练集未见的品牌。标有 `provisional` 的结果仍待人工核验。

```bash
python -m pipeline audit --run runs/main --export
mkdir -p reviews
cp -n runs/main/reviews/decisions.csv reviews/decisions.csv
```

对照 `runs/main/reviews/blind.csv` 中的原文与改写，编辑工作副本 `reviews/decisions.csv`。保留查询编号，使用 `confirm` 确认、`reject` 驳回、`correct` 配合 `corrected_brand` 修正，或用 `add` 新增漏检品牌。核实无命中的空品牌行可标为 `none`，未决定的行保留 `pending`。

```bash
python -m pipeline audit --run runs/main --import-file reviews/decisions.csv
```

## 离线复现

保留完整运行目录后，可以在没有 GPU、模型权重或网络连接的机器上重算指标和报告。以下命令也适用于 `runs/pilot`。

```bash
python -m pipeline report --run runs/main --offline
python -m pipeline visualize --run runs/main --offline --figure quality_concentration
python -m pipeline validate --run runs/main
```

只需重算指标时使用 `python -m pipeline evaluate --run runs/main --offline`。图表样式可在 [configs/visualization.yaml](configs/visualization.yaml) 中调整。预实验的环境与验证记录见 [RUN_STATUS.md](RUN_STATUS.md)。

## 许可证

项目代码采用 [Apache License 2.0](LICENSE)。数据集和预训练模型分别遵循各自发布方的许可条款。
