import pandas as pd

from ..storage.repository import read, write


def summary(run):
    def get(name):
        return pd.read_csv(run / f"tables/{name}.csv")

    sample = get("sample").iloc[0]
    diff = get("contrasts").iloc[0]
    rq = get("brand_injection").iloc[0]
    rr = get("retention").iloc[-1]
    meta = read(run / "run_manifest.json")
    stats = read(run / "data/sampling.json")
    lines = [
        f"# {run.name} · {meta['split']}",
        f"抽中 {sample.selected:.0f} 条，目标 {stats['requested']} 条。共同样本 Q1 为 {sample.q1:.0f} 条，Q2 为 {sample.q2:.0f} 条。",
        "## RQ1",
        f"G8 减 G1 的头部超额曝光率差为 {diff.excess_pp:+.2f} 个百分点，NDCG@5 差为 {diff.ndcg5:+.4f}，HHI 差为 {diff.hhi:+.6f}。G3 为语义参照。",
        "## RQ2",
    ]
    for x in get("module_means").itertuples():
        lines.append(
            f"{x.module} 的四组配对平均差为 {x.excess_pp:+.2f} 个百分点，NDCG@5 差为 {x.ndcg5:+.4f}。"
        )
    lines.extend(
        [
            f"S8 总相对保留率为 {rr.rr:.4f}。",
            "## RQ3",
            f"有效改写 {rq.valid} 条，无效 {rq.invalid} 条，其中 {rq.introduced} 条引入品牌。BIR 为 {rq.bir:.4f}（{rq.status}）。",
            f"新增品牌对 {rq.pairs} 个，头部 {rq.head_pairs} 个。可配对 {rq.paired} 个，S1 入选 {rq.s1_count} 个，S2 入选 {rq.s2_count} 个。",
            "## 失败与资源",
        ]
    )
    for row in get("failures").itertuples():
        if row.final_failed or row.upstream_failed:
            lines.append(
                f"{row.group} 最终失败 {row.final_failed}，上游失效 {row.upstream_failed}。"
            )
    for row in get("resources").itertuples():
        lines.append(
            f"{row.model} 实测推理 {row.seconds:.2f} 秒，缓存命中 {row.hits} 次，峰值显存 {row.peak_bytes} 字节。"
        )
    if meta["split"] == "pilot":
        lines.append(
            f"按每条查询等时外推，500 条约需 {get('resources').measured_seconds.sum() * 500 / sample.selected:.0f} 秒推理时间，未计冷启动与缓存差异。"
        )
    lines.append(
        "固定候选集上的描述性展示机会无法推断点击、销量、真实意图或福利。训练词典可能漏检新品牌。G7 与 G8 同时改变角色和理由要求。"
    )
    write(run / "reports/summary.md", "\n\n".join(lines).replace("nan", "NA"))
    write(
        run / "reports/method_notes.md",
        f"""# 方法与复现说明

运行 {run.name} 的配置见 frozen.yaml。商品按本地编号稳定破平，训练商品覆盖阈值为 {stats["threshold"]}，临界并列 {stats["ties"]}，实际头部比例 {stats["head_fraction"]:.4f}。此代理不衡量市场份额。通用截断占比 {stats["truncated_share"]:.4f}。

同一编号跨原文或跨分区的记录全部隔离，见 query_conflicts.parquet。空规范品牌键剔除。别名与歧义规则保存在 data 下，依据训练文本制定，未完成的人工审查保留 provisional 标记。未见品牌可能漏检。人工复核仅影响 RQ3。

预实验的推荐模板曾返回两个相邻数组，前 16 条训练请求重试后仍不合格。冻结前在共同推荐模板末尾明确单个 JSON 对象的字段结构，保持原有排序、理由要求、严格解析与一次重试。先对原查询评分，再改写并复用商品向量。设备和精度见 run_manifest.json。已知普通词（如 find）和英语所有格后缀可能误匹配为品牌，自动命中需要人工核验。

G0 每轮计算集中度后取均值。HHI 使用 0–1 尺度，D 单位为百分点，其他份额为小数。NA 表示无分母、对数未定义、指标不适用或测量不可得，不加平滑项。阶段分解仅针对 S8，不能替代模块开关对比。资源按批次平摊请求耗时，缓存记录保留首次测量值。

使用 python -m pipeline report --run runs/{run.name} --offline 离线复算。
""",
    )
