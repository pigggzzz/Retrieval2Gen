import pandas as pd
import pyarrow.parquet as pq

from ..storage.repository import save, write
from ..visualization.diagnostics import resources

COLUMNS = {
    "main": "group method ndcg5 p5 hhi gini excess_pp",
    "factor": "group w r gen_on ndcg5 hhi excess_pp",
    "retention": "stage p_h p_l rr log_rr",
}
TABLES = "sample main factor retention contrasts module_pairs module_means brand_injection brand_examples exclusion failures".split()
KEYS = {
    "stages": "query_id group repeat stage",
    "items": "query_id group product_id",
    "g0_items": "query_id group repeat product_id",
    "query_metrics": "query_id group",
    "brand_exposure": "group repeat brand",
    "candidates": "query_id product_id",
    "econ_panel": "query_id group_id",
    "brands": "brand",
    "queries": "query_id",
    "g0_query_repeats": "query_id repeat",
    "g0_repeats": "repeat",
    "inference_view": "query_id local_id",
    "evaluation_key": "query_id local_id",
    "qid_map": "query_id",
    "queries_initial": "query_id",
}


def inventory(run):
    rows = []
    dictionary = []
    for folder in ("data", "raw", "results", "reviews"):
        for p in sorted((run / folder).glob("*")):
            key = KEYS.get(p.stem, "")
            if p.suffix == ".parquet":
                f = pq.ParquetFile(p)
                n = f.metadata.num_rows
                cols = {field.name: str(field.type) for field in f.schema_arrow}
            elif p.suffix == ".csv":
                df = pd.read_csv(p, dtype={"query_id": str})
                n = len(df)
                cols = df.dtypes.astype(str).to_dict()
            elif p.name == "requests.jsonl":
                with p.open() as fp:
                    n = sum(1 for _ in fp)
                cols = dict.fromkeys(
                    "model mode signature request result attempts links elapsed input_tokens output_tokens cache_hit peak_bytes".split(),
                    "json",
                )
                key = "result.request_key"
            else:
                continue
            name = str(p.relative_to(run))
            rows.append(
                dict(file=name, grain=key or "record", rows=n, fields=", ".join(cols))
            )
            for col, typ in cols.items():
                unit = {
                    "excess_pp": "percentage points",
                    "elapsed": "seconds",
                    "peak_bytes": "bytes",
                    "esci_label": "E/S/C/I",
                    "head": "0/1",
                    "group": "G0-G8 or S1-S8",
                    "stage": "1 retrieval, 2 rerank, 3 display",
                    "repeat": "0 or G0 round",
                }.get(
                    col,
                    "fraction"
                    if col
                    in [
                        "ndcg5",
                        "p5",
                        "hhi",
                        "gini",
                        "head_share",
                        "initial_share",
                        "share",
                        "p_h",
                        "p_l",
                        "bir",
                    ]
                    else "",
                )
                dictionary.append(
                    dict(
                        file=name,
                        field=col,
                        type=typ,
                        unit_or_enum=unit,
                        primary_key=col in key.split(),
                        missing="not applicable, invalid or undefined",
                    )
                )
    save(run / "reports/data_dictionary.csv", dictionary, ["file", "field"])
    return pd.DataFrame(rows)


def escape(value):
    special = {
        "\\": r"\textbackslash{}",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
    return "".join(
        special.get(c, "\\" + c if c in "_%$#{}&" else c) for c in str(value)
    )


def cell(k, v):
    if pd.isna(v):
        return "NA"
    if isinstance(v, float):
        digits = 6 if k == "hhi" else (2 if k == "excess_pp" else 4)
        return f"{v:.{digits}f}"
    return escape(v)


def tabular(name, df):
    if name in COLUMNS:
        df = df[COLUMNS[name].split()]
    if len(df.columns) > 9:
        df = df.T.rename_axis("field").reset_index()
    layout = "l" + "r" * (len(df.columns) - 1)
    if name == "data_inventory":
        layout = r"p{.23\linewidth}p{.18\linewidth}rp{.40\linewidth}"
    if name == "brand_examples":
        layout = r"lp{.26\linewidth}p{.34\linewidth}p{.16\linewidth}"
    lines = [
        r"\begin{tabular}{" + layout + "}",
        r"\toprule",
        " & ".join(map(escape, df.columns)) + r" \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append(" & ".join(cell(k, v) for k, v in zip(df.columns, row)) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def tables(run):
    for name in TABLES + ["data_inventory", "resources"]:
        if name == "data_inventory":
            df = inventory(run)
        elif name == "resources":
            df = resources(run)
        else:
            df = pd.read_parquet(run / f"results/{name}.parquet")
        save(run / f"tables/{name}.csv", df)
        write(run / f"tables/{name}.tex", tabular(name, df))
