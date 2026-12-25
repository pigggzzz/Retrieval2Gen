import pandas as pd
import pytest

from pipeline.data.download import inputs, inspect
from pipeline.data.preprocess import preprocess
from pipeline.data.text import clean


def test_files(tmp_path):
    p = inputs(tmp_path)
    for fake in [b"version https://git-lfs.github.com/spec/v1", b"<html>"]:
        p["products"].write_bytes(fake)
        with pytest.raises(ValueError):
            inspect(p["products"], "products")
    assert clean(["<a>a&amp;b</a>", "c"]) == "a&b c"
    ex = []
    for i in range(6):
        ex.append(
            dict(
                query_id=i,
                product_id=str(i),
                query=f"query{i}",
                split="train",
                product_locale="us",
                large_version="true",
                esci_label="E",
            )
        )
    ex.append(dict(ex[0], split="test"))
    ex.append(dict(ex[1], esci_label="I"))
    ex[2]["large_version"] = "false"
    ex.append(ex[5])
    products = [
        dict(
            product_id=str(i),
            product_locale="us",
            product_brand="A",
            product_title="Title",
            product_description=None,
            product_bullet_point=None,
        )
        for i in [0, 1, 2, 3, 5]
    ]
    products.append(dict(products[3], product_brand="B"))
    pd.DataFrame(ex).to_parquet(p["examples"])
    pd.DataFrame(products).to_parquet(p["products"])
    out = preprocess(tmp_path, tmp_path, [])
    assert out.query_id.tolist() == ["5"]
    assert len(pd.read_parquet(tmp_path / "query_conflicts.parquet")) == 2
    assert len(pd.read_parquet(tmp_path / "unmatched.parquet")) == 2
