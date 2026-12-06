from ragdbt.lineage import Lineage


def test_chunk_kinds_and_ids(chunks):
    ids = {c.id for c in chunks}
    assert "model:shop__customer_revenue" in ids
    assert "column:stg_shop__order.amount" in ids
    assert "lineage:shop__customer_revenue" in ids
    assert "source:shop.order" in ids
    assert "source_column:shop.order.amount" in ids
    assert len(ids) == len(chunks), "les identifiants de chunks doivent être uniques"


def test_model_chunk_mentions_tests_and_columns(chunks):
    c = next(c for c in chunks if c.id == "model:shop__customer_revenue")
    assert "unique_combination_of_columns(source_relation, customer_id)" in c.text
    assert "revenue" in c.text and "status" in c.text


def test_lineage_walks(project):
    lin = Lineage(project.edges)
    up = lin.upstream("shop__customer_revenue")
    assert up[0] == "int_shop__orders_enriched"                     # du plus proche au plus lointain
    assert {"source:shop.order", "source:shop.customer"} <= set(up)
    assert lin.downstream("stg_shop__order") == ["int_shop__orders_enriched", "shop__customer_revenue"]
    assert lin.upstream("shop__customer_revenue", depth=1) == ["int_shop__orders_enriched"]
    text = lin.describe("int_shop__orders_enriched")
    assert "Directly used by: shop__customer_revenue" in text
