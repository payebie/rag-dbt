def test_models_columns_and_docs_blocks(project):
    order = project.models["stg_shop__order"]
    assert order.description == "Each record represents an order."
    assert order.layer == "staging"
    amount = next(c for c in order.columns if c.name == "amount")
    assert amount.description == "Order amount. Amounts are stored in cents."   # {{ doc() }} résolu, guillemets retirés
    order_id = next(c for c in order.columns if c.name == "order_id")
    assert order_id.tests == ["not_null", "unique"]


def test_model_level_and_argument_tests(project):
    rev = project.models["shop__customer_revenue"]
    assert rev.layer == "marts"
    assert rev.tests == ["unique_combination_of_columns(source_relation, customer_id)"]
    status = next(c for c in rev.columns if c.name == "status")
    assert status.tests == ["accepted_values(active, churned)"]


def test_sources(project):
    assert set(project.sources) == {"shop.order", "shop.customer", "shop.customer_history"}
    assert "cents" in project.sources["shop.order"].columns[1].description


def test_lineage_collapses_tmp_models_and_jinja_branches(project):
    edges = project.edges
    assert ("source:shop.order", "stg_shop__order") in edges
    # identifiant calculé en Jinja : les deux branches sont des sources possibles
    assert ("source:shop.customer", "stg_shop__customer") in edges
    assert ("source:shop.customer_history", "stg_shop__customer") in edges
    assert not any("_tmp" in a or "_tmp" in b for a, b in edges)
    assert ("int_shop__orders_enriched", "shop__customer_revenue") in edges


def test_parsing_does_not_depend_on_checkout_location(tmp_path):
    """Régression : un dépôt cloné sous /tmp ne doit pas faire passer tous les modèles pour des *_tmp."""
    import shutil

    from conftest import FIXTURE

    from ragdbt.parsing import load_project

    copy = tmp_path / "tmp" / "mini_dbt"
    shutil.copytree(FIXTURE, copy)
    edges = load_project(copy).edges
    assert ("source:shop.order", "stg_shop__order") in edges
