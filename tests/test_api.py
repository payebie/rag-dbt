import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from ragdbt import api
from ragdbt.lineage import Lineage
from ragdbt.pipeline import RagPipeline


def test_ask_and_lineage_endpoints(chunks, project, fake_llm, monkeypatch):
    pipe = RagPipeline(chunks, llm=fake_llm(["customer status", "Réponse [S1]."]), mode="bm25")
    monkeypatch.setattr(api, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(api, "get_lineage", lambda: Lineage(project.edges))
    client = TestClient(api.app)
    r = client.post("/ask", json={"question": "Quel est le statut du client ?"})
    assert r.status_code == 200 and r.json()["answer"]["grounded"]
    assert client.get("/lineage/shop__customer_revenue").json()["upstream"][0] == "int_shop__orders_enriched"
    assert client.get("/lineage/inconnu").status_code == 404
    assert client.post("/ask", json={"question": "x"}).status_code == 422
