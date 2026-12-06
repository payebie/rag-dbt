from ragdbt.glossary import expand
from ragdbt.retrieval import BM25, Retriever, rrf, tokenize


def test_tokenize_keeps_and_splits_identifiers():
    toks = tokenize("What is balance_transaction_net?")
    assert "balance_transaction_net" in toks and "balance" in toks and "net" in toks
    assert "what" not in toks                       # mot vide
    assert tokenize("transactions") == ["transaction"]


def test_bm25_prefers_matching_document():
    bm = BM25([tokenize("order amount in cents"), tokenize("customer status active")])
    s = bm.scores(tokenize("customer status"))
    assert s[1] > s[0] == 0


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 1, 3]])[:2] in ([1, 2], [2, 1])
    assert rrf([[5, 1], [1, 6]])[0] == 1             # présent dans les deux classements


def test_glossary_translates_french_terms():
    assert "subscription" in expand("Quels statuts un abonnement peut-il avoir ?")
    assert "status" in expand("Quels statuts un abonnement peut-il avoir ?")
    assert expand("bonjour") == ""


def test_entity_linking_finds_models_columns_sources(chunks):
    r = Retriever(chunks)
    ids = [chunks[i].id for i in r.entity_rank("que contient revenue dans shop__customer_revenue ?")]
    assert ids[:2] == ["model:shop__customer_revenue", "lineage:shop__customer_revenue"]
    assert "column:shop__customer_revenue.revenue" in ids
    ids = [chunks[i].id for i in r.entity_rank("quel modèle lit la table source shop.order ?")]
    assert "source:shop.order" in ids


def test_search_french_question_with_glossary(chunks):
    r = Retriever(chunks)
    top = [c.id for c, _ in r.search("Quel est le statut du client ?", k=3, mode="bm25")]
    assert "column:shop__customer_revenue.status" in top
    assert r.search("zzzz qqqq", k=3, mode="bm25", glossary=False, entities=False) == []
