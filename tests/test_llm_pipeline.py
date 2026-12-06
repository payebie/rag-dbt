from ragdbt.llm import ABSTAIN, answer, parse_citations
from ragdbt.pipeline import RagPipeline


def test_parse_citations_flags_unknown_sources(chunks):
    cited, invalid = parse_citations("A [S1], B [S2] et C [S9].", chunks[:2])
    assert cited == [chunks[0].id, chunks[1].id] and invalid == ["S9"]


def test_answer_grounded_and_abstention(chunks, fake_llm):
    llm = fake_llm(["Le montant est en centimes [S1].", ABSTAIN, "Réponse sans source."])
    a = answer(llm, "unité ?", chunks[:3], "model-x")
    assert a.grounded and not a.abstained and a.citations == [chunks[0].id]
    assert "[S1]" in llm.calls[0]["user"] and "Question : unité ?" in llm.calls[0]["user"]
    b = answer(llm, "commission ?", chunks[:3], "model-x")
    assert b.abstained and b.grounded
    c = answer(llm, "x ?", chunks[:3], "model-x")
    assert not c.grounded                       # ni citation ni abstention : signalé


def test_pipeline_rewrites_retrieves_answers_and_logs(chunks, fake_llm, tmp_path):
    llm = fake_llm(["customer status", "Le statut vaut active ou churned [S1]."])
    log = tmp_path / "q.jsonl"
    pipe = RagPipeline(chunks, llm=llm, mode="bm25", k=4, log_path=log)
    res = pipe.ask("Quel est le statut du client ?")
    assert res.search_query == "customer status"
    assert res.answer.grounded and len(res.sources) <= 4
    assert log.read_text(encoding="utf-8").count("\n") == 1
