import json

from ragdbt.evaluate import Question, parse_verdict, rejudge, summarize


def test_parse_verdict_handles_clean_truncated_and_empty_outputs():
    assert parse_verdict('{"correct": true, "raison": "ok"}') == (True, "ok")
    assert parse_verdict('```json\n{"correct": false, "raison": "non"}\n```') == (False, "non")
    assert parse_verdict('{"correct": true, "raison": "La réponse indique que')[0] is True   # JSON tronqué
    assert parse_verdict("")[0] is None                                                          # rien de lisible


def _row(id_, answerable=True, abstained=False, correct=None):
    return {"id": id_, "answerable": answerable, "abstained": abstained, "grounded": True, "cites_gold": answerable,
            "correct": correct, "judge_reason": "", "answer": "Réponse [S1].", "latency_ms": 100}


def test_summarize_separates_unreadable_verdicts():
    rows = [_row("a", correct=True), _row("b", correct=False), _row("c", correct=None),
            _row("d", abstained=True), _row("e", answerable=False, abstained=True)]
    s = summarize(rows)
    assert s["judge_correct"] == 0.5 and s["judge_unreadable"] == 1
    assert s["correct_over_answerable"] == 0.25 and s["abstained_when_unanswerable"] == 1.0


def test_rejudge_only_calls_the_judge_on_given_answers(tmp_path, fake_llm):
    path = tmp_path / "generation-questions.json"
    path.write_text(json.dumps({"rows": [_row("q1"), _row("q2", abstained=True)]}), encoding="utf-8")
    questions = [Question("q1", "definition", "Q ?", "Q?", [], "réf"), Question("q2", "definition", "Q2 ?", "Q2?", [], "réf")]
    llm = fake_llm(['{"correct": true, "raison": "conforme"}'])
    data = rejudge(path, questions, llm, "model-x")
    assert len(llm.calls) == 1 and data["judge_correct"] == 1.0 and data["judge_unreadable"] == 0
    assert json.loads(path.read_text(encoding="utf-8"))["rows"][0]["judge_reason"] == "conforme"
