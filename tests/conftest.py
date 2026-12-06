import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ragdbt.chunks import build_chunks
from ragdbt.parsing import load_project

FIXTURE = Path(__file__).parent / "fixtures" / "mini_dbt"


@pytest.fixture(scope="session")
def project():
    return load_project(FIXTURE)


@pytest.fixture(scope="session")
def chunks(project):
    return build_chunks(project)


class FakeLLM:
    """Faux client Claude : renvoie des réponses écrites à l'avance et garde la trace des appels."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def complete(self, system, user, max_tokens, model):
        self.calls.append({"system": system, "user": user, "model": model})
        return self.answers.pop(0), {"input_tokens": 10, "output_tokens": 5}


@pytest.fixture
def fake_llm():
    return FakeLLM
