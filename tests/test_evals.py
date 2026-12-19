"""The eval suite is also the regression gate: every scenario must pass and the quality floors must hold."""
from pathlib import Path

import pytest

from evals.datasets import JOURNEYS, TASKS
from evals.run import qa_eval, retrieval_eval, task_eval
from workplace_agent.retrieval.index import PolicyIndex

INDEX = PolicyIndex.from_folder(Path(__file__).resolve().parents[1] / "knowledge")
RESULTS = {r["name"]: r for r in task_eval()}


@pytest.mark.parametrize("name", [t[0] for t in TASKS] + [j[0] for j in JOURNEYS])
def test_scenario(name):
    r = RESULTS[name]
    assert r["passed"], r["failures"]


def test_quality_floors():
    qa = qa_eval(INDEX)
    assert qa["citation_accuracy"] >= 0.90
    assert qa["abstain_recall"] >= 0.85
    assert qa["uncited_answers"] == 0
    assert retrieval_eval(INDEX)["hybrid"]["recall@3"] >= 0.95
