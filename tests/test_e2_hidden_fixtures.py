"""Structural checks and an opt-in isolated reference preflight for E2 v2."""
import ast
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from benchmarks.coding_tasks_p3 import TASKS, hidden_task
from benchmarks.coding_tasks_p3_hidden import HIDDEN_TESTS
from benchmarks.coding_verifier import isolation_preflight, verify


def test_held_out_fixture_coverage_and_public_separation():
    assert set(HIDDEN_TESTS) == {task.name for task in TASKS}
    assert sum(len(task.tests) for task in TASKS) == 240
    assert sum(len(cases) for cases in HIDDEN_TESTS.values()) == 400
    for task in TASKS:
        hidden = hidden_task(task)
        assert hidden is not task
        assert hidden.signature == task.signature and hidden.invariants == task.invariants
        assert len(task.tests) == 6 and len(hidden.tests) == 10
        assert not hidden.regressions
        assert set(dict(task.tests)).isdisjoint(dict(hidden.tests))
        public_ast = {ast.dump(ast.parse(body)) for _, body in task.tests}
        hidden_ast = {ast.dump(ast.parse(body)) for _, body in hidden.tests}
        assert len(hidden_ast) == 10 and public_ast.isdisjoint(hidden_ast)


@pytest.mark.skipif(os.environ.get("PAPER3_VALIDATE_REFERENCES") != "1",
                    reason="set PAPER3_VALIDATE_REFERENCES=1 to run all reference suites in offline Docker")
def test_all_public_and_hidden_references_pass_in_isolation():
    isolation_preflight()
    cases = [(suite, kind, total)
             for task in TASKS
             for suite, kind, total in ((task, "public", 6), (hidden_task(task), "hidden", 10))]
    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(lambda item: verify(item[0], item[0].reference), cases))
    failures = [(suite.name, kind, verdict.passed, verdict.output)
                for (suite, kind, total), verdict in zip(cases, outcomes)
                if not verdict.full_pass or verdict.passed != total]
    assert not failures, failures
