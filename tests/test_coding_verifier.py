from benchmarks.coding_tasks import TASKS, spec
import pytest

from benchmarks.coding_verifier import IMAGE, Verdict, extract, failure_stub, verifier_image


def test_reproduction_requires_immutable_local_image_id(monkeypatch):
    monkeypatch.delenv("PAPER3_VERIFIER_IMAGE", raising=False)
    assert verifier_image() == IMAGE
    monkeypatch.setenv("PAPER3_VERIFIER_IMAGE", "python:latest")
    with pytest.raises(ValueError, match="immutable Docker image ID"):
        verifier_image()
    image = "sha256:" + "a" * 64
    monkeypatch.setenv("PAPER3_VERIFIER_IMAGE", image)
    assert verifier_image() == image

def test_extract():
    assert extract('preamble\n```python\ndef f():\n    return 1\n```\nafter') == 'def f():\n    return 1\n'
    assert extract('answer = 42') == 'answer = 42\n'
    assert extract('```python\ndef oops(\n```') is None
    assert extract('   ') is None

def test_lossy_omits_two_and_fixtures_are_valid_python():
    assert len(TASKS) == 10
    for t in TASKS:
        for invariant in t.invariants[-2:]:
            assert invariant in spec(t) and invariant not in spec(t, lossy=True)
        compile(t.suite, t.name, "exec")
        for i in range(3):
            compile(t.draft(i)[0], t.name, "exec")

def test_stub_uses_observed_failure():
    t=TASKS[0]
    expected = t.draft(0)[1]
    v=Verdict("test_failed",5,6,1,{expected:{"status":"failure","message":"AssertionError: fail"}},"")
    assert "AssertionError: fail" in failure_stub(t,0,v)

def test_stub_ignores_pytest_memory_addresses():
    t=TASKS[1]
    expected=t.draft(0)[1]
    def stub(address):
        failure={"status":"failure","message":f"AssertionError: assert 1 is None\n + where get = <Cache object at {address}>.get"}
        return failure_stub(t,0,Verdict("test_failed",5,6,1,{expected:failure},""))
    assert stub("0xABCDEF")==stub("0x6969")


def test_candidate_memory_kill_is_scored_but_unattributed_kill_is_not(monkeypatch):
    import json
    from subprocess import CompletedProcess
    from types import SimpleNamespace
    import benchmarks.coding_verifier as verifier
    from experiments.paper3.exp_e2_v2 import checked_grade
    import pytest

    task = SimpleNamespace(tests=[("a", "assert True")], suite="def test_a(): pass")
    report = {"rc": -9, "xml": "", "output": "", "millis": 10.0}
    monkeypatch.setattr(verifier, "invoke", lambda *args: CompletedProcess(
        args, 0, json.dumps(report), ""))
    with pytest.raises(RuntimeError, match="infrastructure failed"):
        checked_grade(verifier.verify(task, "pass"), "Public")

    report["resource_error"] = "candidate_memory_limit"
    grade = checked_grade(verifier.verify(task, "pass"), "Public")
    assert grade.status == "resource_limit"
    assert grade.error_type == "candidate_memory_limit"
    assert not grade.full_pass and grade.passed == 0 and grade.total == 1
