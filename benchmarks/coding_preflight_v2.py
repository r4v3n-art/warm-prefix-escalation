"""Require unchanged references and 30 repeatable strict wrong-approach failures."""
from dataclasses import asdict
import argparse
import hashlib
import json
from pathlib import Path

from benchmarks.coding_tasks_v2 import TASKS,FROZEN_TASKS
from benchmarks.coding_verifier import failure_stub, isolation_preflight, verify


def check():
    isolation_preflight()
    errors=[]
    frozen={}
    for task,orig in zip(TASKS,FROZEN_TASKS,strict=True):
        assert (task.name,task.signature,task.invariants,task.suite,task.reference)==(
                orig.name,orig.signature,orig.invariants,orig.suite,orig.reference)
        ref=verify(task,task.reference)
        if ref.total!=6 or not ref.full_pass:
            errors.append(f"{task.name} reference: {ref.status}, {ref.passed}/{ref.total}")
        branches=[]
        for i in range(3):
            source,target,_=task.draft(i)
            compile(source,task.name,"exec")
            verdict=verify(task,source)
            if (verdict.total!=6 or verdict.passed>2 or verdict.status!="test_failed" or
                verdict.tests.get(target,{}).get("status")!="failure" or len(verdict.tests)!=6):
                errors.append(f"{task.name} branch {i+1}: {verdict.status}, {verdict.passed}/{verdict.total}, "
                              f"{target}={verdict.tests.get(target,{}).get('status')}")
                continue
            stub=failure_stub(task,i,verdict)
            repeat=verify(task,source)
            if (repeat.passed!=verdict.passed or repeat.tests.keys()!=verdict.tests.keys()
                or failure_stub(task,i,repeat)!=stub):
                errors.append(f"{task.name} branch {i+1}: non-reproducible verifier result")
            branches.append(dict(target=target,stub=stub,verdict=asdict(verdict),
                                 draft_sha256=hashlib.sha256(source.encode()).hexdigest()))
        frozen[task.name]=dict(reference=asdict(ref),branches=branches,
            suite_sha256=hashlib.sha256(task.suite.encode()).hexdigest())
        print(task.name,ref.passed,[b["verdict"]["passed"] for b in branches],flush=True)
    if errors:
        raise SystemExit("\n".join(errors))
    return frozen


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=check()
    with a.out.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
