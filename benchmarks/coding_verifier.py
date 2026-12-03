"""Run one public pytest suite in a fresh, network-disabled Docker sandbox."""
from dataclasses import dataclass, asdict
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import shutil
from importlib.metadata import distribution
from uuid import uuid4
from functools import lru_cache
import tempfile
import xml.etree.ElementTree as ET

FENCE = re.compile(r"(?ims)^\s*```python[ \t]*\r?\n(.*?)^\s*```[ \t]*$")
RUNNER = "import os,sys; sys.path.insert(0,os.getcwd()); import pytest; sys.exit(pytest.main(sys.argv[1:]))"

@dataclass
class Verdict:
    status: str
    passed: int
    total: int
    millis: float
    tests: dict
    output: str
    error_type: str | None = None

    @property
    def full_pass(self):
        return self.status == "passed" and self.passed == self.total


def extract(text):
    m = FENCE.search(text)
    src = (m[1] if m else text).strip()
    try:
        if not src:
            return None
        compile(src, "solution.py", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return None
    return src + "\n"


IMAGE = "sha256:967dee9b712aa511092c830f12c5beb488de94a357db6e9f9c5598d4163aa9cf"
DOCKER = shutil.which("docker")


def verifier_image():
    """Use the historical image unless an explicit local image ID is supplied."""
    image = os.environ.get("PAPER3_VERIFIER_IMAGE", IMAGE)
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("PAPER3_VERIFIER_IMAGE must be an immutable Docker image ID (sha256: followed by 64 lowercase hex digits)")
    return image


INNER = r"""
import json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path
request=json.load(sys.stdin)
def oom_kills():
    # Read the container cgroup, not process RSS or a heuristic based on SIGKILL.
    try:
        return int(dict(line.split() for line in
                        Path("/sys/fs/cgroup/memory.events").read_text().splitlines())["oom_kill"])
    except (OSError, ValueError, KeyError):
        return None
os.environ.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1",
                  PYTHONHASHSEED="0", PYTEST_ADDOPTS="")
with tempfile.TemporaryDirectory(dir="/tmp") as work:
    root=Path(work); os.environ.update(HOME=work,TMPDIR=work)
    (root/"solution.py").write_text(request["source"])
    (root/"test_solution.py").write_text(request["suite"])
    before=oom_kills()
    start=time.perf_counter()
    try:
        r=subprocess.run(["pytest","-q","--tb=short","-p","no:cacheprovider","--junitxml=pytest.xml","test_solution.py"],
                         cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         timeout=10,text=True,errors="replace")
    except subprocess.TimeoutExpired:
        report={"rc":124,"xml":"","output":""}
    else:
        after=oom_kills()
        f=root/"pytest.xml"
        report={"rc":r.returncode,"xml":f.read_text()[:1000000] if f.exists() else "",
                "output":r.stdout[-16000:]}
        if r.returncode == -signal.SIGKILL and before is not None and after is not None and after > before:
            report["resource_error"]="candidate_memory_limit"
    report["millis"]=(time.perf_counter()-start)*1000
print(json.dumps(report))
"""

@lru_cache
def dependencies():
    # Bind only these known pure-Python dependencies, not the workspace or venv.
    td=tempfile.TemporaryDirectory(prefix="kv-pytest-deps-",dir=Path.home())
    dest=Path(td.name); dest.chmod(0o755)
    for pkg in ("pytest","iniconfig","packaging","pluggy","pygments"):
        dist=distribution(pkg)
        for f in dist.files:
            if f.parts[0] in {pkg,"_pytest","py.py",f"{pkg}-{dist.version}.dist-info"} and "__pycache__" not in f.parts:
                src=dist.locate_file(f)
                (dest/f).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dest/f)
    (dest/"bin").mkdir()
    shim=dest/"bin/pytest"
    shim.write_text("#!/bin/sh\nexec python3 -B -m pytest \"$@\"\n")
    shim.chmod(0o755)
    return td


def invoke(code, payload=None):
    if DOCKER is None:
        raise RuntimeError("Docker is required; generated code must never run on the host")
    name="kv-step3b-"+uuid4().hex
    deps=Path(dependencies().name).resolve()
    options=["--rm","--pull=never","--name",name,"--network","none","--read-only",
             "--cap-drop","ALL","--security-opt","no-new-privileges","--user","65534:65534",
             "--pids-limit","32","--memory","256m","--cpus","1",
             "--tmpfs","/tmp:rw,noexec,nosuid,size=32m,mode=1777",
             "--mount",f"type=bind,source={deps},target=/deps,readonly",
             "--env","PYTHONPATH=/deps","--env","PATH=/deps/bin:/usr/local/bin:/usr/bin:/bin",
             "--env","HOME=/tmp","--entrypoint","python3"]
    try:
        return subprocess.run([DOCKER,"run","-i",*options,verifier_image(),"-B","-c",code],
            input=json.dumps(payload),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            text=True,errors="replace",timeout=25)
    except subprocess.TimeoutExpired:
        subprocess.run([DOCKER,"rm","-f",name],capture_output=True,timeout=10)
        return None


def isolation_preflight():
    probe=invoke("""
import os, socket, pathlib, pytest
assert os.getuid() == 65534
assert set(x[1] for x in socket.if_nameindex()) <= {"lo"}
assert not pathlib.Path("/Users").exists()
for f in ("/uv-probe", "/deps/uv-probe"):
    try: pathlib.Path(f).write_text("not allowed")
    except OSError: pass
    else: raise AssertionError(f)
p=pathlib.Path("/tmp/probe"); p.write_text("ok"); assert p.read_text()=="ok"
print("isolation OK", pytest.__version__)
""")
    if probe is None or probe.returncode or "isolation OK" not in probe.stdout:
        raise RuntimeError(f"Docker isolation preflight failed: {probe}")


def verify(task, src):
    total=len(task.tests)
    if src is None:
        return Verdict("syntax_or_extraction",0,total,0.0,{},"")
    result=invoke(INNER,{"source":src,"suite":task.suite})
    if result is None:
        return Verdict("timeout",0,total,0.0,{},"Docker watchdog timed out")
    if result.returncode:
        raise RuntimeError(f"isolated runner failed ({result.returncode}): {result.stderr[-3000:]}")
    output=json.loads(result.stdout)
    if output["rc"] == -9 and output.get("resource_error") == "candidate_memory_limit":
        return Verdict("resource_limit",0,total,output["millis"],{},
                       "Candidate execution exceeded the isolated verifier memory limit.",
                       "candidate_memory_limit")
    if output["rc"]==124:
        return Verdict("timeout",0,total,output["millis"],{},"")
    try:
        cases=ET.fromstring(output["xml"]).findall(".//testcase")
    except ET.ParseError:
        return Verdict("verifier_error",0,total,output["millis"],{},output["output"])
    tests={}
    for case in cases:
        name=case.attrib.get("name","")
        if name not in {"test_"+n for n,_ in task.tests}:
            continue
        if len(case):
            info=case[0]
            tests[name]={"status":info.tag, "message":info.get("message","")}
        else:
            tests[name]={"status":"passed"}
    passed=sum(x["status"]=="passed" for x in tests.values())
    status="passed" if output["rc"]==0 and passed==total else "test_failed"
    if status!="passed" and passed==total:
        passed=0
    return Verdict(status,passed,total,output["millis"],tests,output["output"])


def failure_stub(task, idx, verdict):
    _, target, note=task.draft(idx)
    observed=verdict.tests.get(target,{})
    if verdict.status!="test_failed" or observed.get("status")!="failure":
        raise AssertionError(f"{task.name} branch {idx+1}: expected failure {target}; got {verdict}")
    message=" ".join(observed.get("message","").split())
    # Pytest introspection may expand bound methods/functions with ASLR addresses.
    message=re.sub(r"0x[0-9a-fA-F]+", "0xADDR", message).split(" + where ", 1)[0]
    return f"\n[VERIFIED PYTEST FAILURE — Branch {idx+1}]: {target} failed ({message[:160]}). {note}\n"


def preflight(tasks):
    isolation_preflight()
    result={}
    for task in tasks:
        ref=verify(task,task.reference)
        if not ref.full_pass:
            raise AssertionError(f"reference {task.name}: {ref}")
        branches=[]
        for i in range(len(task.regressions)):
            draft,target,_=task.draft(i)
            verdict=verify(task,draft)
            stub=failure_stub(task,i,verdict)
            branches.append({"target":target,"stub":stub,"verdict":asdict(verdict)})
        result[task.name]={"reference":asdict(ref),"branches":branches}
        print(task.name, f"{ref.passed}/{ref.total} reference tests;", "verified branches", flush=True)
    return result
