"""Private dense MLX service for reverse Experiment E; bind only to loopback."""
import argparse
from dataclasses import asdict
import gc
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Lock
from runtime.telemetry import MacPower
from time import monotonic

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import load_prompt_cache

from benchmarks.coding_tasks_p3 import TASKS
from benchmarks.coding_verifier import extract, isolation_preflight, verify
from benchmarks.mlx_scale_pilot import id_hash
from experiments.paper3.exp_b_escalation_mlx import (
    INSTRUCTION, clean_output, encode, frames, repository_notes, spec, state_for,
)
from experiments.paper3.exp_b_v2_handoff_mlx import ROOT, sha
from experiments.paper3.exp_d_dense32b_mlx import (
    C_SHA, DENSE_MODEL, DENSE_REV, frozen_thresholds, normalized_trace, rich_stub, snapshot,
)

DENSE_SHA = "87dbddf4a556625f4a78590d1476d3d9bf9e47194b78ec77f942f3815ed2ac65"
ARMS = {"large_only","warm_naive","hybrid_escalate","probe"}


def main(port):
    isolation_preflight()
    cpath = ROOT/"exp_c_closed_loop_mlx.json"
    assert sha(cpath)==C_SHA
    c = json.loads(cpath.read_text())
    dpath = ROOT/"large32b-warm.safetensors"
    assert sha(dpath)==DENSE_SHA
    model,tok = load(snapshot(DENSE_MODEL,DENSE_REV))
    notes = tok.decode(encode(tok,repository_notes())[:8168])
    prefix,tail = frames(tok,notes)
    assert len(prefix)==8176 and id_hash(prefix)==c["prefix_sha256"]
    caches,meta = load_prompt_cache(str(dpath),return_metadata=True)
    assert meta["revision"]==DENSE_REV and all(x.offset==8176 for x in caches)
    del caches
    gc.collect()
    mx.clear_cache()
    tasks = {t.name:t for t in TASKS}
    assignments = frozen_thresholds(c)
    refs = {(r["task"],r["arm"]):r for r in c["rows"]}
    prompts = {t.name:encode(tok,spec(t)+INSTRUCTION) for t in TASKS}
    manifest = dict(prefix=prefix,tail=tail,source_c_sha=C_SHA,dense_sha=DENSE_SHA,dense_rev=DENSE_REV,
                    fold_thresholds=c["fold_thresholds"],tasks=[dict(name=t.name,prompt=prompts[t.name],
                    fold=assignments[t.name][0],tau=assignments[t.name][1],
                    ids_sha256=refs[t.name,"small_only"]["attempts"][0]["ids_sha256"],
                    tests_passed=refs[t.name,"small_only"]["tests_passed"],
                    abort_token_pos=refs[t.name,"c2_early_abort_promote"]["abort_token_pos"])
                    for t in TASKS])
    gate = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass

        def reply(self,data,code=200):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path=="/manifest":
                self.reply(manifest)
            elif self.path=="/gpu":
                self.reply(dict(gb=mx.get_active_memory()/1e9,watts=power.read()))
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length","0"))
                if not 0 < n <= 131072:
                    raise ValueError("request length")
                d = json.loads(self.rfile.read(n))
                task = tasks[d["task"]]
                raw = d.get("raw","")
                if not isinstance(raw,str) or len(raw)>32768:
                    raise ValueError("candidate length")
            except (ValueError,KeyError,TypeError):
                self.send_error(400)
                return
            if self.path=="/grade":
                # Task names map to frozen suites. Generated code is never executed on the host.
                verdict = verify(task,extract(raw))
                a = asdict(verdict)
                a["full_pass"] = verdict.full_pass
                self.reply(a)
                return
            if self.path!="/dense":
                self.send_error(404)
                return
            arm = d.get("arm")
            if arm not in ARMS:
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            def emit(obj):
                self.wfile.write(b"data: "+json.dumps(obj).encode()+b"\n\n")
                self.wfile.flush()
            started=monotonic()
            try:
                with gate:
                    # Recompute every failure stub on the Mac side from the earlier signed-off public
                    # verifier result, not from unstructured caller text.
                    suffix = ""
                    v = None
                    if arm in ("warm_naive","hybrid_escalate") and d.get("verdict") is not None:
                        from benchmarks.coding_verifier import Verdict
                        v = Verdict(**{k:w for k,w in d["verdict"].items() if k!="full_pass"})
                    if v and arm=="warm_naive":
                        suffix = ("\nPrevious 4B attempt and raw pytest output:\n"+raw+
                                  "\n\n$ pytest -q --tb=short test_solution.py\n"+
                                  clean_output(v.output or f"Verifier status: {v.status}")+
                                  "\nCorrect the implementation.\n")
                    elif v and arm=="hybrid_escalate" and 2*v.passed>=v.total:
                        suffix = rich_stub(tok,v,raw)
                    suffix_ids=encode(tok,suffix)
                    mx.clear_cache()
                    mx.reset_peak_memory()
                    t=monotonic()
                    s,load_ms=state_for(model,prefix,dpath,meta)
                    s.prefill_span("task",prompts[task.name],"spec",pinned=True)
                    s.prefill_span("response",suffix_ids+tail)
                    prefill_ms=(monotonic()-t)*1000
                    ids=[]
                    emitted=""
                    # Decode cleanly at UTF-8 boundaries; wire event time is not kernel time.
                    for _ in range(1 if arm=="probe" else 1024):
                        token=mx.argmax(s.logits).item()
                        if token in tok.eos_token_ids:
                            break
                        ids.append(token)
                        current=tok.decode(ids,skip_special_tokens=True).rstrip("\ufffd")
                        if not current.startswith(emitted):
                            raise RuntimeError("non-monotonic detokenization")
                        delta=current[len(emitted):]
                        if delta:
                            emit({"text":delta})
                            emitted=current
                        s._forward([token])
                    peak=mx.get_peak_memory()/1e9
                    del s
                    mx.clear_cache()
                    emit(dict(done=True,ids_sha256=id_hash(ids),cached_tokens=8176,
                              prompt_tokens=8176+len(prompts[task.name])+len(suffix_ids)+len(tail),
                              completion_tokens=len(ids),suffix_tokens=len(suffix_ids),peak_gb=peak,
                              cache_load_ms=load_ms,prefill_ms=prefill_ms,
                              queue_ms=(t-started)*1000))
            except (ConnectionResetError,BrokenPipeError):
                return
            except Exception as exc:
                emit({"error":str(exc)})

    print("Dense MLX ready:",DENSE_REV,flush=True)
    with MacPower() as power, ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        server.serve_forever()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=18010)
    main(p.parse_args().port)
