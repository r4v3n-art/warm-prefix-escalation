"""E2 v2: compare paired warm routing policies; grade hidden tests after freezing final candidates."""
import argparse
from dataclasses import asdict, dataclass
import contextlib
import fcntl
from hashlib import sha256
import json
import math
import os
import sqlite3
import stat
from pathlib import Path
from time import monotonic

ARMS = ("direct_32b", "direct_32b_repair", "hybrid_traceback", "warm_raw")
TEMP = 0.2
CAP = 1024
PREFIX = 8176
RATES = {"8b": (0., 0., 0.), "32b": (1., .1, 3.)}  # per 1M; API-equivalent, not charges
SMOKE = ("interval-merger", "topological-order")


@dataclass(frozen=True)
class Call:
    text: str
    prompt: int
    cached: int
    completion: int
    seconds: float

    def __post_init__(self):
        for n in (self.prompt,self.cached,self.completion):
            if type(n) is not int or n<0:
                raise ValueError("Invalid token receipt")
        if self.cached>self.prompt or not math.isfinite(self.seconds) or self.seconds<0:
            raise ValueError("Invalid token receipt")


def checked_grade(verdict, label):
    """Do not interpret grader infrastructure failures as candidate failures."""
    if (getattr(verdict, "status", None) == "verifier_error"
            or getattr(verdict, "output", "") == "Docker watchdog timed out"):
        raise RuntimeError(f"{label} grader infrastructure failed; candidate not scored")
    return verdict


def packed(x):
    return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))


def digest_file(path):
    h=sha256()
    with open(path,"rb") as f:
        for block in iter(lambda: f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def sync_dir(path):
    fd=os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LiveState:
    """Private transaction journal and recoverable public append-only receipts."""
    def __init__(self,db,output,manifest,*,resume):
        self.db,self.output=db,output
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), value TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, input TEXT NOT NULL, receipt TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS grades (key TEXT PRIMARY KEY, candidate_sha TEXT NOT NULL, verdict TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS candidates (id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, candidate TEXT NOT NULL, row TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS published (id INTEGER PRIMARY KEY, row TEXT NOT NULL);""")
        prior=db.execute("SELECT value FROM manifest WHERE id=1").fetchone()
        if prior is None:
            if resume or output.exists():
                raise ValueError("Run state does not match requested new/resume mode")
            with db:
                db.execute("INSERT INTO manifest VALUES(1,?)",(packed(manifest),))
        elif not resume or prior[0]!=packed(manifest):
            raise ValueError("Resume refused: immutable protocol or provenance changed")
        self.expected=list(manifest["ordered_keys"])
        self.published=list(db.execute("SELECT id,row FROM published ORDER BY id"))
        if any(i!=j for j,(i,_) in enumerate(self.published)) or len(self.published)>len(self.expected):
            raise ValueError("Private result journal out of order")
        self._repair_output()

    def _repair_output(self):
        expected=[(row+"\n").encode() for _,row in self.published]
        if self.output.exists():
            with self.output.open("r+b") as f:
                verified=0
                size=0
                while line:=f.readline():
                    if not line.endswith(b"\n"):
                        if verified>=len(expected) or not expected[verified].startswith(line):
                            raise ValueError("Unexpected partial JSONL tail")
                        f.truncate(size)
                        f.flush()
                        os.fsync(f.fileno())
                        break
                    if verified>=len(expected) or line!=expected[verified]:
                        raise ValueError("Public receipt mismatch; refusing to overwrite")
                    verified+=1
                    size+=len(line)
        else:
            verified=0
        for line in expected[verified:]:
            self._append(line)

    def _append(self,line):
        self.output.parent.mkdir(parents=True,exist_ok=True)
        new=not self.output.exists()
        with self.output.open("ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if new:
            sync_dir(self.output.parent)

    def call(self,key,tier,suffix,repair,run):
        fingerprint=packed([tier,repair,sha256(suffix.encode()).hexdigest()])
        prior=self.db.execute("SELECT input,receipt FROM calls WHERE key=?",(key,)).fetchone()
        if prior:
            if prior[0]!=fingerprint:
                raise ValueError("Resume call inputs changed")
            saved=json.loads(prior[1])
            return Call(**saved["receipt"]),saved["wall_s"],True
        started=monotonic()
        receipt=run()
        measured=monotonic()-started
        with self.db:
            self.db.execute("INSERT INTO calls VALUES(?,?,?)",(key,fingerprint,packed(dict(receipt=asdict(receipt),wall_s=measured))))
        return receipt,0.,False

    def public(self,key,text,run):
        from benchmarks.coding_verifier import Verdict
        fingerprint=sha256(text.encode()).hexdigest()
        prior=self.db.execute("SELECT candidate_sha,verdict FROM grades WHERE key=?",(key,)).fetchone()
        if prior:
            if prior[0]!=fingerprint:
                raise ValueError("Resume public verifier input changed")
            saved=json.loads(prior[1])
            return Verdict(**saved["verdict"]),saved["wall_s"],True
        started=monotonic()
        verdict=run()
        measured=monotonic()-started
        with self.db:
            self.db.execute("INSERT INTO grades VALUES(?,?,?)",(key,fingerprint,packed(dict(verdict=asdict(verdict),wall_s=measured))))
        return verdict,0.,False

    def candidate(self,key):
        row=self.db.execute("SELECT candidate,row FROM candidates WHERE key=?",(key,)).fetchone()
        return (row[0],json.loads(row[1])) if row else None

    def freeze(self,idx,key,text,row):
        if self.expected[idx]!=key:
            raise ValueError("Candidate order differs from manifest")
        with self.db:
            self.db.execute("INSERT INTO candidates VALUES(?,?,?,?)",(idx,key,text,packed(row)))

    def seal(self):
        keys=[key for (key,) in self.db.execute("SELECT key FROM candidates ORDER BY id")]
        if keys!=self.expected:
            raise ValueError("Hidden grading blocked: candidates not completely frozen")

    def publish(self,idx,row):
        if idx!=len(self.published):
            raise ValueError("Nonsequential output append")
        value=packed(row)
        with self.db:
            self.db.execute("INSERT INTO published VALUES(?,?)",(idx,value))
        self.published.append((idx,value))
        self._append((value+"\n").encode())


def arm_order(tasks,seeds):
    for i,task in enumerate(tasks):
        for j,seed in enumerate(seeds):
            offset=(i+j)%len(ARMS)
            for arm in ARMS[offset:]+ARMS[:offset]:
                yield task,seed,arm


def arm_key(task,seed,arm):
    return packed([task.name,seed,arm])


def run_policies(tasks, seeds, backend, *, dry_run, state=None, verifier_mode="scripted"):
    """No hidden feedback reaches the generator, verifier gate, selector, or later arms."""
    pending=[]
    for idx,(task,seed,arm) in enumerate(arm_order(tasks,seeds)):
        key=arm_key(task,seed,arm)
        if state is not None and (frozen:=state.candidate(key)) is not None:
            final,row=frozen
            pending.append((task,final,row))
            continue
        start=monotonic()
        calls={tier:[] for tier in RATES}
        n=0
        replayed_wall=0.
        timing_resumed=False
        def generate(tier,suffix="",repair=False):
            nonlocal n, replayed_wall, timing_resumed
            action=lambda: backend.generate(tier,task,suffix,seed,repair=repair)
            n+=1
            if state:
                call,elapsed,restored=state.call(f"{key}:{n}",tier,suffix,repair,action)
                replayed_wall+=elapsed
                timing_resumed|=restored
            else:
                call=action()
            calls[tier].append(call)
            return call.text

        def grade(text):
            nonlocal replayed_wall,timing_resumed
            action=lambda: checked_grade(backend.public(task,text), "Public")
            if state:
                verdict,elapsed,restored=state.public(f"{key}:{n}",text,action)
                replayed_wall+=elapsed
                timing_resumed|=restored
                return checked_grade(verdict, "Public")
            return action()

        kept=False
        escalated=False
        handoff="none"
        if arm.startswith("direct_"):
            final=generate("32b")
            public=grade(final)
            first_public=public.passed
            if arm=="direct_32b_repair" and not public.full_pass:
                handoff="traceback"
                final=generate("32b",backend.traceback(public,final),repair=True)
                public=grade(final)
        else:
            final=generate("8b")
            public=grade(final)
            first_public=public.passed
            kept=public.full_pass
            if not kept:
                escalated=True
                handoff="raw" if arm=="warm_raw" else ("traceback" if 3<=public.passed<=5 else "clean")
                suffix=(backend.raw(public,final) if handoff=="raw" else
                        backend.traceback(public,final) if handoff=="traceback" else "")
                final=generate("32b",suffix)
                public=grade(final)
        active=sum(call.seconds for seq in calls.values() for call in seq)
        elapsed=active if dry_run else (monotonic()-start)+replayed_wall
        if public.total!=6 or not 0<=public.passed<=6:
            raise ValueError("Expected six public cases")
        row=dict(task_id=task.name, seed=seed, arm=arm, concurrency=1, dry_run=dry_run, temperature=TEMP, verifier_mode=verifier_mode,
                 first_public_passed=first_public, public_passed=public.passed, kept_local=kept, escalated=escalated,
                 handoff=handoff, wall_s=elapsed, timing_resumed=timing_resumed, prompt_tokens=0, completion_tokens=0, cost_usd=0.)
        for tier,records in calls.items():
            p,c,o=(sum(getattr(r,k) for r in records) for k in ("prompt","cached","completion"))
            pi,pc,po=RATES[tier]
            row.update({f"{tier}_calls":len(records),f"{tier}_active_s":sum(r.seconds for r in records),
                        f"{tier}_prompt_tokens":p,f"{tier}_cached_tokens":c,f"{tier}_completion_tokens":o})
            row["prompt_tokens"]+=p
            row["completion_tokens"]+=o
            row["cost_usd"]+=((p-c)*pi+c*pc+o*po)/1e6
        if state is not None:
            state.freeze(idx,key,final,row)
        pending.append((task,final,row))

    # No hidden result exists until every candidate is fixed; private state never joins public evidence.
    if state is not None:
        state.seal()
    for idx,(task,final,row) in enumerate(pending):
        if state is not None and idx<len(state.published):
            row.update(json.loads(state.published[idx][1]))
            continue
        hidden=checked_grade(backend.hidden(task,final), "Hidden")
        if hidden.total!=10 or not 0<=hidden.passed<=10:
            raise ValueError("Expected ten hidden cases")
        row["hidden_passed"]=hidden.passed
        row["local_false_accept"]=bool(row["kept_local"] and not hidden.full_pass)
        if state is not None:
            state.publish(idx,row)
    return [r for _,_,r in pending]


class DryBackend:
    """Explicitly scripted routing-only fixture. No model, Docker, generated-code execution, or evidence."""
    def generate(self,tier,task,suffix,seed,repair=False):
        # Two tasks exercise local acceptance, direct repair, and two forms of escalation.
        if tier=="8b":
            answer="accept" if task.name==SMOKE[0] else "partial"
        else:
            answer="repair" if repair or suffix else "dense"
        return Call(answer,8190,8176,24,.01)

    def public(self,task,text):
        from types import SimpleNamespace
        count={"accept":6,"partial":4,"dense":3,"repair":6}[text]
        if text=="dense" and task.name==SMOKE[0]:
            count=6
        return SimpleNamespace(total=6,passed=count,full_pass=count==6)

    def hidden(self,task,text):
        from types import SimpleNamespace
        count={"accept":9,"partial":4,"dense":7,"repair":10}[text]
        return SimpleNamespace(total=10,passed=count,full_pass=count==10)

    def traceback(self,verdict,text): return "synthetic public failure"
    def raw(self,verdict,text): return "synthetic raw handoff"


class GradedDryBackend(DryBackend):
    """Scripted solutions through the actual isolated six- and ten-case graders."""
    def __init__(self):
        from benchmarks.coding_verifier import isolation_preflight
        isolation_preflight()

    def generate(self,tier,task,suffix,seed,repair=False):
        from dataclasses import replace
        call=super().generate(tier,task,suffix,seed,repair)
        output=task.reference
        if call.text=="accept":
            output=output.replace("    out = []", "    if any(a < 0 for a,b in intervals): return []\n    out = []",1)
        elif call.text in ("partial","dense") and task.name==SMOKE[1]:
            output=output.replace('    if len(out)!=len(d): raise ValueError("cycle")',
                                  '    if len(out)!=len(d): return out',1)
        return replace(call,text=output)

    def public(self,task,text):
        from benchmarks.coding_verifier import extract,verify
        return verify(task,extract(text))

    def hidden(self,task,text):
        from benchmarks.coding_tasks_p3 import hidden_task
        from benchmarks.coding_verifier import extract,verify
        return verify(hidden_task(task),extract(text))

    def traceback(self,verdict,text):
        failures=[n for n,v in sorted(verdict.tests.items()) if v["status"]!="passed"]
        return "Failing public tests: " + ", ".join(failures)

    def raw(self,verdict,text):
        return "\nPrevious draft:\n"+text+"\nPublic verifier:\n"+verdict.output


class LiveBackend:
    def __init__(self,args):
        from benchmarks.coding_verifier import isolation_preflight
        isolation_preflight()
        self.args=args
        self.d=None

    def initialize_models(self):
        if self.d is not None:
            return
        import mlx.core as mx
        from experiments.paper3.exp_e2_8b_to_32b_runtime import DenseTier,preflight
        from runtime.escalator import Upstream
        args=self.args
        self.mx=mx
        self.d=DenseTier(args.reviewer_cache,args.dense_snapshot)
        from benchmarks.coding_tasks_p3 import TASKS
        proof=self.d.check(TASKS[0])
        if proof["repeated_logits_sha256"]!=self.d.reviewer_provenance["logits_sha256"]:
            raise ValueError("live dense rollback proof does not match reviewer provenance")
        class SeededUpstream(Upstream):
            # The archived 8B client remains byte-for-byte unchanged.
            v2_seed=None
            def _request(self,path,body=None):
                if path=="/completions" and self.v2_seed is not None:
                    body={**body, "seed":self.v2_seed, "temperature":TEMP}
                return super()._request(path,body)
        self.up=SeededUpstream(args.small_url,args.small_model,os.getenv("SMALL_API_KEY"),RATES["8b"],llama=True)
        preflight(self.up,self.d,1)  # explicitly dedicated slot only
        from experiments.paper3.exp_b_escalation_mlx import encode
        from experiments.paper3.exp_e2_8b_to_32b_runtime import body
        self.small_prompts={}
        for task in TASKS:
            tokens=self.d.prefix+encode(self.d.small_tok,body(task))+self.d.small_tail
            if self.up.tokenize(self.d.small_tok.decode(tokens,skip_special_tokens=False))!=tokens:
                raise ValueError(f"8B task tokenizer mismatch on {task.name}")
            self.small_prompts[task.name]=tokens

    def generate(self,tier,task,suffix,seed,repair=False):
        self.initialize_models()
        start=monotonic()
        d=self.d
        if tier=="8b":
            assert not suffix and not repair
            tokens=self.small_prompts[task.name]
            self.up.v2_seed=seed
            try:
                out=self.up.generate(tokens,CAP,0)
            finally:
                self.up.v2_seed=None
            u=out["usage"]
            if u["prompt_tokens"]!=len(tokens) or u["cached_tokens"] is None or u["cached_tokens"] < .95*PREFIX:
                raise ValueError("8B task token/cache receipt mismatch")
            return Call(out["text"],u["prompt_tokens"],u["cached_tokens"],u["completion_tokens"],monotonic()-start)
        mx=self.mx
        try:
            n=d.append(task,suffix)
            # A separate seed stream for the repair, matched initial draws across both direct arms.
            key=mx.random.key(seed+(100000 if repair else 0))
            ids=[]
            billed=0
            for _ in range(CAP):
                key,sub=mx.random.split(key)
                token=mx.random.categorical(d.s.logits/TEMP,key=sub).item()
                billed+=1
                if token in d.tok.eos_token_ids:
                    break
                ids.append(token)
                d.s._forward([token])
            text=d.tok.decode(ids,skip_special_tokens=True)
        finally:
            d.reset()
        return Call(text,PREFIX+len(d.task_ids[task.name])+len(d.large_tail)+n,PREFIX,billed,monotonic()-start)

    def public(self,task,text):
        from benchmarks.coding_verifier import extract,verify
        return verify(task,extract(text))

    def hidden(self,task,text):
        from benchmarks.coding_tasks_p3 import hidden_task
        from benchmarks.coding_verifier import extract,verify
        return verify(hidden_task(task),extract(text))

    def traceback(self,verdict,text):
        from experiments.paper3.exp_b_escalation_mlx import encode
        from experiments.paper3.exp_d_dense32b_mlx import rich_stub
        self.initialize_models()
        out=rich_stub(self.d.tok,verdict,text)
        if len(encode(self.d.tok,out))>300:
            raise ValueError("Traceback handoff exceeds shared cap")
        return out

    def raw(self,verdict,text):
        from experiments.paper3.exp_b_escalation_mlx import clean_output
        return "\nPrevious 8B attempt and public pytest output:\n"+text+"\n\n"+clean_output(verdict.output)+"\nCorrect the implementation.\n"


REPO = Path(__file__).resolve().parents[2]
CANONICAL_OUTPUT = REPO/"evidence/e2_v2_3seed.jsonl"


def live_manifest(args,tasks,seeds,path):
    from urllib.parse import urlsplit
    from benchmarks.coding_tasks_p3 import hidden_task
    from benchmarks.coding_verifier import verifier_image
    url=urlsplit(args.small_url)
    if url.scheme not in ("https","http") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Use a dedicated small URL without embedded credentials")
    cache=args.reviewer_cache.resolve(strict=True)
    proof=cache.with_suffix(".provenance.json")
    metadata=json.loads(proof.read_text())
    if metadata.get("cache_sha256")!=digest_file(cache):
        raise ValueError("Dense cache hash disagrees with provenance")
    sources=("experiments/paper3/exp_e2_v2.py","experiments/paper3/exp_e2_8b_to_32b_runtime.py",
             "experiments/paper3/bootstrap_dense_cache.py","benchmarks/coding_verifier.py","runtime/escalator.py")
    return dict(schema="e2-v2-durable-v1",output=str(path),seeds=seeds,temperature=TEMP,max_tokens=CAP,
                rates=RATES, ordered_keys=[arm_key(t,x,a) for t,x,a in arm_order(tasks,seeds)],
                fixtures={t.name:sha256(packed([t.signature,t.invariants,t.suite,hidden_task(t).suite]).encode()).hexdigest()
                          for t in tasks},
                source_digests={f:digest_file(REPO/f) for f in sources},
                small_url=args.small_url,small_model=args.small_model,small_build=args.small_build,
                dense_snapshot=str(args.dense_snapshot.resolve()) if args.dense_snapshot else "default-pinned",
                dense_cache_path=str(cache),dense_provenance_sha256=digest_file(proof),dense_provenance=metadata,
                verifier_image=verifier_image())


@contextlib.contextmanager
def open_live_state(directory,path,manifest,resume):
    directory=directory.resolve()
    if directory.is_relative_to(REPO) or path.is_relative_to(directory):
        raise ValueError("Private checkpoint directory must be outside checkout and public output")
    dbpath=directory/"run.sqlite"
    if resume:
        if not dbpath.is_file() or dbpath.is_symlink():
            raise ValueError("No private checkpoint database for resume")
    else:
        if path.exists():
            raise ValueError("New live report already exists")
        directory.mkdir(mode=0o700)
        sync_dir(directory.parent)
    ds=directory.stat()
    if ds.st_uid!=os.getuid() or stat.S_IMODE(ds.st_mode)!=0o700:
        raise ValueError("Private run directory must be owned by the operator with mode 0700")
    with (directory/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not resume:
            fd=os.open(dbpath,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            os.close(fd)
            sync_dir(directory)
        st=dbpath.stat()
        if st.st_uid!=os.getuid() or stat.S_IMODE(st.st_mode)!=0o600:
            raise ValueError("Private checkpoint must be owned by the operator with mode 0600")
        db=sqlite3.connect(dbpath)
        try:
            yield LiveState(db,path,manifest,resume=resume)
        finally:
            db.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seeds",type=int,default=3)
    p.add_argument("--smoke",action="store_true",help="two-task dry run unless --live is explicit")
    p.add_argument("--real-verifier",action="store_true",help="grade in the isolated verifier (required for live)")
    p.add_argument("--dry-run",action="store_true",help="run routing with synthetic receipts instead of inference")
    p.add_argument("--live",action="store_true")
    p.add_argument("--reviewer-cache",type=Path)
    p.add_argument("--dense-snapshot",type=Path)
    p.add_argument("--small-url")
    p.add_argument("--small-model",default="qwen3-8b-q4km")
    p.add_argument("--small-build",help="exact 8B binary/model build and slot label")
    p.add_argument("--state-dir",type=Path,help="new private checkpoint directory outside the checkout")
    p.add_argument("--resume",action="store_true",help="resume only from the exact immutable live manifest")
    p.add_argument("--dedicated-small-endpoint",action="store_true")
    args=p.parse_args()
    if not 1<=args.seeds<=3:
        p.error("--seeds is a count 1..3, corresponding to 42, 43, 44")
    if args.real_verifier and not (args.smoke or args.live):
        p.error("--real-verifier requires --smoke or --live")
    if args.live and (args.dry_run or not (args.real_verifier and args.reviewer_cache and args.small_url
                                            and args.small_build and args.dedicated_small_endpoint and args.state_dir)):
        p.error("live requires --real-verifier, --reviewer-cache, --small-url, --small-build, --dedicated-small-endpoint and --state-dir")
    if args.resume and not args.live:
        p.error("--resume only applies to --live")
    if not (args.live or args.smoke or args.dry_run):
        p.error("select --smoke, --dry-run or --live")
    from benchmarks.coding_tasks_p3 import TASKS
    tasks=[t for t in TASKS if not args.smoke or t.name in SMOKE]
    path=args.output.resolve()
    canonical=path==CANONICAL_OUTPUT and args.live and not args.smoke and args.seeds==3
    if path.suffix!=".jsonl" or (path.is_relative_to(REPO/"evidence") and not canonical) or path.is_relative_to(REPO/"results"):
        p.error("use a scratch .jsonl, or the exact canonical path for the complete live 3-seed sweep")
    seeds=list(range(42,42+args.seeds))
    if canonical and len(tasks)!=40:
        p.error("canonical run requires the exact forty-task cohort")
    if args.live:
        manifest=live_manifest(args,tasks,seeds,path)
        with open_live_state(args.state_dir,path,manifest,args.resume) as state:
            backend=LiveBackend(args)
            sealed=state.db.execute("SELECT count(*) FROM candidates").fetchone()[0]==len(state.expected)
            if not sealed:
                backend.initialize_models()  # setup and cache probes are outside per-row timing
            rows=run_policies(tasks,seeds,backend,dry_run=False,state=state,verifier_mode="isolated_pytest")
    else:
        if path.exists():
            p.error("report already exists")
        backend=GradedDryBackend() if args.real_verifier else DryBackend()
        mode="isolated_pytest" if args.real_verifier else "scripted"
        rows=run_policies(tasks,seeds,backend,dry_run=True,verifier_mode=mode)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    print(f"{len(rows)} {'live' if args.live else 'synthetic dry-run'} rows: {path}")


if __name__=="__main__":
    main()
