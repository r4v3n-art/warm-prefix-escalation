"""Deterministic local MLX generation with optional streamed upstream escalation."""
import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen
from .telemetry import estimated_cost


@dataclass
class Verification:
    score: float
    passed: bool
    # Caller provides public diagnostics scrubbed of candidate source.
    diagnostics: str = ""
    raw_log: str = ""
    detail: dict | None = None


class Upstream:
    def __init__(self, url, model, api_key=None, rates=(1., .1, 3.), llama=False):
        self.url, self.model = url.rstrip("/"), model
        self.headers = {"Content-Type": "application/json"}
        self.has_request_usage = None
        if api_key:
            self.headers["Authorization"] = "Bearer " + api_key
        self.rates, self.llama = rates, llama

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        return urlopen(Request(self.url+path, data=data, headers=self.headers), timeout=240)

    def tokenize(self, prompt):
        obj = Upstream(self.url.removesuffix("/v1"), self.model)
        obj.headers = self.headers
        with obj._request("/tokenize", {"content":prompt,"add_special":False,
                                           "parse_special":True}) as r:
            return json.load(r)["tokens"]

    def metrics(self):
        obj = Upstream(self.url.removesuffix("/v1"), self.model)
        obj.headers = self.headers
        with obj._request("/metrics") as r:
            body = r.read().decode()
        def get(name):
            import re
            return [float(m) for m in re.findall(
                r"^vllm:"+name+r"(?:_total)?(?:\{[^\n]*\})?\s+([\d.eE+\-]+)",
                body, flags=re.M)]
        h,q = get("prefix_cache_hits"),get("prefix_cache_queries")
        return (int(sum(h)),int(sum(q))) if h and q else None

    def generate(self, prompt, max_tokens, slot=None):
        body = dict(model=self.model,prompt=prompt,max_tokens=max_tokens,temperature=0.,
                    stream=True,stream_options={"include_usage":True})
        if self.llama:
            body.update(cache_prompt=True, timings_per_token=True)
            if slot is not None:
                body["id_slot"] = slot
        start = monotonic()
        first = last = None
        fragments, gaps = [], []
        receipt, timings = None, None
        finish = None
        with self._request("/completions", body) as response:
            for b in response:
                if not b.startswith(b"data:"):
                    continue
                stamp = monotonic()
                payload = b[5:].strip()
                if payload == b"[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                receipt = chunk.get("usage") or receipt
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    content = choice.get("text") or choice.get("delta",{}).get("content")
                    if content:
                        fragments.append(content)
                        if first is None:
                            first = stamp
                        if last is not None:
                            gaps.append((stamp-last)*1000)
                        last = stamp
        end = monotonic()
        if receipt is None or finish is None:
            raise RuntimeError("Incomplete SSE stream: missing finish or usage receipt")
        detail = receipt.get("prompt_tokens_details") or {}
        cache = detail.get("cached_tokens")
        source = "usage" if cache is not None else None
        if cache is None and timings and timings.get("cache_n") is not None:
            cache, source = timings["cache_n"], "llama_timings"
        u = dict(prompt_tokens=receipt["prompt_tokens"],completion_tokens=receipt["completion_tokens"],
                 cached_tokens=cache,cache_source=source)
        return dict(text="".join(fragments),usage=u,server_timings=timings,finish_reason=finish,
                    window=(start,end),ttft_ms=None if first is None else (first-start)*1000,
                    first_at=first,chunk_gap_ms=gaps,
                    decode_ms=None if first is None else (last-first)*1000,
                    usd=estimated_cost(u,self.rates))


class LocalUpstreamRuntime:
    """Use an immutable warm-cache file; never write trial state back into it."""
    def __init__(self, upstream, *, cache_path="results/paper3/small-warm.safetensors",
                 snapshot=None, tau=None,max_tokens=1024):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import load_prompt_cache
        from experiments.paper3.exp_b_escalation_mlx import encode, frames, repository_notes
        from kv_reanchor.mlx_backend import MLXVerifierKVState
        self.mx, self.upstream = mx, upstream
        self.tau, self.max_tokens = tau, max_tokens
        self.cache_path = Path(cache_path)
        if snapshot is None:
            snapshot = (Path.home()/".cache/huggingface/hub/models--mlx-community--Qwen3-4B-4bit"
                        /"snapshots/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25")
        self.model, self.tok = load(str(snapshot))
        notes = self.tok.decode(encode(self.tok,repository_notes())[:8168])
        self.prefix,self.tail = frames(self.tok,notes)
        self.prefix_text,self.tail_text = [self.tok.decode(ids,skip_special_tokens=False)
                                           for ids in (self.prefix,self.tail)]
        assert len(self.prefix)==8176
        assert encode(self.tok,self.prefix_text)==self.prefix
        assert encode(self.tok,self.tail_text)==self.tail
        cache, self.metadata = load_prompt_cache(str(self.cache_path),return_metadata=True)
        assert len(cache)==len(MLXVerifierKVState(self.model).cache)
        assert all(c.offset==len(self.prefix) for c in cache)
        from benchmarks.mlx_scale_pilot import id_hash
        assert self.metadata["prefix_sha256"] == id_hash(self.prefix)
        assert self.metadata["revision"] == Path(snapshot).name
        self.lock = asyncio.Lock()

    def prompt(self, task, suffix=""):
        return self.prefix_text + task + suffix + self.tail_text

    def bounded_stub(self, v):
        from experiments.paper3.exp_b_escalation_mlx import encode
        text = "\n[VERIFIED PYTEST TRACEBACK]\n"+v.diagnostics
        end = "\nUse the verified failures to implement the original task.\n"
        ids = encode(self.tok,text)
        while len(encode(self.tok,text+end)) > 300:
            ids = ids[:min(280,len(ids)-1)]
            text = self.tok.decode(ids).rstrip("\ufffd")
        return text+end

    def local(self, task, tau, verifier=None):
        from benchmarks.mlx_scale_pilot import id_hash
        from experiments.paper3.exp_b_escalation_mlx import encode, state_for, decode
        from experiments.paper3.exp_c_closed_loop_mlx import decode_early
        self.mx.clear_cache()
        self.mx.reset_peak_memory()
        start = monotonic()
        s, load_ms = state_for(self.model,self.prefix,self.cache_path,self.metadata)
        task_ids = encode(self.tok,task)
        s.prefill_span("task",task_ids,"spec",pinned=True)
        ckpt = s.checkpoint()
        s.prefill_span("answer",self.tail)
        if tau is not None:
            ids, _, abort = decode_early(s,self.tok,self.max_tokens,tau)
        else:
            ids, _ = decode(s,self.tok,self.max_tokens)
            abort = None
        raw = self.tok.decode(ids,skip_special_tokens=True)
        v = verifier(raw) if verifier is not None and abort is None else None
        if v is not None and not 0 <= v.score <= 1:
            raise ValueError("Verifier score must be in [0, 1]")
        rollback_ms = 0.
        if abort or (v and not v.passed):
            t = monotonic()
            s.rollback_to(ckpt)
            self.mx.synchronize()
            assert s.ids == self.prefix+task_ids
            rollback_ms = (monotonic()-t)*1000
        peak = self.mx.get_peak_memory()/1e9
        del s
        self.mx.clear_cache()
        return dict(text=raw,ids_sha256=id_hash(ids),abort_token_pos=abort,verdict=v,
                    rollback_ms=rollback_ms,cache_load_ms=load_ms,
                    local_peak_gb=peak,window=(start,monotonic()))

    async def run(self, task, *, mode="verifiable", verifier_fn=None, route="local",
                  tau=None, arm="hybrid_escalate",slot=None,raw_replay_log=None):
        import dataclasses
        if mode not in ("verifiable","open_ended"):
            raise ValueError("Unknown routing mode")
        if mode=="verifiable" and verifier_fn is None:
            raise ValueError("verifiable mode requires verifier_fn")
        if route not in ("local","upstream") or arm not in (
                "hybrid_escalate","small_only","large_only","warm_naive"):
            raise ValueError("Unknown routing policy")
        start = monotonic()
        local = up = None
        suffix = ""
        v = None
        if arm!="large_only" and not (mode=="open_ended" and route=="upstream"):
            cutoff = (self.tau if tau is None else tau) if (
                mode=="verifiable" and arm=="hybrid_escalate") else None
            async with self.lock:
                local = await asyncio.to_thread(self.local,task,cutoff,
                                                verifier_fn if mode=="verifiable" else None)
            v = local["verdict"]
        escalate = mode=="verifiable" and local is not None and arm!="small_only" and (
            v is None or not v.passed)
        if escalate and v is not None:
            if arm=="warm_naive":
                suffix = ("\nPrevious 4B attempt and raw pytest output:\n"+local["text"]
                          +"\n\n$ pytest -q --tb=short test_solution.py\n"+(v.raw_log if raw_replay_log is None else raw_replay_log)
                          +"\nCorrect the implementation.\n")
            elif v.score>=.5:
                suffix = self.bounded_stub(v)
        if local is None or escalate:
            prompt = self.prompt(task,suffix)
            payload = prompt
            if getattr(self.upstream,"llama",False) is True:
                # Preserve the exact segmentation of the saved MLX control.
                from experiments.paper3.exp_b_escalation_mlx import encode
                from benchmarks.mlx_scale_pilot import id_hash
                payload = self.prefix+encode(self.tok,task)+encode(self.tok,suffix)+self.tail
            up = await asyncio.to_thread(self.upstream.generate,payload,self.max_tokens,slot)
            if isinstance(payload,list):
                assert up["usage"]["prompt_tokens"] == len(payload)
                up["prompt_ids_sha256"] = id_hash(payload)
            up["prompt_sha256"] = sha256(prompt.encode()).hexdigest()
            text = up["text"]
            v = await asyncio.to_thread(verifier_fn,text) if mode=="verifiable" else None
        else:
            text = local["text"]
        if local and local["verdict"]:
            local["verdict"] = dataclasses.asdict(local["verdict"])
        return dict(text=text, verdict=dataclasses.asdict(v) if v else None,
                    local=local,upstream=up,escalated=escalate,wall_s=monotonic()-start)
