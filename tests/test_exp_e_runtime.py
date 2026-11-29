import asyncio
from io import BytesIO
import json
from types import SimpleNamespace
from unittest import TestCase

from runtime.escalator import LocalUpstreamRuntime, Upstream, Verification
from runtime.telemetry import estimated_cost, integrate


class RuntimeTests(TestCase):
    def test_usage_and_stream(self):
        u = Upstream("http://localhost/v1", "test")
        chunks = [
            dict(choices=[dict(text="def ")]),
            dict(choices=[dict(text="foo",finish_reason="stop")]),
            dict(choices=[],usage=dict(prompt_tokens=8300,completion_tokens=2,
                                       prompt_tokens_details=dict(cached_tokens=8176))),
        ]
        def response(path,body):
            self.assertEqual(path,"/completions")
            self.assertTrue(body["stream_options"]["include_usage"])
            return BytesIO(b"".join(b"data: "+json.dumps(x).encode()+b"\n\n" for x in chunks)
                           +b"data: [DONE]\n\n")
        u._request = response
        r = u.generate("prefix task",10)
        self.assertEqual(r["text"],"def foo")
        self.assertEqual(r["usage"]["cached_tokens"],8176)
        self.assertAlmostEqual(r["usd"],(.1*8176+124+6)/1e6)
        self.assertEqual(len(r["chunk_gap_ms"]),1)
        self.assertIsNone(estimated_cost(dict(prompt_tokens=20,completion_tokens=1,cached_tokens=None)))

    def test_shared_device_not_double_counted(self):
        samples = [(i/10,dict(watts=20,gb=3)) for i in range(31)]
        for energy,duration in integrate(samples,[(0,2),(1,3)],"watts"):
            self.assertAlmostEqual(energy,30.)
            self.assertAlmostEqual(duration,1.5)
        self.assertEqual(integrate([],[(0,2)],"watts"),[(None,2.)])

    def test_route_only_verified_diagnostics_on_partial(self):
        async def exercise():
            for score in (.4,.5,1.):
                rt=object.__new__(LocalUpstreamRuntime)
                rt.lock=asyncio.Lock()
                rt.tau,rt.max_tokens = 1,1024
                rt.prefix_text,rt.tail_text = "static","END"
                rt.bounded_stub=lambda v: v.diagnostics
                rt.local=lambda task,tau,v: dict(text="RAW",verdict=v("RAW"))
                rt.upstream=SimpleNamespace(generate=lambda prompt,*_:dict(text=prompt))
                def verify(text):
                    return Verification(score,score==1.,"STUB","RAW_LOG")
                out=await rt.run("TASK",verifier_fn=verify)
                self.assertEqual(out["text"], {1.:"RAW",.4:"staticTASKEND",.5:"staticTASKSTUBEND"}[score])
        asyncio.run(exercise())
