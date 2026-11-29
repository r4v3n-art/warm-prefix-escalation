"""Wall-clock integration, with equal attribution during overlapping requests."""
from bisect import bisect_right
from math import isfinite
from threading import Event, Thread
from time import monotonic
import json
from urllib.request import urlopen


class Sampler:
    def __init__(self, read, interval=.1):
        self.read, self.interval = read, interval
        self.samples = []
        self.errors = 0
        self.done = Event()

    def __enter__(self):
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        t = monotonic()
        while not self.done.is_set():
            try:
                v = self.read()
                if v:
                    self.samples.append((monotonic(), v))
            except (OSError, ValueError, RuntimeError):
                self.errors += 1
            t = max(t + self.interval, monotonic())
            self.done.wait(max(0., t - monotonic()))

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()


def gpu_reader(url):
    def read():
        with urlopen(url, timeout=1) as response:
            data = json.load(response)
        if data.get("sample_age_s", 0) > .6:
            return None
        return data
    return read


def integrate(samples, windows, field, max_gap=.65):
    """Integrate one device once, share each interval equally among active calls.
    Null if the measured quantity isn't available over >=95% of a call window.
    Device energy is gross, including resident memory/display/idle power.
    """
    valid = [(t, float(v[field])) for t, v in sorted(samples)
             if v.get(field) is not None and isfinite(float(v[field]))]
    ts = [t for t, _ in valid]
    edges = sorted(set(ts + [t for w in windows for t in w]))
    totals = [0.] * len(windows)
    coverage = [0.] * len(windows)
    active_seconds = [0.] * len(windows)
    for a, b in zip(edges, edges[1:]):
        mid = (a+b)/2
        active = [i for i,(s,e) in enumerate(windows) if s <= mid < e]
        if not active:
            continue
        for i in active:
            active_seconds[i] += (b-a)/len(active)
        k = bisect_right(ts, mid)
        if not ts:
            continue
        if k in (0,len(ts)):
            t, v = valid[0 if k == 0 else -1]
            if max(abs(a-t), abs(b-t)) > max_gap/2:
                continue
        else:
            t0, v0 = valid[k-1]
            t1, v1 = valid[k]
            if t1-t0 > max_gap:
                continue
            v = v0+(v1-v0)*(mid-t0)/(t1-t0)
        for i in active:
            totals[i] += v*(b-a)/len(active)
            coverage[i] += b-a
    return [(val if e>s and cov/(e-s) >= .95 else None, sec)
            for val,sec,cov,(s,e) in zip(totals,active_seconds,coverage,windows)]


def estimated_cost(usage, rates=(1., .1, 3.)):
    p,c,o = [usage.get(k) for k in ("prompt_tokens","cached_tokens","completion_tokens")]
    if p is None or c is None or o is None:
        return None
    if not 0 <= c <= p or o < 0:
        raise ValueError("Invalid upstream usage receipt")
    return ((p-c)*rates[0] + c*rates[1] + o*rates[2])/1e6


class MacPower:
    """Read the combined package reading; never prompt for a password."""
    def __enter__(self):
        import subprocess
        import re
        self.watts = None
        self.proc = None
        if __import__("os").uname().sysname != "Darwin":
            return self
        try:
            self.proc = subprocess.Popen(
                ["/usr/bin/sudo","-n","/usr/bin/powermetrics","--samplers",
                 "gpu_power,cpu_power","-i","100"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return self

        def read():
            for line in self.proc.stdout:
                m = re.search(r"Combined Power.*?:\s*([0-9.]+)\s*(mW|W)\b", line)
                if m:
                    self.watts = (monotonic(), float(m[1])/(1000 if m[2]=="mW" else 1))
        self.thread = Thread(target=read,daemon=True)
        self.thread.start()
        return self

    def read(self):
        return self.watts[1] if self.watts and monotonic()-self.watts[0] < .6 else None

    def __exit__(self, *_):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except (OSError, PermissionError):
                pass
            except __import__("subprocess").TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
