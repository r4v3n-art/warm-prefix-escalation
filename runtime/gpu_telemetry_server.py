"""Loopback-only GPU measurements; forward the port over an authenticated tunnel."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import subprocess
from threading import Thread
from time import monotonic, sleep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8001)
    p.add_argument("--gpu",default="0")
    args = p.parse_args()
    last = None

    def gather():
        nonlocal last
        cmd = ["nvidia-smi","-i",args.gpu,"--query-gpu=power.draw,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
        while True:
            t = monotonic()
            try:
                fields = subprocess.check_output(cmd, text=True, timeout=.8).strip().split(",")
                def number(s):
                    try:
                        return float(s)
                    except ValueError:
                        return None
                w, mib, util = map(number, fields)
                last = (monotonic(), dict(watts=w, gb=None if mib is None else mib*2**20/1e9,
                                         utilization_pct=util))
            except (OSError, subprocess.SubprocessError, ValueError):
                last = None
            sleep(max(0., .1 - (monotonic()-t)))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = last
            if self.path != "/gpu":
                self.send_error(404)
                return
            if data is None:
                self.send_error(503)
                return
            body = json.dumps(dict(data[1], sample_age_s=monotonic()-data[0])).encode()
            self.send_response(200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    Thread(target=gather,daemon=True).start()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
