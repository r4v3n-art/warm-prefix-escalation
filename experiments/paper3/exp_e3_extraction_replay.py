"""Counterfactual replay only. Gold answers are used to score, never to route."""
import argparse
from datetime import date, datetime
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

# API schema contracts prescribed by the requests, not extracted from expected values.
SCHEMAS={
 "latest-invoice":{"invoice_id":str,"amount_cents":int,"paid":bool},
 "board-meeting":{"date":str,"room":(str,type(None)),"confirmed":bool},
 "consent-export":{"share":bool,"retention_days":int,"exports":[str]},
 "record-precision":{"serial":str,"units":int,"enabled":bool},
 "shift-change":{"starts":str,"ends":str,"tz":str,"backup":(str,type(None))},
 "shipment-list":{"items":[{"sku":str,"qty":int}],"expedited":bool},
 "eligibility-grid":{"eligible":[str],"count":int},
 "inventory-net":{"available":int,"reserve":int,"needs_reorder":bool},
 "vehicle-log":{"legs":[{"driver":str,"miles":int}],"total":int},
 "camera-rules":{"clips":[str],"rejected":[str]},
 "role-conflicts":{"primary":str,"substitutes":[str],"restricted":[str]},
 "only-latest-signed":{"effective_version":str,"covered":[str],"cap_cents":int},
}


def parse(raw):
    def obj(pairs):
        o={}
        for k,v in pairs:
            if k in o: raise ValueError("duplicate key")
            o[k]=v
        return o
    def bad(x): raise ValueError(x)
    return json.loads(raw,object_pairs_hook=obj,parse_constant=bad)


def valid(x,s):
    if isinstance(s,dict):
        return type(x)==dict and set(x)==set(s) and all(valid(x[k],v) for k,v in s.items())
    if isinstance(s,list):
        return type(x)==list and all(valid(v,s[0]) for v in x)
    return type(x) in s if isinstance(s,tuple) else type(x) is s


def evidence(name,source,v):
    """Require literal evidence and safe normalizations, not a full reference solver."""
    def present(w):
        return bool(re.search(r"(?<!\w)"+re.escape(w)+r"(?!\w)",source,re.I))
    def inside(x): return all(present(w) for w in x)
    ints={int(z.replace(",","")) for z in re.findall(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?![\w.])",source)}
    money={int(Decimal(x)*100) for x in re.findall(r"\$(\d+(?:\.\d{1,2})?)",source)}
    if name=="latest-invoice":
        return present(v["invoice_id"]) and v["amount_cents"] in money
    if name=="board-meeting":
        try: iso=date.fromisoformat(v["date"]).isoformat()==v["date"]
        except ValueError: return False
        return iso and present(v["date"]) and (v["room"] is None or present(v["room"]))
    if name=="consent-export":
        return 0<v["retention_days"] and v["retention_days"] in ints and inside(v["exports"])
    if name=="record-precision":
        return bool(re.fullmatch(r"\d{6}",v["serial"])) and present(v["serial"]) and v["units"] in ints
    if name=="shift-change":
        times={datetime.strptime(f"{h}:{m or '00'} {p}".upper(),"%I:%M %p").strftime("%H:%M")
               for h,m,p in re.findall(r"(?<!\w)(\d{1,2})(?::(\d{2}))?\s*([ap]m)\b",source,re.I)
               if 1<=int(h)<=12 and (not m or int(m)<60)}
        return {v["starts"],v["ends"]}<=times and present(v["tz"]) and (v["backup"] is None or present(v["backup"]))
    if name=="shipment-list":
        skus=[x["sku"] for x in v["items"]]
        return skus==sorted(set(skus)) and all(present(x["sku"]) and x["qty"] in ints and x["qty"]>0 for x in v["items"])
    if name=="eligibility-grid":
        x=v["eligible"]
        return x==sorted(set(x)) and inside(x) and v["count"]==len(x)
    if name=="inventory-net":
        return v["available"]>=0 and 0<=v["reserve"] and v["reserve"] in ints
    if name=="vehicle-log":
        return (all(present(x["driver"]) and x["miles"] in ints and x["miles"]>0 for x in v["legs"])
                and v["total"]==sum(x["miles"] for x in v["legs"]))
    if name=="camera-rules":
        a,b=v["clips"],v["rejected"]
        return a==sorted(set(a)) and b==sorted(set(b)) and not (set(a)&set(b)) and inside(a+b)
    if name=="role-conflicts":
        names=[v["primary"],*v["substitutes"],*v["restricted"]]
        return inside(names) and len(names)==len(set(names)) and v["substitutes"]==sorted(v["substitutes"])
    if name=="only-latest-signed":
        return present(v["effective_version"]) and inside(v["covered"]) and v["cap_cents"] in money
    raise KeyError(name)


def route(name,prompt,raw,mode):
    try:
        v=parse(raw)
    except (ValueError,RecursionError):
        return False
    if not valid(v,SCHEMAS[name]):
        return False
    return mode=="schema" or evidence(name,prompt.split("\nSource: ",1)[1],v)


def replay(data):
    by={m["name"]:m["prompt"] for m in data["manifest"] if m["kind"]=="extraction"}
    assert set(by)==set(SCHEMAS)
    out={}
    for c in data["concurrency"]:
        pair={a:{r["task"]:r for r in data["rows"] if r["c"]==c and r["arm"]==a and r["kind"]=="extraction"}
              for a in ("small_only","direct_large")}
        assert all(set(x)==set(by) for x in pair.values())
        out[c]={}
        for mode in ("schema","schema+source"):
            rows=[]
            for n,p in by.items():
                s,l=pair["small_only"][n],pair["direct_large"][n]
                take=route(n,p,s["answer"],mode)
                # The following grade flags do not affect the decision.
                correct,direct=s["grade"]["passed"],l["grade"]["passed"]
                rows.append(dict(task=n,accepted=take,small_correct=correct,direct_correct=direct,
                                 mixed_correct=correct if take else direct,
                                 replaced_correct_direct_with_wrong=take and not correct and direct,
                                 unnecessary_escalation=not take and correct,
                                 direct_usd_if_skipped=l["usd"] if take else 0.,
                                 direct_active_s_if_skipped=l["large_s"] if take else 0.))
            out[c][mode]=rows
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=replay(json.loads(a.artifact.read_text()))
    a.out.write_text(json.dumps(dict(router_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                     source_sha256=sha256(a.artifact.read_bytes()).hexdigest(),
                                     results=result),indent=2)+"\n")
    for c,pols in result.items():
        for mode,rows in pols.items():
            print(c,mode,"accepted",sum(r["accepted"] for r in rows),
                  "false accepts",sum(r["accepted"] and not r["small_correct"] for r in rows),
                  "lost direct correctness",sum(r["replaced_correct_direct_with_wrong"] for r in rows),
                  "unnecessary escalations",sum(r["unnecessary_escalation"] for r in rows),
                  "final correct",sum(r["mixed_correct"] for r in rows))


if __name__=="__main__":
    main()
