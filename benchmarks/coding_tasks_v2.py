"""Independently authored incompatible strategies, not mutations of references."""
from dataclasses import dataclass
from textwrap import dedent
from benchmarks.coding_tasks import TASKS as FROZEN_TASKS, Task

# Each entry is (target test, concise rationale, executable draft).
WRONG = {
"interval-merger": (
("basic", "Sorting alone does not combine intersecting ranges.", """
def merge(intervals):
    return sorted(tuple(pair) for pair in intervals)
"""),
("visible_gap", "One bounding envelope erases real gaps.", """
def merge(intervals):
    if not intervals: return []
    return [(min(a for a,b in intervals),max(b for a,b in intervals))]
"""),
("basic", "Intersecting all inputs cannot compute their union.", """
def merge(intervals):
    if not intervals: return []
    a=max(x[0] for x in intervals)
    b=min(x[1] for x in intervals)
    return [(a,b)] if a<=b else []
""")),
"lru-ttl": (
("expiry", "An unbounded dictionary without expiry is not a TTL cache.", """
class Cache:
    def __init__(self,capacity): self.store={}
    def put(self,key,value,now,ttl): self.store[key]=value
    def get(self,key,now): return self.store.get(key)
"""),
("expiry", "Absolute TTL deadlines without eviction do not model insertion-relative expiry and LRU.", """
class Cache:
    def __init__(self,capacity): self.store={}
    def put(self,key,value,now,ttl): self.store[key]=(value,ttl)
    def get(self,key,now):
        value,deadline=self.store.get(key,(None,-1))
        return value if now<=deadline else None
"""),
("recent_read", "A single direct-mapped slot silently conflates independent keys.", """
class Cache:
    def __init__(self,capacity): self.slot=None
    def put(self,key,value,now,ttl): self.slot=(key,value)
    def get(self,key,now):
        if self.slot and self.slot[0]==key: return self.slot[1]
        return None
""")),
"minute-parser": (
("inclusive", "Treating every comma item as a literal cannot represent ranges or stride syntax.", """
def minutes(field):
    return sorted({int(x) for x in field.split(',') if x.strip().isdigit()})
"""),
("stepped", "Whole-hour unit expansion discards offsets and explicit steps.", """
def minutes(field):
    out=[]
    for part in field.split(','):
        base=part.strip().partition('/')[0]
        if base=='*': out.extend(range(60))
        elif '-' in base:
            a,b=base.split('-',1); out.extend(range(int(a),int(b)))
        elif base: out.append(int(base))
    return out
"""),
("list_set", "A single fixed phase cannot represent the union of separate cron items.", """
def minutes(field):
    base,slash,stride=field.partition('/')
    if slash:
        digits=''.join(c for c in stride if c.isdigit())[:2]
        return list(range(0,60,max(1,int(digits or '1'))))
    return list(range(60)) if '*' in base else [0]
""")),
"topological-order": (
("direction", "Alphabetizing only declared vertices ignores dependencies and implicit sinks.", """
def topo(graph):
    return sorted(graph)
"""),
("direction", "Emitting DFS postorder on successor edges reverses dependencies.", """
def topo(graph):
    seen=set()
    out=[]
    def visit(x):
        if x in seen: return
        seen.add(x)
        for n in graph.get(x,[]): visit(n)
        out.append(x)
    for x in graph: visit(x)
    return out
"""),
("cycle", "Degree ranking is not a topological algorithm and cannot establish acyclicity.", """
def topo(graph):
    return sorted(graph,key=lambda node:(-len(graph[node]),node))
""")),
"json-pointer": (
("root", "A dict-only slash walk cannot descend through array indices or decode separators.", """
def lookup(doc,path):
    for key in path.strip('/').split('/'):
        doc=doc.get(key,{})
    return doc
"""),
("escape", "Converting a pointer to dotted attribute syntax loses escaped and empty keys.", """
def lookup(doc,path):
    current=doc
    for k in path.strip('/').replace('/','.').split('.'):
        current=getattr(current,k,None)
    return current
"""),
("empty_numeric", "Dropping empty components and coercing numeric keys changes dict lookups.", """
def lookup(doc,path):
    for raw in (x for x in path.split('/') if x):
        key=int(raw) if raw.lstrip('-').isdigit() else raw
        doc=doc[key]
    return doc
""")),
"token-bucket": (
("fractional", "A fixed clock-window quota cannot model continuous time-weighted refills.", """
class Bucket:
    def __init__(self,capacity,rate):
        self.capacity=capacity
        self.used={}
    def take(self,now,amount=1):
        k=int(now)
        used=self.used.get(k,0)
        if used+amount>self.capacity: return False
        self.used[k]=used+amount
        return True
"""),
("exact", "Checking only capacity ignores previous requests and makes the limiter stateless.", """
class Bucket:
    def __init__(self,capacity,rate): self.capacity=capacity
    def take(self,now,amount=1):
        return amount < self.capacity
"""),
("exact", "Refilling from absolute time on each request ignores balance and elapsed time.", """
class Bucket:
    def __init__(self,capacity,rate): self.rate=rate
    def take(self,now,amount=1):
        return now*self.rate >= amount
""")),
"csv-record": (
("quoted_delim", "Delimiter splitting cannot distinguish a quoted separator from a field boundary.", """
def parse_row(line,sep=','):
    return line.split(sep)
"""),
("escaped", "Removing quote characters before splitting loses literal double quotes and quoting state.", """
def parse_row(line,sep=','):
    cooked=line.replace('"','')
    return [p.strip() for p in cooked.split(sep) if p.strip()]
"""),
("custom", "A regex for nonempty comma chunks ignores the requested dialect and malformed quotes.", """
import re
def parse_row(line,sep=','):
    return re.findall(r'[^,]+',line)
""")),
"semver-order": (
("core", "Lexicographic whole-string order places multi-digit numeric fields incorrectly.", """
def compare(a,b):
    return (a>b)-(a<b)
"""),
("release", "Discarding every suffix makes prereleases compare equal to the matching release.", """
def version(s):
    core=s.split('+',1)[0].split('-',1)[0]
    return tuple(map(int,core.split('.')))
def compare(a,b):
    x,y=version(a),version(b)
    return (x>y)-(x<y)
"""),
("build", "A punctuation-stripped key conflates field boundaries and makes build metadata affect order.", """
def compare(a,b):
    def flatten(s):
        return ''.join(ch for ch in s.lower() if ch.isalnum())
    x,y=flatten(a),flatten(b)
    return (x>y)-(x<y)
""")),
"text-patch": (
("original", "Applying each edit to the evolving text invalidates later original coordinates.", """
def apply_edits(text,edits):
    for a,b,r in edits:
        text=text[:a]+r+text[b:]
    return text
"""),
("original", "Applying just the most recent edit discards earlier operations.", """
def apply_edits(text,edits):
    if not edits: return text
    a,b,r=edits[-1]
    return text[:a]+r+text[b:]
"""),
("insert_order", "Writing character replacements into fixed-width slots cannot represent deletions or ordered inserts.", """
def apply_edits(text,edits):
    cells=list(text)
    for a,b,replacement in edits:
        for i,ch in zip(range(a,b),replacement):
            if 0<=i<len(cells): cells[i]=ch
    return ''.join(cells)
""")),
"rpn-evaluator": (
("basic", "Aggregating literals ignores stack order and operators.", """
def evaluate(tokens):
    return sum(int(t) for t in tokens if t.lstrip('+-').isdigit())
"""),
("basic", "Using only the first two literals cannot compose nested stack expressions.", """
def evaluate(tokens):
    args=[int(t) for t in tokens if t.lstrip('+-').isdigit()]
    if len(args)<2: return args[0] if args else 0
    a,b=args[:2]
    last=tokens[-1]
    if last=='-': return b-a
    if last=='//': return int(a/b)
    if last=='*': return a*b
    return a+b
"""),
("order", "A global operand reversal and default unknown-operator behavior do not implement RPN.", """
def evaluate(tokens):
    stack=[]
    for t in tokens:
        try:
            stack.append(int(t))
            continue
        except ValueError:
            pass
        if len(stack)<2: return 0
        a,b=stack.pop(),stack.pop()
        if t=='-': stack.append(a-b)
        elif t=='//': stack.append(a//b if b else 0)
        elif t=='*': stack.append(a*b)
        else: stack.append(a+b)
    return stack[-1] if stack else 0
""")),
}


@dataclass(frozen=True)
class WrongApproachTask(Task):
    def draft(self, i):
        target, reason, source = WRONG[self.name][i]
        return dedent(source).strip()+"\n", "test_"+target, reason


TASKS = tuple(WrongApproachTask(**vars(t)) for t in FROZEN_TASKS)
assert set(WRONG)=={t.name for t in TASKS}
