"""Frozen Python microtasks, public tests, references, and controlled regressions."""
from dataclasses import dataclass
from textwrap import dedent


@dataclass(frozen=True)
class Task:
    name: str
    signature: str
    invariants: tuple
    reference: str
    tests: tuple
    regressions: tuple

    @property
    def suite(self):
        header = "import pytest\nimport solution as s\n"
        return header + "\n".join(
            f"\ndef test_{name}():\n" + "\n".join(f"    {line}" for line in body.splitlines()) + "\n"
            for name, body in self.tests)

    def draft(self, i):
        old, new, name, note = self.regressions[i]
        assert self.reference.count(old) == 1, (self.name, i)
        return self.reference.replace(old, new), "test_" + name, note


def task(name, sig, rules, ref, tests, bugs):
    return Task(name, sig, tuple(rules), dedent(ref).strip()+"\n", tuple(tests), tuple(bugs))


TASKS = (
task("interval-merger", "merge(intervals) -> list[tuple[int, int]]", [
    "Return sorted closed intervals, merging overlaps and a shared endpoint, but not distinct adjacent integers.",
    "Reject any reversed interval with ValueError.", "Do not mutate the input list or its entries.",
    "Input entries may be two-element lists or tuples. Return a fresh list of tuples; empty input returns an empty list."], """
    def merge(intervals):
        out = []
        for a,b in sorted(intervals):
            if a>b: raise ValueError("reversed")
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0],max(b,out[-1][1]))
            else: out.append((a,b))
        return out
""", [
    ("basic","assert s.merge([(6,8),(1,4),(2,5)]) == [(1,5),(6,8)]"),
    ("touch","assert s.merge([(0,2),(2,4)]) == [(0,4)]"),
    ("visible_gap","assert s.merge([(0,2),(3,4)]) == [(0,2),(3,4)]"),
    ("reversed","with pytest.raises(ValueError): s.merge([(5,1)])"),
    ("immutable","x=[[2,3],[0,1]]\nassert s.merge(x)==[(0,1),(2,3)] and x==[[2,3],[0,1]]"),
    ("empty_nested","assert s.merge([])==[] and s.merge([(0,8),(1,2)])==[(0,8)]")], [
    ("a <= out[-1][1]","a < out[-1][1]","touch","Do not require strict interior overlap."),
    ("a <= out[-1][1]","a <= out[-1][1]+1","visible_gap","Do not merge across a gap of one."),
    ("if a>b: raise ValueError(\"reversed\")","if a>b: return []","reversed","Do not silently discard reversed input.")]),
task("lru-ttl", "class Cache(capacity); put(key, value, now, ttl); get(key, now) -> value or None", [
    "Capacity must be positive or the constructor raises ValueError.",
    "Expire at now >= insertion time + ttl; reads do not refresh TTL.",
    "Reads and overwrites make entries most recent; overflow evicts the least recent live entry.",
    "Purge expired entries before put; ttl <= 0 removes that key and stores nothing.",
    "Times are nondecreasing; missing and expired keys return None."], """
    class Cache:
        def __init__(self,capacity):
            if capacity<=0: raise ValueError("capacity")
            self.n=capacity
            self.d={}
        def put(self,key,value,now,ttl):
            self.d={k:v for k,v in self.d.items() if v[1]>now}
            self.d.pop(key,None)
            if ttl<=0: return
            self.d[key]=(value,now+ttl)
            if len(self.d)>self.n: self.d.pop(next(iter(self.d)))
        def get(self,key,now):
            x=self.d.pop(key,None)
            if x is None or x[1]<=now: return None
            self.d[key]=x
            return x[0]
""", [
    ("capacity","with pytest.raises(ValueError): s.Cache(0)"),
    ("expiry","c=s.Cache(2); c.put('a',1,0,2)\nassert c.get('a',1)==1 and c.get('a',2) is None"),
    ("recent_read","c=s.Cache(2); c.put('a',1,0,9); c.put('b',2,0,9); c.get('a',1); c.put('c',3,1,9)\nassert c.get('a',1)==1 and c.get('b',1) is None"),
    ("expired_mru","c=s.Cache(2); c.put('a',1,0,9); c.put('b',2,0,1); c.put('c',3,1,9)\nassert c.get('a',1)==1 and c.get('c',1)==3"),
    ("overwrite","c=s.Cache(2); c.put('a',1,0,9); c.put('b',2,0,9); c.put('a',3,1,9); c.put('c',4,1,9)\nassert c.get('b',1) is None and c.get('a',1)==3"),
    ("zero","c=s.Cache(1); c.put('a',1,0,9); c.put('a',7,1,0)\nassert c.get('a',1) is None and c.get('missing',1) is None")], [
    ("x[1]<=now","x[1]<now","expiry","The deadline itself is expired."),
    ("self.d[key]=x","return x[0]","recent_read","A successful read changes eviction order."),
    ("if v[1]>now","if v[1]>=now","expired_mru","Purge at the deadline before admitting a new entry.")]),
task("minute-parser", "minutes(field: str) -> list[int]", [
    "Parse comma-separated items: integer, inclusive ascending a-b, * for 0–59, or range/* with /positive-step.",
    "Ranges are inclusive and steps start at the lower endpoint.",
    "Return a sorted deduplicated list, allowing whitespace around whole items only.",
    "Invalid, empty or out-of-range items, reversed ranges, and a step on a lone integer raise ValueError."], """
    import re
    def minutes(field):
        out=set()
        for piece in field.split(','):
            m=re.fullmatch(r'(\\*|[0-9]+(?:-[0-9]+)?)(?:/([0-9]+))?',piece.strip())
            if not m: raise ValueError("syntax")
            rng,step=m.groups()
            n=int(step or '1')
            if rng=='*': a,b=0,59
            elif '-' in rng: a,b=map(int,rng.split('-'))
            elif step is None: a=b=int(rng)
            else: raise ValueError("step on single")
            if not 0<=a<=b<=59 or n<1: raise ValueError("bounds")
            out.update(range(a,b+1,n))
        return sorted(out)
""", [
    ("list_set","assert s.minutes(' 8,3,8 ') == [3,8]"),
    ("inclusive","assert s.minutes('2-5') == [2,3,4,5]"),
    ("stepped","assert s.minutes('*/15,3-9/3') == [0,3,6,9,15,30,45]"),
    ("single_step","with pytest.raises(ValueError): s.minutes('6/2')"),
    ("invalid_bounds","for bad in ('70','5-3','*/0'):\n    with pytest.raises(ValueError): s.minutes(bad)"),
    ("invalid_syntax","for bad in ('','3,','1 -2','2//3'):\n    with pytest.raises(ValueError): s.minutes(bad)")], [
    ("range(a,b+1,n)","range(a,b,n)","inclusive","Include the range endpoint when aligned."),
    ("return sorted(out)","return sorted(out,reverse=True)","list_set","Return ascending set order."),
    ("else: raise ValueError(\"step on single\")","else: a=b=int(rng)","single_step","A lone integer must not take a step.")]),
task("topological-order", "topo(graph: dict[str, list[str]]) -> list[str]", [
    "Each key points to its successors; include nodes that appear only as successors.",
    "Among currently ready nodes choose the lexicographically smallest.",
    "Duplicate edges have the same meaning as a single edge; do not mutate the input.",
    "Any cycle including a self-loop raises ValueError; empty graph returns []."], """
    import heapq
    def topo(graph):
        g={k:set(v) for k,v in graph.items()}
        d={k:0 for k in set(g).union(*g.values())}
        for v in g.values():
            for x in v: d[x]+=1
        q=[x for x in d if d[x]==0]; heapq.heapify(q)
        out=[]
        while q:
            x=heapq.heappop(q); out.append(x)
            for y in g.get(x,()):
                d[y]-=1
                if d[y]==0: heapq.heappush(q,y)
        if len(out)!=len(d): raise ValueError("cycle")
        return out
""", [
    ("direction","assert s.topo({'c':[], 'a':['c'],'b':['a']})==['b','a','c']"),
    ("tie","assert s.topo({'b':['c'], 'z':[], 'a':[]})==['a','b','c','z']"),
    ("sink_only","assert s.topo({'a':['b']})==['a','b']"),
    ("duplicate","x={'a':['b','b'],'b':[]}\nassert s.topo(x)==['a','b'] and x=={'a':['b','b'],'b':[]}"),
    ("cycle","with pytest.raises(ValueError): s.topo({'a':['b'],'b':['a'],'c':[]})"),
    ("self_empty","assert s.topo({})==[]\nwith pytest.raises(ValueError): s.topo({'p':['p']})")], [
    ("x=heapq.heappop(q);","x=q.pop();","tie","Do not use LIFO for the ready set."),
    ("set(g).union(*g.values())","set(g)","sink_only","Include nodes absent from keys."),
    ("if len(out)!=len(d): raise ValueError(\"cycle\")","if len(out)!=len(d): return out","cycle","A partial order is not a result when a cycle exists.")]),
task("json-pointer", "lookup(doc, path: str)", [
    "Empty path returns the exact object; nonempty paths start with / or raise ValueError.",
    "Split on / before unescaping ~1 to / and ~0 to ~ (in that order); invalid escapes raise ValueError.",
    "For dicts use the exact key, including empty or numeric strings; missing keys raise KeyError.",
    "Lists require a nonnegative ASCII decimal index without leading zeros except 0; invalid index syntax raises ValueError, out-of-range raises IndexError.",
    "Descent into a scalar raises TypeError; never mutate the document."], """
    import re
    def lookup(doc,path):
        if not path: return doc
        if not path.startswith('/'): raise ValueError("path")
        for segment in path[1:].split('/'):
            if re.search(r'~(?![01])',segment): raise ValueError("escape")
            key=segment.replace('~1','/').replace('~0','~')
            if isinstance(doc,dict): doc=doc[key]
            elif isinstance(doc,list):
                if not re.fullmatch(r'0|[1-9][0-9]*',key): raise ValueError("index")
                doc=doc[int(key)]
            else: raise TypeError("scalar")
        return doc
""", [
    ("root","d={'x':[{'y':5}]}\nassert s.lookup(d,'') is d and s.lookup(d,'/x/0/y')==5 and d=={'x':[{'y':5}]}"),
    ("escape","assert s.lookup({'a/b':{'~1':3}},'/a~1b/~01')==3"),
    ("empty_numeric","assert s.lookup({'':{'01':8}},'//01')==8"),
    ("list_syntax","for p in ('/01','/-1','/١'):\n    with pytest.raises(ValueError): s.lookup([4],p)"),
    ("invalid_paths","for p in ('a','/a~2'):\n    with pytest.raises(ValueError): s.lookup({},p)"),
    ("error_types","with pytest.raises(TypeError): s.lookup({'a':5},'/a/x')\nwith pytest.raises(IndexError): s.lookup([], '/0')\nwith pytest.raises(KeyError): s.lookup({},'/x')")], [
    (".replace('~1','/').replace('~0','~')",".replace('~0','~').replace('~1','/')","escape","Do not reprocess the result of a ~0 escape."),
    ("r'0|[1-9][0-9]*'","r'[0-9]+'","list_syntax","Do not admit leading-zero aliases."),
    ("else: raise TypeError(\"scalar\")","else: raise KeyError(\"scalar\")","error_types","Non-container descent is a type error.")]),
task("token-bucket", "class Bucket(capacity, rate); take(now, amount=1) -> bool", [
    "Capacity must be positive, rate nonnegative; invalid configuration raises ValueError.",
    "Bucket starts full at time 0; nonnegative, monotonically increasing or equal times refill at rate per time unit, capped at capacity.",
    "Treat fractional tokens exactly as ordinary numeric arithmetic; reject amount <= 0 with ValueError.",
    "Insufficient tokens returns False without deduction but still advances refill time; backwards time raises ValueError without mutating state.",
    "Taking exactly the available balance succeeds."], """
    class Bucket:
        def __init__(self,capacity,rate):
            if capacity<=0 or rate<0: raise ValueError("config")
            self.c=self.x=capacity; self.r=rate; self.t=0
        def take(self,now,amount=1):
            if now<self.t or amount<=0: raise ValueError("request")
            self.x=min(self.c,self.x+(now-self.t)*self.r)
            self.t=now
            if amount>self.x: return False
            self.x-=amount
            return True
""", [
    ("exact","b=s.Bucket(2,1)\nassert b.take(0,2) is True and b.take(0) is False"),
    ("capped","b=s.Bucket(2,1); b.take(0,2)\nassert b.take(9,3) is False and b.take(9,2) is True"),
    ("fractional","b=s.Bucket(1,0.25); b.take(0)\nassert b.take(2) is False and b.take(3,0.75) is True"),
    ("backwards","b=s.Bucket(2,1); b.take(2,2)\nwith pytest.raises(ValueError): b.take(1)\nassert b.take(2) is False and b.take(3) is True"),
    ("invalid","for args in ((0,1),(2,-1)):\n    with pytest.raises(ValueError): s.Bucket(*args)\nb=s.Bucket(1,0)\nwith pytest.raises(ValueError): b.take(3,0)\nassert b.take(0) is True"),
    ("zero_rate","b=s.Bucket(2,0); b.take(0,2)\nassert b.take(99) is False")], [
    ("amount>self.x","amount>=self.x","exact","The exact-balance case must succeed."),
    ("min(self.c,self.x+(now-self.t)*self.r)","self.x+(now-self.t)*self.r","capped","Clamp refill to capacity."),
    ("(now-self.t)*self.r","int((now-self.t)*self.r)","fractional","Do not round down intermediate refills.")]),
task("csv-record", "parse_row(line: str, sep: str = ',') -> list[str]", [
    "Parse one record: unquoted fields are verbatim, quoted fields may contain separators, doubled quotes escape a quote.",
    "Empty input returns one empty field; preserve empty first and trailing fields.",
    "Quote in an unquoted field, an unclosed quote, or any text after a closing quote before separator/end raises ValueError.",
    "Separator must be exactly one character other than a double quote, carriage return, or newline; reject any CR/LF in the record."], """
    def parse_row(line,sep=','):
        if len(sep)!=1 or sep in '"\\r\\n' or any(c in line for c in '\\r\\n'):
            raise ValueError("record")
        out=[]; field=''; state=0; i=0
        while i<len(line):
            c=line[i]; i+=1
            if state==1:
                if c=='"':
                    if i<len(line) and line[i]=='"':
                        field+='"'; i+=1
                    else: state=2
                else: field+=c
            elif c==sep:
                out.append(field); field=''; state=0
            elif state==2: raise ValueError("after quote")
            elif c=='"':
                if field: raise ValueError("stray quote")
                state=1
            else: field+=c
        if state==1: raise ValueError("unclosed")
        return out+[field]
""", [
    ("quoted_delim","assert s.parse_row(' a ,\"b,c\",d')==[' a ','b,c','d']"),
    ("escaped","assert s.parse_row('\"a\"\"b\"')==['a\"b']"),
    ("empty","assert s.parse_row('')==[''] and s.parse_row(',x,')==['','x','']"),
    ("bad_quote","for bad in ('a\"b','\"a','\"a\"z'):\n    with pytest.raises(ValueError): s.parse_row(bad)"),
    ("custom","assert s.parse_row('a;\",;\"',';')==['a',',;']"),
    ("invalid_record","for sep in ('','::','\"','\\n'):\n    with pytest.raises(ValueError): s.parse_row('a',sep)\nwith pytest.raises(ValueError): s.parse_row('a\\nb')")], [
    ("out+[field]","out+([field] if field else [])","empty","Do not drop the final empty field."),
    ("field+='\"'; i+=1","field+=\"'\"; i+=1","escaped","A doubled quote represents one literal double quote."),
    ("elif state==2: raise ValueError(\"after quote\")","elif state==2: field+=c","bad_quote","Do not accept trailing text after a close quote.")]),
task("semver-order", "compare(a: str, b: str) -> int (-1, 0, or 1)", [
    "Compare exactly three dot-separated nonnegative ASCII integer core fields with no leading zeros except 0.",
    "Optional -prerelease and +build contain nonempty dot-separated ASCII alphanumeric/hyphen identifiers; numeric prerelease IDs cannot have leading zeros.",
    "Build metadata is validated but ignored for ordering; release ranks above prerelease.",
    "Compare prerelease IDs left to right: numeric numerically and below nonnumeric, nonnumeric by ASCII order; shorter equal prefix ranks lower.",
    "Any malformed input raises ValueError."], """
    import re
    def compare(a,b):
        def parse(x):
            m=re.fullmatch(r'(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?',x)
            if not m: raise ValueError("version")
            core=tuple(map(int,m.groups()[:3]))
            pre=m[4]
            ids=[]
            for p in pre.split('.') if pre else []:
                if p.isdecimal():
                    if len(p)>1 and p[0]=='0': raise ValueError("leading zero")
                    ids.append((0,int(p)))
                else: ids.append((1,p))
            return core,pre is None,ids
        x,y=parse(a),parse(b)
        return (x>y)-(x<y)
""", [
    ("core","assert s.compare('1.10.0','1.2.9')==1 and s.compare('0.0.1','0.0.2')==-1"),
    ("build","assert s.compare('1.0.0+one.01','1.0.0+two')==0"),
    ("release","assert s.compare('1.0.0','1.0.0-rc.1')==1"),
    ("numeric","assert s.compare('1.0.0-rc.2','1.0.0-rc.10')==-1 and s.compare('1.0.0-1','1.0.0-a')==-1"),
    ("lex","assert s.compare('1.0.0-A','1.0.0-a')==-1 and s.compare('1.0.0-a','1.0.0-a.0')==-1"),
    ("invalid","for bad in ('01.0.0','1.0','1.0.0-01','1.0.0+','1.0.0-a..b','1.0.0+é'):\n    with pytest.raises(ValueError): s.compare(bad,'1.0.0')")], [
    ("return core,pre is None,ids","return core,pre is not None,ids","release","Pre-release sorts before the matching release."),
    ("(0,int(p))","(0,p)","numeric","Do not compare numeric identifiers lexicographically."),
    ("return core,pre is None,ids","return core,pre is None,ids,m[5] or ''","build","Ignore build metadata for precedence.")]),
task("text-patch", "apply_edits(text: str, edits: list[tuple[int,int,str]]) -> str", [
    "Each edit is a half-open Unicode character range in the original text and replacement string.",
    "Allow unsorted input, process by ascending start and end, and preserve input order for inserts at the same offset.",
    "Reject overlapping ranges, including insertion strictly inside a deletion; adjacent edits and boundary inserts are valid.",
    "Out-of-range or reversed coordinates raise ValueError. Do not mutate edits."], """
    def apply_edits(text,edits):
        out=[]; p=0
        for a,b,r in sorted(edits,key=lambda e:(e[0],e[1])):
            if not 0<=a<=b<=len(text) or a<p: raise ValueError("range")
            out.extend((text[p:a],r)); p=b
        out.append(text[p:])
        return ''.join(out)
""", [
    ("original","assert s.apply_edits('abcdef',[(1,2,'XXX'),(4,5,'!')])=='aXXXcd!f'"),
    ("unsorted","e=[(4,5,'!'),(1,2,'XXX')]\nassert s.apply_edits('abcdef',e)=='aXXXcd!f' and e==[(4,5,'!'),(1,2,'XXX')]"),
    ("insert_order","assert s.apply_edits('ab',[(1,2,'X'),(1,1,'z'),(1,1,'a'),(2,2,'!')])=='azaX!'"),
    ("overlap","for e in ([(0,3,''),(1,1,'x')],[(0,3,'x'),(2,4,'y')]):\n    with pytest.raises(ValueError): s.apply_edits('abcd',e)"),
    ("bounds","for a,b in ((-1,0),(2,1),(0,8)):\n    with pytest.raises(ValueError): s.apply_edits('a',[(a,b,'!')])"),
    ("unicode_adjacent","assert s.apply_edits('é🙂a',[(0,1,'e'),(1,2,'?')])=='e?a' and s.apply_edits('x',[])=='x'")], [
    ("sorted(edits,key=lambda e:(e[0],e[1]))","edits","unsorted","Edit coordinates may arrive out of order."),
    ("lambda e:(e[0],e[1])","lambda e:(e[0],e[1],e[2])","insert_order","Keep input order at identical insertion points."),
    (" or a<p"," and a<p","overlap","Reject interior insertions and overlapping ranges.")]),
task("rpn-evaluator", "evaluate(tokens: list[str]) -> int", [
    "Accept signed ASCII decimal integers (optional + or -) and binary operators +, -, *, //.",
    "Each operator uses the earlier stack value as left operand; // uses floor division, not truncation.",
    "Raise ZeroDivisionError on division by zero and ValueError on unknown tokens or stack underflow.",
    "Exactly one result must remain; empty/excess operands raise ValueError. Never mutate input."], """
    import operator,re
    def evaluate(tokens):
        ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'//':operator.floordiv}
        stack=[]
        for t in tokens:
            if t in ops:
                if len(stack)<2: raise ValueError("underflow")
                b,a=stack.pop(),stack.pop()
                stack.append(ops[t](a,b))
            elif re.fullmatch(r'[+-]?[0-9]+',t): stack.append(int(t))
            else: raise ValueError("token")
        if len(stack)!=1: raise ValueError("arity")
        return stack[0]
""", [
    ("basic","x=['+5','2','3','*','+']\nassert s.evaluate(x)==11 and x==['+5','2','3','*','+']"),
    ("floor","assert s.evaluate(['-7','3','//'])==-3"),
    ("order","assert s.evaluate(['9','2','-'])==7"),
    ("zero","with pytest.raises(ZeroDivisionError): s.evaluate(['2','0','//'])"),
    ("arity","for x in ([],['1','2'],['+'],['1','*']):\n    with pytest.raises(ValueError): s.evaluate(x)"),
    ("invalid","for x in ('١',' 1','3.0','/','--2','1_000'):\n    with pytest.raises(ValueError): s.evaluate([x])")], [
    ("operator.floordiv","lambda a,b:int(a/b)","floor","Use mathematical floor for negative quotients."),
    ("ops[t](a,b)","ops[t](b,a)","order","The first popped operand is the right operand."),
    ("if len(stack)!=1:","if not stack:","arity","Reject excess stack operands.")]),
)

FINAL = "\nWrite a complete standalone solution in exactly one Python fenced code block. Use only the Python standard library.\n"

def spec(task, lossy=False):
    rules = task.invariants[:-2] if lossy else task.invariants
    return (f"Implement the following Python API in solution.py: {task.signature}\n"
            + "\n".join(f"- {rule}" for rule in rules) + FINAL)
