"""Paper 3A: frozen legacy tasks plus 30 deterministic, stdlib-only tasks."""
from benchmarks.coding_tasks import task
from benchmarks.coding_tasks_v2 import TASKS as LEGACY

NEW=[]
TIERS={t.name:"legacy" for t in LEGACY}

def add(tier,name,sig,rules,ref,*checks):
    assert len(checks)==6
    NEW.append(task(name,sig,rules,ref,[(f"case_{i+1}",c) for i,c in enumerate(checks)],[]))
    TIERS[name]=tier

add("easy","rle","rle(text) -> list[tuple[str,int]]",
    ["Encode consecutive equal characters as (character,count) in order, case sensitive.","Empty input gives []; every Unicode code point is a character."],'''
    def rle(text):
        from itertools import groupby
        return [(x,len(list(g))) for x,g in groupby(text)]
''','assert s.rle("")==[]','assert s.rle("aabaa")==[("a",2),("b",1),("a",2)]','assert s.rle("x")==[("x",1)]',
'assert s.rle("Aa")==[("A",1),("a",1)]','assert s.rle("☀☀☂")==[("☀",2),("☂",1)]','assert s.rle("  \n")==[(" ",2),("\\n",1)]'.replace('  \n','  \\n'))

add("easy","caesar","caesar(text, shift) -> str",
    ["Rotate ASCII letters with wraparound, preserving case.","Leave every other character unchanged; shift is any signed integer."],'''
    def caesar(text,shift):
        def f(c):
            base=65 if 'A'<=c<='Z' else 97 if 'a'<=c<='z' else None
            return c if base is None else chr(base+(ord(c)-base+shift)%26)
        return ''.join(map(f,text))
''','assert s.caesar("azAZ",1)=="baBA"','assert s.caesar("Aa",-1)=="Zz"','assert s.caesar("Aé!1",27)=="Bé!1"',
'assert s.caesar("",7)==""','assert s.caesar("Hello",52)=="Hello"','assert s.caesar("abc",-53)=="zab"')

add("easy","matrix-transpose","transpose(rows) -> list[list]",
    ["Transpose a rectangular list of lists, return fresh lists.","Reject ragged input with ValueError; empty matrix or zero columns returns []."],'''
    def transpose(rows):
        if rows and any(len(r)!=len(rows[0]) for r in rows):
            raise ValueError('ragged')
        return [list(col) for col in zip(*rows)]
''','assert s.transpose([[1,2],[3,4]])==[[1,3],[2,4]]','assert s.transpose([[1,2,3]])==[[1],[2],[3]]',
'assert s.transpose([])==[]','assert s.transpose([[],[]])==[]','with pytest.raises(ValueError): s.transpose([[1],[]])',
'x=[[1],[2]]\ny=s.transpose(x)\ny[0][0]=5\nassert x==[[1],[2]]')

add("easy","balanced-brackets","balanced(text) -> bool",
    ["Recognize correctly nested (), [], {}; ignore all non-bracket characters."],'''
    def balanced(text):
        stack=[]; close={')':'(',']':'[','}':'{'}
        for c in text:
            if c in '([{': stack.append(c)
            if c in close and (not stack or stack.pop()!=close[c]): return False
        return not stack
''','assert s.balanced("") is True','assert s.balanced("{a[()]}") is True','assert s.balanced("([)]") is False',
'assert s.balanced(")") is False','assert s.balanced("(()") is False','assert s.balanced("[]{}()") is True')

add("easy","flatten-list","flatten(xs) -> list",
    ["Flatten nested Python lists in left-to-right order.","Tuples, strings, and None are atomic; do not mutate input."],'''
    def flatten(xs):
        out=[]
        for value in xs:
            if isinstance(value,list): out.extend(flatten(value))
            else: out.append(value)
        return out
''','assert s.flatten([])==[]','assert s.flatten([[1,[],[2]],3])==[1,2,3]','assert s.flatten(["ab"])==["ab"]',
'assert s.flatten([(1,2),None])==[(1,2),None]','assert s.flatten([[],[[]]])==[]','x=[[1],2]\nassert s.flatten(x)==[1,2] and x==[[1],2]')

add("easy","roman-value","roman(text) -> int",
    ["Input is a valid uppercase Roman numeral or empty string.","Use the subtractive rule: subtract a symbol if its immediate successor has greater value. Empty returns 0."],'''
    def roman(text):
        d=dict(I=1,V=5,X=10,L=50,C=100,D=500,M=1000)
        a=[d[c] for c in text]+[0]
        return sum(-x if x<y else x for x,y in zip(a,a[1:]))
''','assert s.roman("")==0','assert s.roman("I")==1','assert s.roman("III")==3','assert s.roman("IV")==4',
'assert s.roman("MCMXCIV")==1994','assert s.roman("XLIX")==49')

add("easy","ascii-slug","slug(text) -> str",
    ["Lowercase ASCII letters, preserve ASCII digits, and replace runs of all other characters by one hyphen.","Trim leading/trailing hyphens; non-ASCII characters are separators, not transliterations."],'''
    def slug(text):
        import re
        return re.sub(r'[^A-Za-z0-9]+','-',text).strip('-').lower()
''','assert s.slug("Hello World!")=="hello-world"','assert s.slug("  X___Y  ")=="x-y"','assert s.slug("")==""',
'assert s.slug("é") == ""','assert s.slug("aéB")=="a-b"','assert s.slug("100---Days")=="100-days"')

add("easy","moving-mean","moving_mean(values, width) -> list[float]",
    ["Return arithmetic means of full consecutive windows in order; no partial windows.",
     "width <= 0 raises ValueError. Width exceeding input length yields []."],'''
    def moving_mean(values,width):
        if width<=0: raise ValueError('width')
        return [sum(values[i:i+width])/width for i in range(len(values)-width+1)]
''','assert s.moving_mean([1,2,3],2)==[1.5,2.5]','assert s.moving_mean([],2)==[]','assert s.moving_mean([1],2)==[]',
'with pytest.raises(ValueError): s.moving_mean([],0)','assert s.moving_mean([1,2],1)==[1.,2.]',
'assert s.moving_mean([-1,1],2)==[0.]')

add("easy","dedup-first","unique(values) -> list",
    ["Keep first occurrences in order using Python equality for hashable values.","Return a fresh list; preserve the actual first object, not a normalized copy."],'''
    def unique(values):
        return list(dict.fromkeys(values))
''','assert s.unique([])==[]','assert s.unique([3,1,3,2,1])==[3,1,2]',
'assert s.unique(["A","a","A"])==["A","a"]','assert s.unique([None,False,None])==[None,False]',
'assert type(s.unique([True,1])[0]) is bool','x=[1,2]\nassert s.unique(x)==x and s.unique(x) is not x')

add("easy","chunk-list","chunks(values, size) -> list[list]",
    ["Chunk in order into fresh lists, retaining the final short chunk.","size <= 0 raises ValueError even when input is empty; do not mutate input."],'''
    def chunks(values,size):
        if size<=0: raise ValueError('size')
        return [list(values[i:i+size]) for i in range(0,len(values),size)]
''','assert s.chunks([],3)==[]','assert s.chunks([1,2,3,4,5],2)==[[1,2],[3,4],[5]]','assert s.chunks([1,2],2)==[[1,2]]',
'assert s.chunks([1],4)==[[1]]','with pytest.raises(ValueError): s.chunks([],0)',
'x=[1,2]\ny=s.chunks(x,1)\ny[0][0]=3\nassert x==[1,2]')

add("easy","count-vowels","vowels(text) -> int",
    ["Count ASCII a,e,i,o,u in either case. Do not count y, accented letters, digits, or punctuation."],'''
    def vowels(text):
        return sum(c in 'AEIOUaeiou' for c in text)
''','assert s.vowels("")==0','assert s.vowels("AEIOU")==5','assert s.vowels("rhythm")==0','assert s.vowels("A-é-I")==2',
'assert s.vowels("quiet")==3','assert s.vowels("aAa") == 3')

add("easy","sum-diagonals","diagonals(matrix) -> int",
    ["Sum the main and anti-diagonals of a square integer matrix; count odd center once.",
     "Empty gives 0; nonsquare shapes raise ValueError."],'''
    def diagonals(matrix):
        n=len(matrix)
        if any(len(r)!=n for r in matrix): raise ValueError('shape')
        return sum(matrix[i][j] for i in range(n) for j in {i,n-1-i})
''','assert s.diagonals([])==0','assert s.diagonals([[2]])==2','assert s.diagonals([[1,2],[3,4]])==10',
'assert s.diagonals([[1,2,3],[4,5,6],[7,8,9]])==25','with pytest.raises(ValueError): s.diagonals([[1,2]])',
'assert s.diagonals([[-1,2,0],[1,-3,1],[0,2,1]])==-3')

add("medium","mini-ini","parse_ini(text) -> dict[str,dict[str,str]]",
    ["Trim lines; ignore blank lines and lines starting # or ;. Sections use [name] with nonempty trimmed names.",
     "Keys use first '=' with both sides trimmed; blank key, malformed section, or key before section raises ValueError.",
     "Merge repeated sections and let later keys win. Values may contain '=' and inline '#' or ';' literally."],'''
    def parse_ini(text):
        out={}; current=None
        for raw in text.splitlines():
            line=raw.strip()
            if not line or line[0] in '#;': continue
            if line.startswith('['):
                if not line.endswith(']') or not line[1:-1].strip(): raise ValueError(line)
                current=out.setdefault(line[1:-1].strip(),{})
            else:
                key,sep,value=line.partition('=')
                if current is None or not sep or not key.strip(): raise ValueError(line)
                current[key.strip()]=value.strip()
        return out
''',r'assert s.parse_ini("[ a ]\nx = y") == {"a":{"x":"y"}}',r'assert s.parse_ini("; ignored\n[box]\n# note\nx=a=b#c;d")=={"box":{"x":"a=b#c;d"}}',
r'assert s.parse_ini("[a]\nx=1\n[a]\ny=\nx=2")=={"a":{"x":"2","y":""}}','with pytest.raises(ValueError): s.parse_ini("x=y")',
'with pytest.raises(ValueError): s.parse_ini("[ ]")',r'with pytest.raises(ValueError): s.parse_ini("[a]\n=x")')

add("medium","star-glob","match(pattern, text) -> bool",
    ["Fully match code points; '*' matches zero or more, '?' matches exactly one including newline.",
     "Backslash escapes the next character literally; dangling backslash anywhere raises ValueError. All other characters are literal."],'''
    def match(pattern,text):
        import re
        parts=[]; i=0
        while i<len(pattern):
            c=pattern[i]; i+=1
            if c=='\\\\':
                if i==len(pattern): raise ValueError('escape')
                parts.append(re.escape(pattern[i])); i+=1
            else: parts.append({'*':'.*','?':'.'}.get(c,re.escape(c)))
        return re.fullmatch(''.join(parts),text,flags=re.S) is not None
''','assert s.match("a*b","ab") and s.match("a*b","axxb")',r'assert s.match("?","\n")',r'assert s.match(r"a\*","a*") and not s.match(r"a\*","ab")',
'assert not s.match("abc","zabc")','assert s.match("[x]","[x]")','with pytest.raises(ValueError): s.match("x"+chr(92),"z")')

add("medium","expression-lex","lex(text) -> list[str]",
    ["Return maximal ASCII decimal integers and ASCII identifiers [A-Za-z_][A-Za-z_0-9]* as strings.",
     "Single token for each + - * / ( ). Ignore whitespace (str.isspace); unknown character raises ValueError."],'''
    def lex(text):
        import re
        out=[]; i=0
        p=re.compile(r'[0-9]+|[A-Za-z_][A-Za-z_0-9]*|[+*/()-]')
        while i<len(text):
            if text[i].isspace(): i+=1; continue
            m=p.match(text,i)
            if not m: raise ValueError(text[i])
            out.append(m.group()); i=m.end()
        return out
''','assert s.lex("a1+12") == ["a1","+","12"]','assert s.lex("012abc")==["012","abc"]',
'assert s.lex("(x-_z)/2*3")==["(","x","-","_z",")","/","2","*","3"]',r'assert s.lex(" \n\t")==[]',
'with pytest.raises(ValueError): s.lex("a$")','with pytest.raises(ValueError): s.lex("é")')

add("medium","sliding-limit","allow(times, limit, window) -> list[bool]",
    ["Times are nondecreasing integers; accept if fewer than limit previous accepted times lie in (time-window,time].",
     "Rejected requests do not count. Nonpositive limit or window and decreasing timestamps raise ValueError."],'''
    def allow(times,limit,window):
        from collections import deque
        if limit<=0 or window<=0: raise ValueError('limits')
        q=deque(); out=[]; prev=None
        for t in times:
            if prev is not None and t<prev: raise ValueError('order')
            prev=t
            while q and q[0]<=t-window: q.popleft()
            ok=len(q)<limit; out.append(ok)
            if ok: q.append(t)
        return out
''','assert s.allow([1,2,3],2,10)==[True,True,False]','assert s.allow([1,1,1],1,2)==[True,False,False]',
'assert s.allow([0,4,5],1,5)==[True,False,True]','assert s.allow([],1,1)==[]',
'with pytest.raises(ValueError): s.allow([1,0],2,1)','with pytest.raises(ValueError): s.allow([],1,0)')

add("medium","prefix-index","class Index(); add(word); remove(word) -> bool; search(prefix) -> list[str]",
    ["Store distinct case-sensitive strings including empty. Add is idempotent.",
     "remove returns whether the word existed. search returns sorted distinct matches with the literal prefix and is not destructive."],'''
    class Index:
        def __init__(self): self.words=set()
        def add(self,word): self.words.add(word)
        def remove(self,word):
            if word not in self.words: return False
            self.words.remove(word)
            return True
        def search(self,prefix): return sorted(w for w in self.words if w.startswith(prefix))
''','i=s.Index()\nassert i.search("")==[]','i=s.Index()\nfor w in ["bob","bor","boa","zz"]: i.add(w)\nassert i.search("bo")==["boa","bob","bor"]',
'i=s.Index()\ni.add("a")\ni.add("a")\nassert i.search("a")==["a"]','i=s.Index()\ni.add("")\ni.add("a")\nassert i.search("")==["","a"]',
'i=s.Index()\ni.add("a")\ni.add("ab")\nassert i.remove("a") is True and i.remove("a") is False and i.search("a")==["ab"]',
'i=s.Index()\ni.add("Ab")\nassert i.search("a")==[] and i.search("A")==["Ab"]')

add("medium","query-pairs","pairs(query) -> list[tuple[str,str]]",
    ["Split on '&', skip empty components, split each remaining component at first '='; missing '=' gives empty value.",
     "Use form decoding: '+' is a space, %HH bytes decode as strict UTF-8. Invalid percent escapes/UTF-8 raise ValueError.",
     "Preserve order, repeated keys, and empty keys."],'''
    def pairs(query):
        import re
        from urllib.parse import unquote_plus
        def decode(v):
            if re.search(r'%(?![0-9A-Fa-f]{2})',v): raise ValueError(v)
            return unquote_plus(v,errors='strict')
        out=[]
        for item in query.split('&'):
            if not item: continue
            k,_,v=item.partition('=')
            out.append((decode(k),decode(v)))
        return out
''','assert s.pairs("a=1&a=2")==[("a","1"),("a","2")]','assert s.pairs("&&a&=")==[("a",""),("","")]',
'assert s.pairs("a+b=%C3%A9%2B")==[("a b","é+")]','assert s.pairs("x=a=b")==[("x","a=b")]',
'with pytest.raises(ValueError): s.pairs("x=%2q")','with pytest.raises(ValueError): s.pairs("x=%FF")')

add("medium","version-increment","bump(version, part) -> str",
    ["Version contains exactly three dot-separated ASCII nonnegative decimal integers, no leading zeros except 0.",
     "part is major/minor/patch; bump chosen field and reset all lower fields to 0. Invalid input raises ValueError."],'''
    def bump(version,part):
        import re
        if not re.fullmatch(r'(0|[1-9][0-9]*)(\\.(0|[1-9][0-9]*)){2}',version) or part not in ('major','minor','patch'):
            raise ValueError('bad version')
        i=('major','minor','patch').index(part); a=list(map(int,version.split('.')))
        a[i]+=1; a[i+1:]=[0]*(2-i)
        return '.'.join(map(str,a))
''','assert s.bump("1.2.3","major")=="2.0.0"','assert s.bump("1.2.3","minor")=="1.3.0"','assert s.bump("0.0.0","patch")=="0.0.1"',
'with pytest.raises(ValueError): s.bump("01.2.3","minor")','with pytest.raises(ValueError): s.bump("1.2.3","build")',
'with pytest.raises(ValueError): s.bump("1.٢.3","patch")')

add("medium","inclusive-coverage","coverage(ranges, low, high) -> int",
    ["Return number of distinct covered integers in inclusive [low,high] from inclusive integer ranges.",
     "Use sorted interval union rather than enumerating points. Reversed bounds or any reversed input range raises ValueError. Do not mutate input."],'''
    def coverage(ranges,low,high):
        if low>high: raise ValueError('bounds')
        clipped=[]
        for a,b in ranges:
            if a>b: raise ValueError('range')
            a=max(a,low); b=min(b,high)
            if a<=b: clipped.append((a,b))
        out=0; end=low-1
        for a,b in sorted(clipped):
            if b>end:
                out+=b-max(a,end+1)+1; end=b
        return out
''','assert s.coverage([(1,4),(4,8)],2,5)==4','assert s.coverage([],0,99)==0','assert s.coverage([(1,2),(4,5)],0,9)==4',
'assert s.coverage([(-10**9,10**9)],0,10**9)==10**9+1','with pytest.raises(ValueError): s.coverage([(2,1)],5,8)',
'with pytest.raises(ValueError): s.coverage([],2,1)')

add("medium","literal-interpolation","render(text, values) -> str",
    ["Scan left to right: '{{' and '}}' emit literal braces. '{name}' inserts values[name] as-is; do not recursively interpolate.",
     "Names must match ASCII [A-Za-z_][A-Za-z_0-9]*. Invalid braces/name raise ValueError; missing names raise KeyError."],'''
    def render(text,values):
        import re
        out=[]; i=0
        while i<len(text):
            c=text[i]
            if text[i:i+2] in ('{{','}}'): out.append(c); i+=2; continue
            if c=='}': raise ValueError('brace')
            if c!='{': out.append(c); i+=1; continue
            e=text.find('}',i+1); k=text[i+1:e]
            if e<0 or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',k): raise ValueError('name')
            out.append(values[k]); i=e+1
        return ''.join(out)
''','assert s.render("Hi {x}",{"x":"world"})=="Hi world"','assert s.render("{{{x}}}",{"x":"2"})=="{2}"',
'assert s.render("{a}",{"a":"{b}"})=="{b}"','with pytest.raises(KeyError): s.render("{unknown}",{})',
'with pytest.raises(ValueError): s.render("{x-y}",{})','with pytest.raises(ValueError): s.render("x}",{})')

add("medium","stable-priority","class Queue(); push(item, priority); pop()",
    ["Return highest integer priority first; ties FIFO. Items may be any type and must never be compared.",
     "pop on empty raises IndexError. Duplicates are independent."],'''
    class Queue:
        def __init__(self): self.data=[]; self.n=0
        def push(self,item,priority):
            from heapq import heappush
            heappush(self.data,(-priority,self.n,item)); self.n+=1
        def pop(self):
            from heapq import heappop
            return heappop(self.data)[2]
''','q=s.Queue()\nwith pytest.raises(IndexError): q.pop()','q=s.Queue()\nq.push("a",0);q.push("b",1)\nassert q.pop()=="b"',
'q=s.Queue()\nq.push("z",0);q.push("a",0)\nassert [q.pop(),q.pop()]==["z","a"]',
'q=s.Queue()\na={};b=[]\nq.push(a,1);q.push(b,1)\nassert q.pop() is a and q.pop() is b',
'q=s.Queue()\nq.push(2,0);q.push(2,0)\nassert [q.pop(),q.pop()]==[2,2]',
'q=s.Queue()\nq.push(1,-9);q.push(2,-2)\nassert [q.pop(),q.pop()]==[2,1]')

add("hard","relative-path-merge","resolve(base, ref) -> str",
    ["Both are path-only ASCII strings; base must be an absolute file path. Reject a nonabsolute base.",
     "An absolute ref replaces base; a relative ref starts at the base directory; empty ref returns normalized base.",
     "Remove dot segments, clamp '..' at root, collapse repeated slashes. Preserve a final slash for ref ending '/' or whose final segment is '.' or '..' (unless result is root). For empty ref preserve a final slash on base.",
     "Do not percent-decode. '?' and '#' are ordinary characters."],'''
    def resolve(base,ref):
        if not base.startswith('/'): raise ValueError('base')
        path=ref if ref.startswith('/') else base.rsplit('/',1)[0]+'/'+ref if ref else base
        tail=path.split('/')[-1]
        directory=not tail or bool(ref and tail in ('.','..'))
        out=[]
        for c in path.split('/'):
            if c in ('','.'): continue
            if c=='..':
                if out: out.pop()
            else: out.append(c)
        return '/'+ '/'.join(out)+('/' if out and directory else '')
''','assert s.resolve("/a/b","c")=="/a/c"','assert s.resolve("/a/b","../")=="/"','assert s.resolve("/a/b","x/.")=="/a/x/"',
'assert s.resolve("/a/b","/../x//a/..")=="/x/"','assert s.resolve("/a/./b","")=="/a/b" and s.resolve("/a/b","%2e?x#y")=="/a/%2e?x#y"',
'with pytest.raises(ValueError): s.resolve("a/b","c")')

add("hard","cron-two-fields","schedule(hours, days) -> list[tuple[int,int]]",
    ["Given hour (0–23) and day (0–6) fields, return sorted distinct (day,hour) pairs.",
     "Each field is a comma-separated set of atoms: ASCII decimal N, inclusive A-B, '*', A-B/K, or '*/K'. Leading zeroes are permitted.",
     "Positive steps start at the lower bound of that range, not at zero. Single N/K, reversed ranges, signed integers, whitespace, empty atoms, and out-of-bounds values raise ValueError."],'''
    def schedule(hours,days):
        import re
        def parse(field,hi):
            out=set()
            for atom in field.split(','):
                m=re.fullmatch(r'(\\*|[0-9]+(?:-[0-9]+)?)(?:/([0-9]+))?',atom)
                if not m: raise ValueError(atom)
                head,k=m.groups(); step=int(k) if k is not None else 1
                if head=='*': a,b=0,hi
                elif '-' in head: a,b=map(int,head.split('-'))
                elif k is None: a,b=int(head),int(head)
                else: raise ValueError(atom)
                if not (0<=a<=b<=hi and step>0): raise ValueError(atom)
                out.update(range(a,b+1,step))
            return sorted(out)
        h=parse(hours,23)
        return [(day,hour) for day in parse(days,6) for hour in h]
''','assert s.schedule("01-5/2,3,00","2,1")==[(d,h) for d in (1,2) for h in (0,1,3,5)]',
'assert s.schedule("*/12","*/3")==[(d,h) for d in (0,3,6) for h in (0,12)]',
'assert s.schedule("23","6")==[(6,23)]','for h in ("24","9-3","*", "2/3"):\n    if h=="*": continue\n    with pytest.raises(ValueError): s.schedule(h,"0")',
'for h in ("a","*/0","2,","0-24/100","٢"," 1","1,+2"):\n    with pytest.raises(ValueError): s.schedule(h,"1")',
'with pytest.raises(ValueError): s.schedule("1","2-7")')

add("hard","lcs-edit-script","edits(a, b) -> list[tuple[str,str]]",
    ["Emit minimal per-character edits using ('=', char), ('-', char) and ('+', char). Matching characters at the current cursors must emit '=' immediately.",
     "Otherwise follow a longest common subsequence of the remaining suffixes. When deletion and insertion preserve equal LCS lengths, prefer deletion.",
     "Append remaining deletions or insertions in sequence order. Inputs are strings; report an empty list for two empty inputs."],'''
    def edits(a,b):
        m,n=len(a),len(b); dp=[[0]*(n+1) for _ in range(m+1)]
        for i in range(m-1,-1,-1):
            for j in range(n-1,-1,-1):
                dp[i][j]=1+dp[i+1][j+1] if a[i]==b[j] else max(dp[i+1][j],dp[i][j+1])
        i=j=0; out=[]
        while i<m or j<n:
            if i<m and j<n and a[i]==b[j]: out.append(('=',a[i])); i+=1; j+=1
            elif i<m and (j==n or dp[i+1][j]>=dp[i][j+1]): out.append(('-',a[i])); i+=1
            else: out.append(('+',b[j])); j+=1
        return out
''','assert s.edits("","")==[]','assert s.edits("ab","ba")==[("-","a"),("=","b"),("+","a")]',
'assert s.edits("aa","a")==[("=","a"),("-","a")]','assert s.edits("aX","bXa")==[("-","a"),("+","b"),("=","X"),("+","a")]',
'assert s.edits("","éa")==[("+","é"),("+","a")]','assert s.edits("abc","zabc")==[("+","z"),("=","a"),("=","b"),("=","c")]')

add("hard","where-ast","accept(row, expr) -> bool",
    ["Evaluate a tuple AST: ('eq'|'lt'|'gt', field, literal), ('isnull',field), ('not',expr), or ('and'|'or',left,right).",
     "Missing or None is SQL NULL. Comparisons with NULL or incompatible types are UNKNOWN, not False; only same-type int/str/bool values compare.",
     "Use SQL three-valued NOT/AND/OR: False AND UNKNOWN is False, True OR UNKNOWN is True; otherwise propagate UNKNOWN as appropriate.",
     "Return True only when expression is TRUE. Unknown op/incorrect arity/non-tuple node raises ValueError anywhere, even on a short-circuit branch."],'''
    def accept(row,expr):
        def visit(e):
            if not isinstance(e,tuple) or not e: raise ValueError('expr')
            op,*args=e
            if op in ('eq','gt','lt') and len(args)==2:
                k,b=args; a=row.get(k)
                if type(a) is not type(b) or type(a) not in (int,str,bool): return None
                return a==b if op=='eq' else a>b if op=='gt' else a<b
            if op=='isnull' and len(args)==1: return row.get(args[0]) is None
            if op=='not' and len(args)==1:
                a=visit(args[0]); return None if a is None else not a
            if op in ('and','or') and len(args)==2:
                a,b=map(visit,args)
                decisive=op=='or'
                if a is decisive or b is decisive: return decisive
                return None if a is None or b is None else not decisive
            raise ValueError('operator')
        return visit(expr) is True
''','assert s.accept({"x":3},("gt","x",2)) is True','assert s.accept({},("not",("eq","x",0))) is False',
'assert s.accept({},("or",("eq","x",1),("isnull","x"))) is True',
'assert s.accept({"y":1},("not",("and",("eq","x",0),("lt","y",0)))) is True',
'assert s.accept({"x":True},("eq","x",1)) is False and s.accept({"x":"a"},("lt","x","b")) is True',
'with pytest.raises(ValueError): s.accept({},("or",("isnull","x"),("not",)))')

add("hard","strict-json-tree","loads(text) -> object",
    ["Parse one strict JSON value with JSON whitespace only. Return Python containers/scalars. Accept JSON ints/floats but reject NaN/Infinity and finite-number syntax that overflows to infinity.",
     "Reject duplicate keys at every nesting level, including equivalent escaped spellings. Malformed input or trailing content raises ValueError.",
     "Reject any decoded string (key or value) containing an unpaired UTF-16 surrogate; valid pairs decode to one code point. Standard library allowed."],'''
    def loads(text):
        import json,math
        def pairs(items):
            out={}
            for k,v in items:
                if k in out: raise ValueError('duplicate')
                out[k]=v
            return out
        def reject(v): raise ValueError(v)
        def check(v):
            if isinstance(v,str) and any(0xd800<=ord(c)<=0xdfff for c in v):
                raise ValueError('surrogate')
            if isinstance(v,float) and not math.isfinite(v): raise ValueError('float')
            if isinstance(v,list):
                for i in v: check(i)
            if isinstance(v,dict):
                for k,i in v.items(): check(k); check(i)
        v=json.loads(text,object_pairs_hook=pairs,parse_constant=reject); check(v); return v
''','assert s.loads(" [1, -2.5, null, true] ") == [1,-2.5,None,True]',
r'assert s.loads(r"{\"heart\": \"\ud83d\ude00\"}".replace(chr(92)+chr(34),chr(34)))=={"heart":"😀"}',
r'with pytest.raises(ValueError): s.loads(r\'{"x":[{"a":1,"\u0061":2}]}\')'.replace("\\'","'"),
'for x in ("1 2","[1,]","01",chr(160)+"1"):\n    with pytest.raises(ValueError): s.loads(x)',
'for x in ("NaN","[-Infinity]","[1e400]"):\n    with pytest.raises(ValueError): s.loads(x)',
'for x in (chr(34)+chr(92)+"ud800"+chr(34),"{"+chr(34)+chr(92)+"udfff"+chr(34)+":0}"):\n    with pytest.raises(ValueError): s.loads(x)')

add("hard","tiny-pattern","matches(pattern, text) -> bool",
    ["Full match only. Unescaped '.' matches any code point (including newline). '*' and '?' are postfix repetition of one preceding atom (zero-or-more or zero-or-one).",
     "Backslash escapes the next character literally. All other characters including brackets and '^$+' are literal.",
     "Dangling escape, leading quantifier, or consecutive quantifiers raise ValueError before matching, even if text could never match."],'''
    def matches(pattern,text):
        import re
        out=[]; i=0
        while i<len(pattern):
            c=pattern[i]; i+=1
            if c in '*?': raise ValueError('quantifier')
            if c=='\\\\':
                if i==len(pattern): raise ValueError('escape')
                out.append(re.escape(pattern[i])); i+=1
            else: out.append('.' if c=='.' else re.escape(c))
            if i<len(pattern) and pattern[i] in '*?':
                out.append(pattern[i]); i+=1
        return re.fullmatch(''.join(out),text,flags=re.S) is not None
''','assert s.matches("a*b?","") and s.matches("a*b?","aaab")','assert not s.matches("a*b?","abb")',
r'assert s.matches(".","\n")',r'assert s.matches(r"\**","***") and s.matches("[^$+]","[^$+]")',
'assert not s.matches("a","za") and s.matches("","")',
'for p in ("*a","a??","z"+chr(92),"a*?"):\n    with pytest.raises(ValueError): s.matches(p,"")')

add("hard","weighted-path-ties","best(edges, start, target) -> tuple[int,list[str]] or None",
    ["Edges are directed (source,destination,positive_int_weight); repeated edges allowed. Reject any nonpositive weight even if unreachable.",
     "Return cheapest path with ties by fewest edges, then lexicographically smallest entire vertex sequence.",
     "No route returns None. start==target returns (0,[start]) following whole-graph weight validation."],'''
    def best(edges,start,target):
        from heapq import heappop,heappush
        graph={}
        for a,b,w in edges:
            if w<=0: raise ValueError('weight')
            graph.setdefault(a,[]).append((b,w))
        h=[(0,0,(start,))]; done=set()
        while h:
            cost,n,p=heappop(h); end=p[-1]
            if end in done: continue
            if end==target: return cost,list(p)
            done.add(end)
            for b,w in graph.get(end,[]):
                if b not in done: heappush(h,(cost+w,n+1,p+(b,)))
        return None
''','assert s.best([("a","b",3),("a","b",2)],"a","b")== (2,["a","b"])',
'assert s.best([("s","z",2),("s","a",1),("a","z",1)],"s","z")== (2,["s","z"])',
'assert s.best([("s","b",1),("b","k",2),("s","a",2),("a","k",1)],"s","k")== (3,["s","a","k"])',
'assert s.best([("a","b",1)],"b","a") is None','assert s.best([],"a","a")== (0,["a"])',
'with pytest.raises(ValueError): s.best([("x","y",0)],"a","a")')

add("hard","calendar-free-slots","free(busy, low, high, duration) -> list[tuple[int,int]]",
    ["Each calendar contains half-open integer intervals. Return maximal simultaneous free intervals within [low,high) with length >= duration, sorted by start.",
     "Calendars may be unsorted with touching/overlapping intervals; clip to bounds, ignore empty busy intervals, never mutate inputs.",
     "Reject low>high, duration<=0, or any reversed busy interval, even outside search bounds. Empty calendars mean wholly free."],'''
    def free(busy,low,high,duration):
        if low>high or duration<=0: raise ValueError('bounds')
        all_busy=[]
        for person in busy:
            for start,end in person:
                if start>end: raise ValueError('interval')
                a,b=max(low,start),min(high,end)
                if a<b: all_busy.append((a,b))
        pos=low; out=[]
        for a,b in sorted(all_busy):
            if a-pos>=duration: out.append((pos,a))
            pos=max(pos,b)
        if high-pos>=duration: out.append((pos,high))
        return out
''','assert s.free([[(1,4),(6,7)],[(3,5)]],0,9,1)==[(0,1),(5,6),(7,9)]',
'assert s.free([[(0,2),(2,4),(5,5)]],0,6,2)==[(4,6)]',
'assert s.free([[(-3,1),(8,12)]],0,10,4)==[(1,8)]',
'assert s.free([],1,3,2)==[(1,3)] and s.free([],1,1,1)==[]',
'with pytest.raises(ValueError): s.free([[(20,19)]],0,10,1)',
'x=[[(6,9),(1,3)]]\nassert s.free(x,0,10,2)==[(3,6)] and x==[[(6,9),(1,3)]]\nwith pytest.raises(ValueError): s.free([],0,1,0)')

TASKS=(*LEGACY,*NEW)
assert len(TASKS)==len({t.name for t in TASKS})==40


def hidden_task(public_task):
    """Return a separate grading-only task; the public fixture remains unchanged."""
    from dataclasses import replace
    from benchmarks.coding_tasks_p3_hidden import HIDDEN_TESTS

    return replace(public_task, tests=HIDDEN_TESTS[public_task.name], regressions=())
