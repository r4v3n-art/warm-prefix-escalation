"""E2 v2 post-hoc holdout cases. Never add these to public task prompts or feedback."""

_CASES = {}


def _add(task, cases):
    bodies = tuple(case.strip() for case in cases.strip().splitlines() if case.strip())
    if task in _CASES or len(set(bodies)) != 10 or len(bodies) != 10:
        raise ValueError(f"{task}: expected ten distinct held-out cases")
    _CASES[task] = tuple((f"hidden_{i:02d}", body) for i, body in enumerate(bodies, 1))


_add("interval-merger", r'''
assert s.merge([(-8,-4),(-6,-1),(0,0)]) == [(-8,-1),(0,0)]
assert s.merge([(7,9),(0,2),(2,5),(5,8)]) == [(0,9)]
assert s.merge([(4,4),(4,4),(4,4)]) == [(4,4)]
assert s.merge([(3,5),(3,10),(3,4),(9,11)]) == [(3,11)]
assert s.merge([(10,12),(0,1),(6,8),(3,4)]) == [(0,1),(3,4),(6,8),(10,12)]
assert s.merge([[-6,-2],[-4,1],[3,5]]) == [(-6,1),(3,5)]
pytest.raises(ValueError,s.merge,[(0,20),(7,3),(21,23)])
x=[(9,10)]; y=s.merge(x); assert y == x and y is not x
assert s.merge([(-10**12,0),(0,10**12)]) == [(-10**12,10**12)]
x=[[1,3],[2,8],[7,9]]; assert s.merge(x)==[(1,9)] and x==[[1,3],[2,8],[7,9]]
''')

_add("lru-ttl", r'''
pytest.raises(ValueError,s.Cache,-2)
c=s.Cache(1); c.put('a',1,10,2); c.get('a',11); assert c.get('a',12) is None
c=s.Cache(2); c.put('a',1,0,2); c.put('a',2,1,8); assert c.get('a',8)==2 and c.get('a',9) is None
c=s.Cache(2); c.put('a',1,0,8); c.put('b',2,0,8); c.put('x',3,1,-2); assert [c.get(k,1) for k in 'abx']==[1,2,None]
c=s.Cache(2); c.put('a',1,0,8); c.put('b',2,0,8); c.get('x',0); c.put('c',3,0,8); assert c.get('a',0) is None
c=s.Cache(3); c.put('a',1,0,1); c.put('b',2,0,1); c.put('c',3,0,6); c.put('d',4,1,9); c.put('e',5,2,9); assert [c.get(k,2) for k in 'abcde']==[None,None,3,4,5]
c=s.Cache(1); c.put('a',0,3,2); c.put('b',False,3,2); assert c.get('a',3) is None and c.get('b',3) is False
c=s.Cache(2); k=(1,2); v=[]; c.put(k,v,0,1); assert c.get(k,0) is v
a=s.Cache(1); b=s.Cache(1); a.put('k',1,0,4); b.put('k',2,0,4); assert a.get('k',1)==1 and b.get('k',1)==2
c=s.Cache(2); c.put('a',1,0,9); c.put('b',2,0,9); c.put('b',3,1,-1); c.put('c',4,1,9); assert [c.get(k,1) for k in 'abc']==[1,None,4]
''')

_add("minute-parser", r'''
assert s.minutes('*') == list(range(60))
assert s.minutes('059,000,01') == [0,1,59]
assert s.minutes('55-59/2, 56-58/2') == [55,56,57,58,59]
assert s.minutes('   59-59/7  ,0-0') == [0,59]
assert s.minutes('*/60,12-22/25') == [0,12]
assert s.minutes('0-6/2,1-5/2, 6-9/2  ') == [0,1,2,3,4,5,6,8]
pytest.raises(ValueError,s.minutes,'0,\t,2')
pytest.raises(ValueError,s.minutes,'59-60/40')
pytest.raises(ValueError,s.minutes,'1- 2')
pytest.raises(ValueError,s.minutes,'3,+1')
''')

_add("topological-order", r'''
assert s.topo({'a':['aa'],'b':[],'aa':['aaa']})==['a','aa','aaa','b']
assert s.topo({'z':['C'],'A':[],'a':['B'],'C':[]})==['A','a','B','z','C']
assert s.topo({'q':['x','y','x'],'x':['z'],'y':['z','z']})==['q','x','y','z']
assert s.topo({'c':['b','a'],'b':['a']})==['c','b','a']
assert s.topo({'x':['b'],'a':['b'],'u':[],'c':[]})==['a','c','u','x','b']
pytest.raises(ValueError,s.topo,{'a':['z'],'z':['x'],'x':['a'],'d':['e']})
pytest.raises(ValueError,s.topo,{'z':['z'],'a':['m','n']})
g={'r':['d','b','d'],'a':['r'],'m':[]}; assert s.topo(g)==['a','m','r','b','d'] and g['r']==['d','b','d']
pytest.raises(ValueError,s.topo,{'':['a'],'a':[''],'g':[]})
assert s.topo({'':['a'],'a':['å'],'A':[]})==['','A','a','å']
''')

_add("json-pointer", r'''
x={'a':{'b':[]}}; assert s.lookup(x,'/a/b') is x['a']['b']
assert s.lookup({'/': {'': {'~':4}}},'/~1//~0')==4
assert s.lookup({'~01':9},'/~001')==9
assert s.lookup({'':1},'/')==1
assert s.lookup(list(range(15)),'/12')==12
assert s.lookup({'-1':8,'%2F':9},'/%2F')==9
pytest.raises(ValueError,s.lookup,{'x~':1},'/x~')
pytest.raises(ValueError,s.lookup,[1],'/+0')
pytest.raises(KeyError,s.lookup,{'a':{}},'/a/missing')
pytest.raises(IndexError,s.lookup,[[1]],'/0/1')
''')

_add("token-bucket", r'''
pytest.raises(ValueError,s.Bucket,3,-0.25)
pytest.raises(ValueError,s.Bucket,-0.25,3)
b=s.Bucket(2,0); assert b.take(0,2) is True and b.take(100) is False
b=s.Bucket(2,0.25); assert [b.take(0,2),b.take(1,.5),b.take(2,.5),b.take(2,.25)] == [True,False,True,False]
b=s.Bucket(4,2); assert b.take(800,4) is True and b.take(800,1) is False
b=s.Bucket(3,1); assert b.take(0,4) is False and b.take(0,3) is True
b=s.Bucket(3,1); b.take(5,3); pytest.raises(ValueError,b.take,4,1); assert b.take(6,1) is True and b.take(6,1) is False
b=s.Bucket(2,1); b.take(0,2); pytest.raises(ValueError,b.take,-1); assert b.take(1,2) is False
b=s.Bucket(1,1); pytest.raises(ValueError,b.take,3,-.5); assert b.take(2,1) is True
a=s.Bucket(1,0); b=s.Bucket(1,0); assert a.take(0) is True and a.take(0) is False and b.take(0) is True
''')

_add("csv-record", r'''
assert s.parse_row(',,')==['','','']
assert s.parse_row(',"",')==['','','']
assert s.parse_row('"a""b""", z ') == ['a"b"',' z ']
assert s.parse_row('  ab ;"a;b";;c',';')==['  ab ','a;b','','c']
assert s.parse_row('x💡"d💡e"💡','💡')==['x','d💡e','']
assert s.parse_row('"""",""" """')==['"','" "']
pytest.raises(ValueError,s.parse_row,'a,b','::')
pytest.raises(ValueError,s.parse_row,'a\rb','|')
pytest.raises(ValueError,s.parse_row,'"a" ,b')
pytest.raises(ValueError,s.parse_row,'a,"b""')
''')

_add("semver-order", r'''
assert s.compare('1.0.0-11','1.0.0-2')==1
assert s.compare('1.0.0-999','1.0.0-A')==-1
assert s.compare('1.0.0-A','1.0.0-a')==-1
assert s.compare('1.2.3-alpha.2','1.2.3-alpha.2.0')==-1
assert s.compare('1.0.0-rc.1+001.a','1.0.0-rc.1+z.002')==0
assert s.compare('1.0.0-9x','1.0.0-9')==1
assert s.compare('1.0.0-rc.99','1.0.0')==-1
pytest.raises(ValueError,s.compare,'1.0.0-01.a','1.0.0')
pytest.raises(ValueError,s.compare,'1.0.0+abc..def','1.0.0')
pytest.raises(ValueError,s.compare,'1.0.0-α','1.0.0')
''')

_add("text-patch", r'''
assert s.apply_edits('abcdef',[(5,6,'!'),(0,2,'X'),(2,4,'Y')])=='XYe!'
assert s.apply_edits('αβ😀δ',[(2,3,'§'),(0,1,'')])=='β§δ'
assert s.apply_edits('',[(0,0,'a'),(0,0,'b')])=='ab'
assert s.apply_edits('abc',[(1,2,'Q'),(1,1,'<'),(2,2,'>')])=='a<Q>c'
assert s.apply_edits('abc',[(3,3,'.'),(0,0,'^'),(0,3,'')])=='^.'
assert s.apply_edits('z',[(0,0,'B'),(0,0,'A')])=='BAz'
pytest.raises(ValueError,s.apply_edits,'abcdef',[(0,4,'x'),(2,2,'q')])
pytest.raises(ValueError,s.apply_edits,'abcdef',[(0,4,'x'),(2,5,'q')])
pytest.raises(ValueError,s.apply_edits,'a',[(2,2,'x')])
e=[(2,2,'!'),(0,1,'q')]; assert s.apply_edits('ab',e)=='qb!' and e==[(2,2,'!'),(0,1,'q')]
''')

_add("rpn-evaluator", r'''
assert s.evaluate(['+03','-002','*'])==-6
assert s.evaluate(['-9','4','//'])==-3
assert s.evaluate(['7','-2','//'])==-4
assert s.evaluate(['-9','-4','//'])==2
assert s.evaluate(['2','3','4','*','+','2','-'])==12
assert s.evaluate(['-0'])==0
pytest.raises(ValueError,s.evaluate,['١٢','1','+'])
pytest.raises(ValueError,s.evaluate,['1','2','+','+'])
pytest.raises(ZeroDivisionError,s.evaluate,['9','2','2','-','//'])
t=['10','3','//']; assert s.evaluate(t)==3 and t==['10','3','//']
''')

_add("rle", r'''
assert s.rle("aaaabbbbcccc") == [('a',4),('b',4),('c',4)]
assert s.rle("abababa") == [(c,1) for c in "abababa"]
assert s.rle("a"*101+"b"*17) == [('a',101),('b',17)]
assert s.rle("111221") == [('1',3),('2',2),('1',1)]
assert s.rle("🦉🦉🦉🦊🦉") == [('🦉',3),('🦊',1),('🦉',1)]
assert s.rle('e\u0301\u0301é') == [('e',1),('\u0301',2),('é',1)]
assert s.rle("\x00\x00\x00a\x00") == [('\x00',3),('a',1),('\x00',1)]
assert s.rle("\r\n\r\n") == [(c,1) for c in "\r\n\r\n"]
assert s.rle("xxXXxx") == [('x',2),('X',2),('x',2)]
assert s.rle(" \t\t ") == [(' ',1),('\t',2),(' ',1)]
''')

_add("caesar", r'''
assert s.caesar('xyzXYZ',2)=='zabZAB'
assert s.caesar('AbcXyZ',-2)=='YzaVwX'
assert s.caesar('A Z a z',26*10**9+2)=='C B c b'
assert s.caesar('A Z a z',-26*10**9-2)=='Y X y x'
assert s.caesar('ABCDEFGHIJKLMNOPQRSTUVWXYZ',13)=='NOPQRSTUVWXYZABCDEFGHIJKLM'
assert s.caesar('foo\nBAR\t7',1)=='gpp\nCBS\t7'
assert s.caesar('ñÅKİß١Ω',5)=='ñÅKİß١Ω'
assert s.caesar('üAéz🙂',1)=='üBéa🙂'
assert s.caesar('AaZz[{`~',0)=='AaZz[{`~'
assert s.caesar(s.caesar('Case-sensitive 😺',19),-19)=='Case-sensitive 😺'
''')

_add("matrix-transpose", r'''
assert s.transpose([[0],[False],['x']])==[[0,False,'x']]
assert s.transpose([[1,2],[3,4],[5,6]])==[[1,3,5],[2,4,6]]
assert s.transpose([[None,'a',1],[False,'b',2],[True,'c',3]])==[[None,False,True],['a','b','c'],[1,2,3]]
assert s.transpose([[]])==[]
pytest.raises(ValueError,s.transpose,[[],[0]])
pytest.raises(ValueError,s.transpose,[[1,2],[3,4],[5]])
pytest.raises(ValueError,s.transpose,[[1],[2,3],[4]])
a=object(); b=object(); r=s.transpose([[a,b]]); assert r[0][0] is a and r[1][0] is b
x=[[1,2]]; y=s.transpose(x); y[1].append(3); assert x==[[1,2]] and y[0]==[1]
x=[[3,2,1],[0,-1,-2]]; y=s.transpose(s.transpose(x)); assert y==x and y is not x and y[1] is not x[1]
''')

_add("balanced-brackets", r'''
assert s.balanced("alphabet 😀") is True
assert s.balanced("prefix (({[]}{[]})) suffix") is True
assert s.balanced("([]\n{})[\t()]") is True
assert s.balanced("{{[[((x))]]}}") is True
assert s.balanced("[(]){}") is False
assert s.balanced("())(") is False
assert s.balanced("{[}]") is False
assert s.balanced("[]}{()") is False
assert s.balanced("start { middle ( end }") is False
assert s.balanced("[«[hello]»]"*12+"[") is False
''')

_add("flatten-list", r'''
assert s.flatten([1,[2],[[[3]]],4])==[1,2,3,4]
assert s.flatten([[],[],[],[[]],[[],0]])==[0]
assert s.flatten([True,[None,False,[0]]])==[True,None,False,0]
assert s.flatten([[''],['x',('y',)],[b'abc']])==['','x',('y',),b'abc']
a=('a',[3]); assert s.flatten([[a]])[0] is a
a={'x':[]}; y=s.flatten([[a]]); assert y[0] is a
child=[1,[2]]; x=[child,child]; assert s.flatten(x)==[1,2,1,2] and x[0] is x[1] is child
a=[]; out=s.flatten(a); assert out==[] and out is not a
x=[1,2,3]; y=s.flatten(x); y.append(4); assert x==[1,2,3]
x=['☀',[[[]]],[[[('é',),['猫']]]]]; assert s.flatten(x)==['☀',('é',),'猫']
''')

_add("roman-value", r'''
assert s.roman('II')==2
assert s.roman('IX')==9
assert s.roman('XIX')==19
assert s.roman('XL')==40
assert s.roman('XCIX')==99
assert s.roman('CDXLIV')==444
assert s.roman('CMXCIX')==999
assert s.roman('MMDCCLXXVI')==2776
assert s.roman('MMMCMXCIX')==3999
assert s.roman('MDCLXVI')==1666
''')

_add("ascii-slug", r'''
assert s.slug('aé🦉_-\tb')=='a-b'
assert s.slug('KİＡÁﬁ')==''
assert s.slug('v١2')=='v-2'
assert s.slug('ßZΩ')=='z'
assert s.slug('x\x00\nY')=='x-y'
assert s.slug(' already-normal-02 ')=='already-normal-02'
assert s.slug('..42..0..')=='42-0'
assert s.slug('ABCxyz0123456789')=='abcxyz0123456789'
assert s.slug('\tSevERAL___Spaces\r\nHERE\n')=='several-spaces-here'
assert s.slug('_- \t!?|')==''
''')

_add("moving-mean", r'''
assert s.moving_mean([3,4,5,6],4)==[4.5]
assert s.moving_mean([1,2,3,4,5],3)==[2.,3.,4.]
assert s.moving_mean([4,-2,7,1],2)==[1.,2.5,4.]
assert s.moving_mean([0.5,1.25,-0.25],2)==[.875,.5]
assert s.moving_mean([8,7,6,5],17)==[]
assert s.moving_mean([0]*20,7)==[0.]*14
assert s.moving_mean([-1],1)==[-1.]
pytest.raises(ValueError,s.moving_mean,[1,2,3],0)
pytest.raises(ValueError,s.moving_mean,[],-5)
x=[10,20,30]; assert s.moving_mean(x,2)==[15.,25.] and x==[10,20,30]
''')

_add("dedup-first", r'''
assert s.unique(['z','m','a','m','x','z'])==['z','m','a','x']
assert s.unique([(1,2),(2,1),(1,2)])==[(1,2),(2,1)]
assert s.unique(['1',1,'1',1])==['1',1]
x=s.unique([1.0,1,True]); assert len(x)==1 and type(x[0]) is float
x=s.unique([0,False,0.0,None]); assert len(x)==2 and type(x[0]) is int and x[1] is None
x=s.unique([False,0]); assert len(x)==1 and x[0] is False
a=frozenset({1,2}); b=frozenset({2,1}); assert s.unique([a,b])[0] is a
assert s.unique(['é','e\u0301','é'])==['é','e\u0301']
x=['b','b','a']; y=s.unique(x); y[0]='q'; assert x==['b','b','a']
assert s.unique(list(range(200))+list(range(199,-1,-1)))==list(range(200))
''')

_add("chunk-list", r'''
assert s.chunks([1,2,3],1)==[[1],[2],[3]]
assert s.chunks([0,1,2,3],4)==[[0,1,2,3]]
assert s.chunks(list(range(9)),4)==[[0,1,2,3],[4,5,6,7],[8]]
assert s.chunks([None,'x',False,(),0],3)==[[None,'x',False],[(),0]]
assert s.chunks([],200)==[]
pytest.raises(ValueError,s.chunks,[],-1)
pytest.raises(ValueError,s.chunks,[1,2,3],0)
x=[1,2]; y=s.chunks(x,30); y[0].clear(); assert x==[1,2]
a={}; b=[]; r=s.chunks([a,b],3); assert r[0][0] is a and r[0][1] is b
r=s.chunks([0,0,0,0],2); r[0][0]=4; assert r==[[4,0],[0,0]] and r[0] is not r[1]
''')

_add("count-vowels", r'''
assert s.vowels('aeiouAEIOU')==10
assert s.vowels('ÅÉÎÖÜáéíóú')==0
assert s.vowels('yYāÅ aA')==2
assert s.vowels('\tA\nE\rI\x00O U')==5
assert s.vowels('🤖🦉01_!?')==0
assert s.vowels('alphabet')==3
assert s.vowels('e\u0301é')==1
assert s.vowels('AEIOU'*100+'Y'*100)==500
assert s.vowels('Under the MOON')==5
assert s.vowels('aaaaaBBBBIIII')==9
''')

_add("sum-diagonals", r'''
assert s.diagonals([[-7]])==-7
assert s.diagonals([[0,0],[0,0]])==0
assert s.diagonals([[9,3],[2,0]])==14
assert s.diagonals([[1,0,8],[0,10,0],[9,0,2]])==30
assert s.diagonals([[1,0,0,4],[0,2,5,0],[0,6,3,0],[7,0,0,8]])==36
assert s.diagonals([[10**12,10**12],[-10**12,10**12]])==2*10**12
assert s.diagonals([[1 if i==j or i+j==4 else 100 for j in range(5)] for i in range(5)])==9
x=[[1,3],[2,-1]]; assert s.diagonals(x)==5 and x==[[1,3],[2,-1]]
pytest.raises(ValueError,s.diagonals,[[]])
pytest.raises(ValueError,s.diagonals,[[1,2],[3]])
''')

_add("mini-ini", r'''
assert s.parse_ini(' \n # ignore\r\n ; also\n')=={}
assert s.parse_ini('[alpha]\n[beta]')=={'alpha':{},'beta':{}}
assert s.parse_ini('[a]\n[ A ]\nX = Y')=={'a':{},'A':{'X':'Y'}}
assert s.parse_ini('#x\n [first]\r\n  x = \t#text ;tail \r\n')=={'first':{'x':'#text ;tail'}}
assert s.parse_ini('[a]\nx=1\n[b]\nx=2\n[a]\nz=3')=={'a':{'x':'1','z':'3'},'b':{'x':'2'}}
assert s.parse_ini('[box]\nfoo bar  =  =v')=={'box':{'foo bar':'=v'}}
assert s.parse_ini('[utf]\n猫=⛄\n猫=雪')=={'utf':{'猫':'雪'}}
pytest.raises(ValueError,s.parse_ini,'[good]\nmissing separator')
pytest.raises(ValueError,s.parse_ini,'[a] # trailing comment')
pytest.raises(ValueError,s.parse_ini,'[a]\n[bad')
''')

_add("star-glob", r'''
assert s.match('*','')
assert s.match('a**?b','a\nb')
assert not s.match('a**?b','ab')
assert s.match(r'\?\*','?*')
assert s.match(r'\\','\x5c')
assert s.match(r'\a','a')
assert s.match('a.b+$','a.b+$') and not s.match('a.b+$','axbxx')
assert s.match('☀?*','☀猫\n') and not s.match('☀?','☀')
assert not s.match('abc','abc\n')
pytest.raises(ValueError,s.match,'*'+chr(92),'anything')
''')

_add("expression-lex", r'''
assert s.lex('42__x0-007')==['42','__x0','-','007']
assert s.lex('AB_cd99Ef +4')==['AB_cd99Ef','+','4']
assert s.lex('x\r\n\v\t\u00a0y')==['x','y']
assert s.lex(' x//y ** 299')==['x','/','/','y','*','*','299']
assert s.lex('((0))')==['(','(','0',')',')']
assert s.lex('_  _0  _00')==['_','_0','_00']
pytest.raises(ValueError,s.lex,'123.45')
pytest.raises(ValueError,s.lex,'0xFF\x00')
pytest.raises(ValueError,s.lex,'foo١')
pytest.raises(ValueError,s.lex,'name🙃')
''')

_add("sliding-limit", r'''
assert s.allow([-9,-9,-8,-7],1,2)==[True,False,False,True]
assert s.allow([0,1,2,3,4,5],2,3)==[True,True,False,True,True,False]
assert s.allow([1,2,100,100,100],2,7)==[True,True,True,True,False]
assert s.allow([5,5,6,6,7],1,1)==[True,False,True,False,True]
assert s.allow([0,0,1,2,3],3,2)==[True,True,True,True,True]
assert s.allow([0,9,18,20],1,20)==[True,False,False,True]
assert s.allow([0,1,2,3],99,1)==[True]*4
pytest.raises(ValueError,s.allow,[1],0,7)
pytest.raises(ValueError,s.allow,[1],2,-7)
pytest.raises(ValueError,s.allow,[0,1,1,0],1,2)
''')

_add("prefix-index", r'''
i=s.Index(); i.add('alpha'); i.add('alphabet'); assert i.search('alpha')==['alpha','alphabet']
i=s.Index(); i.add('a*b'); i.add('abc'); assert i.search('a*')==['a*b']
i=s.Index(); i.add('a\x00y'); i.add('ab'); assert i.search('a\x00')==['a\x00y']
i=s.Index(); i.add('ä'); i.add('a\u0308'); assert i.search('a')==['a\u0308'] and i.search('ä')==['ä']
i=s.Index(); i.add(''); i.add('A'); assert i.remove('') is True and i.search('')==['A']
i=s.Index(); i.add('abra'); assert i.remove('ab') is False and i.search('ab')==['abra']
i=s.Index(); i.add('foo'); assert i.remove('foo') is True; i.add('foo'); assert i.search('foo')==['foo']
a=s.Index(); b=s.Index(); a.add('one'); b.add('two'); assert a.search('')==['one'] and b.search('')==['two']
i=s.Index(); i.add('hi'); v=i.search('h'); v.clear(); assert i.search('h')==['hi']
i=s.Index(); [i.add(w) for w in ['猫a','猫A','猫','犬']]; assert i.search('猫')==['猫','猫A','猫a']
''')

_add("query-pairs", r'''
assert s.pairs('&&')==[]
assert s.pairs('x&&x=&=y&==')==[('x',''),('x',''),('','y'),('','=')]
assert s.pairs('a%26b=%3D%26')==[('a&b','=&')]
assert s.pairs('x=%2520&%252B=%2b+')==[('x','%20'),('%2B','+ ')]
assert s.pairs('%F0%9F%90%B1=%E2%98%80')==[('🐱','☀')]
assert s.pairs('x=a;b=c&y=%00')==[('x','a;b=c'),('y','\x00')]
assert s.pairs('+=+&%20=...')==[(' ',' '),(' ','...')]
pytest.raises(ValueError,s.pairs,'x=foo%')
pytest.raises(ValueError,s.pairs,'%G1=x')
pytest.raises(ValueError,s.pairs,'x=%C3')
''')

_add("version-increment", r'''
assert s.bump('9.9.9','patch')=='9.9.10'
assert s.bump('0.9.12','minor')=='0.10.0'
assert s.bump('999999999999.0.1','major')=='1000000000000.0.0'
assert s.bump('0.0.15','major')=='1.0.0'
assert s.bump('0.0.15','minor')=='0.1.0'
pytest.raises(ValueError,s.bump,'1.2','major')
pytest.raises(ValueError,s.bump,'1.2.3.4','patch')
pytest.raises(ValueError,s.bump,'1.2.3\n','patch')
pytest.raises(ValueError,s.bump,'1.-2.0','minor')
pytest.raises(ValueError,s.bump,'1.2.0','Patch')
''')

_add("inclusive-coverage", r'''
assert s.coverage([(3,3),(3,3)],3,3)==1
assert s.coverage([(1,2),(4,9)],3,3)==0
assert s.coverage([(9,12),(-2,5),(5,8)],0,10)==11
assert s.coverage([(-7,-2),(-4,0)],-6,-1)==6
assert s.coverage([(-10**12,-2),(2,10**12)],-10**12,10**12)==2*10**12-2
assert s.coverage([(1,2),(3,4),(4,5),(9,11),(7,8)],1,10)==9
assert s.coverage([(5,10),(6,7),(1,20)],-1,30)==20
assert s.coverage([(0,2),(100,200)],3,99)==0
x=[(7,8),(3,4)]; assert s.coverage(x,2,6)==2 and x==[(7,8),(3,4)]
pytest.raises(ValueError,s.coverage,[(0,1),(20,19)],0,1)
''')

_add("literal-interpolation", r'''
assert s.render('',{'lost':'value'})==''
assert s.render('{{x}}',{})=='{x}'
assert s.render('{{{{}}}}',{})=='{{}}'
assert s.render('{x}{x}{_9}',{'x':'{','_9':'}'})=='{{}'
assert s.render('a\n{X_0}\nβ',{'X_0':'🌿'})=='a\n🌿\nβ'
assert s.render('{a}',{'a':'}}{name}'})=='}}{name}'
pytest.raises(ValueError,s.render,'{}',{'':'v'})
pytest.raises(ValueError,s.render,'{x',{'x':'v'})
pytest.raises(ValueError,s.render,'{ë}',{'ë':'v'})
pytest.raises(KeyError,s.render,'{{ok}}{missing}',{'ok':'v'})
''')

_add("stable-priority", r'''
q=s.Queue(); q.push('lo',1); q.push('hi',9); q.push('mid',3); assert [q.pop(),q.pop(),q.pop()]==['hi','mid','lo']
q=s.Queue(); q.push('old',3); q.push('low',1); assert q.pop()=='old'; q.push('new',3); assert q.pop()=='new' and q.pop()=='low'
q=s.Queue(); q.push('first',0); q.push('urgent',4); q.push('second',0); assert [q.pop(),q.pop(),q.pop()]==['urgent','first','second']
q=s.Queue(); a=object(); b=object(); q.push(a,4); q.push(b,4); assert q.pop() is a and q.pop() is b
q=s.Queue(); q.push(None,0); q.push('next',-1); assert q.pop() is None and q.pop()=='next'
q=s.Queue(); q.push('same',5); q.push('same',-5); q.push('other',0); assert [q.pop(),q.pop(),q.pop()]==['same','other','same']
q=s.Queue(); q.push('tiny',-10**20); q.push('huge',10**20); assert q.pop()=='huge' and q.pop()=='tiny'
a=s.Queue(); b=s.Queue(); a.push('a',1); b.push('b',2); assert a.pop()=='a' and b.pop()=='b'
q=s.Queue(); q.push('x',0); assert q.pop()=='x'; pytest.raises(IndexError,q.pop); q.push('y',0); assert q.pop()=='y'
q=s.Queue(); [q.push(i,i%3) for i in range(12)]; assert [q.pop() for _ in range(12)]==[2,5,8,11,1,4,7,10,0,3,6,9]
''')

_add("relative-path-merge", r'''
assert s.resolve('/','a')=='/a'
assert s.resolve('/dir/file','../../../../x')=='/x'
assert s.resolve('/a/b/c','..')=='/a/'
assert s.resolve('/a/b/c','.')=='/a/b/'
assert s.resolve('/a/b','//d//e//')=='/d/e/'
assert s.resolve('/a/../b//','')=='/b/'
assert s.resolve('/a/../b/.','')=='/b'
assert s.resolve('/a/b','x/../#?')=='/a/#?'
assert s.resolve('/a/b','a/%2e%2e/.')=='/a/a/%2e%2e/'
pytest.raises(ValueError,s.resolve,'relative','/absolute')
''')

_add("cron-two-fields", r'''
assert s.schedule('0-23/23','0-6/6')==[(0,0),(0,23),(6,0),(6,23)]
assert s.schedule('20-23/2,21-23/2','5,005,6-6/9')==[(d,h) for d in (5,6) for h in (20,21,22,23)]
assert s.schedule('*/99','*/99')==[(0,0)]
assert s.schedule('1-5/2,3-7/2','2-6/3,0')==[(d,h) for d in (0,2,5) for h in (1,3,5,7)]
assert s.schedule('*','*')==[(d,h) for d in range(7) for h in range(24)]
pytest.raises(ValueError,s.schedule,'1','6/1')
pytest.raises(ValueError,s.schedule,'1-2 /1','0')
pytest.raises(ValueError,s.schedule,'1','0,,2')
pytest.raises(ValueError,s.schedule,'1','-0')
pytest.raises(ValueError,s.schedule,'23-24/3','1')
''')

_add("lcs-edit-script", r'''
assert s.edits('','bc')==[('+','b'),('+','c')]
assert s.edits('cc','')==[('-','c'),('-','c')]
assert s.edits('x','x')==[('=','x')]
assert s.edits('x','y')==[('-','x'),('+','y')]
assert s.edits('aaa','aa')==[('=','a'),('=','a'),('-','a')]
assert s.edits('aa','aaa')==[('=','a'),('=','a'),('+','a')]
assert s.edits('aba','bab')==[('-','a'),('=','b'),('=','a'),('+','b')]
assert s.edits('🐱a','a🐱')==[('-','🐱'),('=','a'),('+','🐱')]
assert s.edits('ABCD','AXCDY')==[('=','A'),('-','B'),('+','X'),('=','C'),('=','D'),('+','Y')]
assert s.edits('cccX','Xccc')==[('+','X'),('=','c'),('=','c'),('=','c'),('-','X')]
''')

_add("where-ast", r'''
assert s.accept({'x':None},('eq','x',None)) is False
assert s.accept({'x':False},('lt','x',True)) is True
assert s.accept({'x':False},('isnull','x')) is False
assert s.accept({'x':9},('not',('not',('eq','x',9)))) is True
assert s.accept({'x':9},('not',('or',('eq','x',1),('eq','y',2)))) is False
assert s.accept({'x':9},('and',('eq','x',9),('eq','y',2))) is False
assert s.accept({'x':9},('not',('or',('eq','x','9'),('eq','x',0)))) is False
pytest.raises(ValueError,s.accept,{},('and',('eq','x',1),('unknown','x')))
pytest.raises(ValueError,s.accept,{},('or',('isnull','x'),['isnull','y']))
pytest.raises(ValueError,s.accept,{},('not',()))
''')

_add("strict-json-tree", r'''
assert s.loads('\r\n\t {"x": {"a": 2}, "a": 3, "y": [{"a": 4}]} \t')=={'x':{'a':2},'a':3,'y':[{'a':4}]}
assert s.loads('[-0,0.0,1e-400,1e300]')==[0,0.0,0.0,1e300]
assert s.loads(r'"\ud834\udd1e"')=='𝄞'
assert s.loads(r'{"\ud83d\ude3a":"\u2600"}')=={'😺':'☀'}
assert type(s.loads('9007199254740993')) is int and s.loads('9007199254740993')==9007199254740993
pytest.raises(ValueError,s.loads,r'{"a":{"\u0062":1,"b":2}}')
pytest.raises(ValueError,s.loads,r'["ok", {"bad": "\udc00\ud800"}]')
pytest.raises(ValueError,s.loads,r'{"x": {"\ud800": 5}}')
pytest.raises(ValueError,s.loads,'[0,-9e309]')
pytest.raises(ValueError,s.loads,'{"a": TRUE}')
''')

_add("tiny-pattern", r'''
assert s.matches('.*','💬\n\x00')
assert s.matches('a?b?c?','ac') and not s.matches('a?b?c?','aac')
assert s.matches(r'\.?','.') and s.matches(r'\.?','') and not s.matches(r'\.?','x')
assert s.matches(r'\?*','???') and not s.matches(r'\?*','*')
assert s.matches(r'\\*','\x5c'*3)
assert s.matches(r'\z*','zzz')
assert s.matches('[]+^$|','[]+^$|')
pytest.raises(ValueError,s.matches,'?abc','unmatchable')
pytest.raises(ValueError,s.matches,'b**','zzz')
pytest.raises(ValueError,s.matches,'x'+chr(92),'missing')
''')

_add("weighted-path-ties", r'''
assert s.best([('s','b',2),('b','p',1),('p','t',1),('s','a',1),('a','q',2),('q','t',1)],'s','t')==(4,['s','a','q','t'])
assert s.best([('s','x',1),('x','a',1),('x','b',1),('a','t',2),('b','t',2)],'s','t')==(4,['s','x','a','t'])
assert s.best([('s','z',3),('z','t',1),('s','a',1),('a','b',1),('b','t',2)],'s','t')==(4,['s','z','t'])
assert s.best([('s','a',1),('a','s',1),('a','a',1),('a','t',2)],'s','t')==(3,['s','a','t'])
assert s.best([('s','a',9),('s','a',2),('s','a',8),('a','t',2),('s','t',5)],'s','t')==(4,['s','a','t'])
assert s.best([('a','x',10**25),('x','b',1)],'a','b')==(10**25+1,['a','x','b'])
assert s.best([('a','b',1),('b','a',4)],'a','a')==(0,['a'])
assert s.best([('a','b',1),('b','a',2)],'a','c') is None
pytest.raises(ValueError,s.best,[('a','b',2),('x','y',-1)],'a','b')
e=[('a','b',1),('b','c',2)]; assert s.best(e,'a','c')==(3,['a','b','c']) and e==[('a','b',1),('b','c',2)]
''')

_add("calendar-free-slots", r'''
assert s.free([[(1,8),(3,4)],[(8,10)],[(2,6)]],0,12,2)==[(10,12)]
assert s.free([[(-5,0),(10,15)],[(5,5)]],0,10,10)==[(0,10)]
assert s.free([[],[]],-3,3,6)==[(-3,3)]
assert s.free([[(0,1),(3,5),(7,9)]],0,11,2)==[(1,3),(5,7),(9,11)]
assert s.free([[(2,4),(6,10)],[(0,2),(10,12)],[(4,6)]],0,12,1)==[]
assert s.free([[(0,1)]],0,1,2)==[]
assert s.free([[(-8,-6),(4,6)]],-10,10,3)==[(-6,4),(6,10)]
pytest.raises(ValueError,s.free,[[(1,2)]],4,3,1)
pytest.raises(ValueError,s.free,[[(0,0)]],0,1,-1)
x=[[(8,9),(3,4),(1,2)],[]]; assert s.free(x,0,10,2)==[(4,8)] and x==[[(8,9),(3,4),(1,2)],[]]
''')

# Expose an immutable mapping so the held-out fixtures cannot be edited accidentally.
from types import MappingProxyType

HIDDEN_TESTS = MappingProxyType(_CASES)
