import numpy as np
from experiments.paper3.exp_a_scoring import auroc, fit_probe, folds, sliding, operating_point

def test_windows():
    assert sliding([1,3,-1,1],2)==0
    assert sliding([2,4],16)==3
    assert sliding([],16) is None

def test_stratification():
    y=np.array([0]*13+[1]*7,dtype=bool)
    seen=[]
    for a,b in folds(y):
        assert not set(a)&set(b)
        assert 0<y[b].sum()<len(b)
        seen.extend(b)
    assert sorted(seen)==list(range(len(y)))

def test_probe_ranking_and_train_invariance():
    x=np.array([[-3,0],[-2,0],[-1,0],[1,0],[2,0],[3,0]],dtype=float)
    y=np.array([0,0,0,1,1,1],dtype=bool)
    a,b=fit_probe(x,np.array([[-2,99],[2,0]],float),y.astype(float),.1)
    a2,_=fit_probe(x,np.array([[200,200]],float),y.astype(float),.1)
    np.testing.assert_array_equal(a,a2)
    assert b[0]<0<b[1] and auroc(y,a)==1
    assert auroc(y,np.zeros(len(y)))==.5
    f,t=operating_point(y,a)
    assert np.sum(~y&(a>=t))==0 and np.sum(y&(a>=f))==3
