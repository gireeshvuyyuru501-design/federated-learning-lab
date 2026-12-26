import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    r=random.Random(148); clients=[]
    for i in range(5):
        clients.append([(r.uniform(-2,2)+i*.45, r.random()) for _ in range(40+10*i)])
    datasets=[[(x,int(u<sigmoid(1.7*x-.7+i*.15))) for x,u in c] for i,c in enumerate(clients)]
    test=[(r.uniform(-3,3),r.random()) for _ in range(180)]; test=[(x,int(u<sigmoid(1.7*x-.4))) for x,u in test]
    w=[0.,0.]; rows=[]; points=[]
    def loss(model): return mean((sigmoid(model[0]*x+model[1])-y)**2 for x,y in test)
    base=loss(w)
    for epoch in range(1,11+s*3):
        local=[]
        for d in datasets:
            m=w[:]
            for _ in range(2):
                err=[sigmoid(m[0]*x+m[1])-y for x,y in d]; m[0]-=.25*mean(e*x for e,(x,y) in zip(err,d)); m[1]-=.25*mean(err)
            local.append((len(d),m))
        w=[sum(n*m[k] for n,m in local)/sum(n for n,m in local) for k in range(2)]
        v=loss(w); rows.append((epoch,round(w[0],4),round(w[1],4),round(v,4)));points.append((f'R{epoch}',base,v))
    assert loss(w)<base
    return result([('Federated clients','5','Different local distributions'),('Rounds',str(len(rows)),'Weighted FedAvg'),('Test Brier score',f(loss(w)),f'Initial {base:.3f}'),('Test accuracy',pct(accuracy([int(sigmoid(w[0]*x+w[1])>=.5) for x,y in test],[y for x,y in test])),'Synthetic held-out split')],('Brier score by round','Initial','Federated'),points,['Round','Slope','Bias','Brier loss'],rows,'From-scratch logistic regression and weighted model averaging; single-process simulation, no Flower server or PyTorch.')
