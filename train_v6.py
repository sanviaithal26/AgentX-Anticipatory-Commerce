"""Offline fit and request-level validation; no training data used by inference."""
import json,random,collections
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from agent import extract
from agent_v6 import Retriever,active,features,blocked,predict
from evaluate import Tools
from augment_forecast import generate

def read(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines()]
def trace(r):
    ret=Retriever(Tools());last={};stable=0;groups=[];n=len(r['words']);future=0
    for i in range(1,n+1):
        words=r['words'][:i];f=extract(' '.join(words));stable=stable+1 if f==last else 0;last=f;g=active(words,f)
        if not ret.eligible(g):continue
        h=ret.get(g)
        if not 0<len(h)<=3:continue
        rr=[]
        for j,p in enumerate(h):
            x=features(words,f,g,h,stable,p,j);y=int(p['product_id']==r['target']);e=(n-i)/n*y;rr.append((x,y,e,i))
        groups.append(rr)
    result=[]
    for rr in reversed(groups):
        for x,y,e,i in rr:result.append((x,y,e,future,i))
        for x,y,e,i in rr:
            if not blocked(x):future=max(future,e)
    return result

def fit(groups):
    rows=[r for g in groups for r in g];keys=list(rows[0][0]);X=np.array([[r[0][k] for k in keys] for r in rows]);w=np.array([1/len(g) for g in groups if g for _ in g]);w*=len(rows)/w.sum();heads=[]
    for i in (1,2,3):
        m=GradientBoostingRegressor(n_estimators=100,max_depth=3,min_samples_leaf=12,learning_rate=.07,random_state=21).fit(X,[r[i] for r in rows],sample_weight=w);trees=[]
        for a in m.estimators_.ravel():
            t=a.tree_;trees.append([t.feature.tolist(),t.threshold.round(8).tolist(),t.children_left.tolist(),t.children_right.tolist(),t.value.ravel().round(9).tolist()])
        heads.append({'base':float(m.init_.constant_.ravel()[0]),'rate':m.learning_rate,'trees':trees})
    return {'keys':keys,'heads':heads}

def settings_eval(model,groups,settings):
    preds=[]
    for g in groups:
        by=collections.defaultdict(list)
        for x,y,e,w,i in g:
            p,a,b=predict(model,x);by[i].append((x,y,e,p,a,b))
        steps=[]
        for i,rows in sorted(by.items()):
            total=max(1,sum(z[3] for z in rows));steps.append([(x,y,e,p/total,a,b) for x,y,e,p,a,b in rows])
        preds.append(steps)
    out={}
    for threshold,risk,wait in settings:
        scores=[];wrong=early=multi=miss=0
        for steps in preds:
            s=0
            for rows in steps:
                x,y,e,p,a,b=max(rows,key=lambda z:.6*z[4]-risk*(1-z[3])-wait*.6*z[5]);gain=.6*a-risk*(1-p)-wait*.6*b
                if not blocked(x) and p>=threshold and gain>0:
                    s=.6*e if y else -1;wrong+=1-y;early+=e;multi+=int(x['count']>1);miss+=int((x['sized'] and not x['known_size']) or not x['known_brand'] or not x['known_category']);break
            scores.append(s)
        out[(threshold,risk,wait)]=(sum(scores),wrong,early,multi,miss)
    return out
if __name__=='__main__':
    req=read('dev.jsonl');groups=[trace(r) for r in req];print('rows',sum(map(len,groups)),flush=True)
    settings=[(p,r,w) for p in [.75,.80,.85,.90,.94,.97] for r in [1,1.5] for w in [0,.5,.85]];idx=list(range(len(req)));random.Random(72).shuffle(idx);cv={s:np.zeros(5) for s in settings}
    for fold in range(5):
        te=idx[fold::5];tr=[i for i in idx if i not in te];m=fit([groups[i] for i in tr]);result=settings_eval(m,[groups[i] for i in te],settings)
        for s,a in result.items():cv[s]+=a
        print('fold',fold,flush=True)
    for s,a in sorted(cv.items(),key=lambda kv:kv[1][0],reverse=True)[:12]:print('CV',s,40+a[0]/3,a[1:],flush=True)
    m=fit(groups);Path('v6_model.json').write_text(json.dumps(m,separators=(',',':')));a=settings_eval(m,groups,settings)
    for s,z in sorted(a.items(),key=lambda kv:kv[1][0],reverse=True)[:12]:print('FULL',s,40+z[0]/3,z[1:],flush=True)
    sg=[trace(r) for r in generate(500,613,False)];print('synthetic rows',sum(map(len,sg)),flush=True);ma=fit(groups+sg);Path('v6_aug_model.json').write_text(json.dumps(ma,separators=(',',':')))
    for name,rs in [('dev',req),('stress',read('synthetic_check.jsonl'))]:
        gg=groups if name=='dev' else [trace(r) for r in rs];a=settings_eval(ma,gg,settings)
        for s,z in sorted(a.items(),key=lambda kv:kv[1][0],reverse=True)[:8]:print('AUG',name,s,40+100*z[0]/len(rs),z[1:],flush=True)
