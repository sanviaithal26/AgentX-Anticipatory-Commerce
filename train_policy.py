"""Cross-fitted continuation value: actual future policy outcomes, not oracle reward.
Fit on request-level folds, then refit candidate heads on the complete training corpus.
"""
import json,random,collections
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from train_v6 import read,trace,fit,settings_eval
from agent_v6 import predict,blocked

def fit_wait(groups):
    rows=[r for g in groups for r in g];keys=list(rows[0][0]);X=np.array([[r[0][k] for k in keys] for r in rows]);w=np.array([1/len(g) for g in groups if g for _ in g]);w*=len(rows)/w.sum()
    m=GradientBoostingRegressor(n_estimators=100,max_depth=3,min_samples_leaf=12,learning_rate=.07,random_state=21).fit(X,[r[3] for r in rows],sample_weight=w);trees=[]
    for a in m.estimators_.ravel():
        t=a.tree_;trees.append([t.feature.tolist(),t.threshold.round(8).tolist(),t.children_left.tolist(),t.children_right.tolist(),t.value.ravel().round(9).tolist()])
    return {'base':float(m.init_.constant_.ravel()[0]),'rate':m.learning_rate,'trees':trees}

def relabel(groups,model,threshold=.85,risk=1.,wait=0):
    out=[]
    for g in groups:
        by=collections.defaultdict(list)
        for x,y,e,w,i in g:
            p,a,b=predict(model,x);by[i].append((x,y,e,p,a,b,i))
        future=0;gg=[]
        for i,rows in sorted(by.items(),reverse=True):
            for x,y,e,p,a,b,i in rows:gg.append((x,y,e,future,i))
            tot=max(1,sum(z[3] for z in rows));rows=[(x,y,e,p/tot,a,b,i) for x,y,e,p,a,b,i in rows]
            x,y,e,p,a,b,i=max(rows,key=lambda z:.6*z[4]-risk*(1-z[3])-wait*.6*z[5])
            if not blocked(x) and p>=threshold and .6*a-risk*(1-p)-wait*.6*b>0:future=e if y else -1/.6
        out.append(gg)
    return out

if __name__=='__main__':
    req=read('dev.jsonl');groups=[trace(r) for r in req];idx=list(range(len(groups)));random.Random(72).shuffle(idx)
    # Cross-fitted base policy continuation targets. No future observations at inference.
    targets=[]
    for fold in range(5):
        te=idx[fold::5];tr=[i for i in idx if i not in te];m=fit([groups[i] for i in tr]);targets+=relabel([groups[i] for i in te],m);print('crossfit',fold,flush=True)
    base=json.loads(Path('v6_model.json').read_text());base['heads'][2]=fit_wait(targets);Path('v6_policy_model.json').write_text(json.dumps(base,separators=(',',':')))
    settings=[(p,r,w) for p in [.8,.85,.9,.94,.97] for r in [1,1.5] for w in [.5,1,1.5]]
    for name in ['dev','synthetic_check','stress','synthetic_holdout']:
        g=groups if name=='dev' else [trace(r) for r in read(name+'.jsonl')];a=settings_eval(base,g,settings)
        for s,z in sorted(a.items(),key=lambda kv:kv[1][0],reverse=True)[:8]:print('POLICY',name,s,40+100*z[0]/len(g),z[1:],flush=True)
