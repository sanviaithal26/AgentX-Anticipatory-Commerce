"""End-to-end request-group CV using official evaluator; parser and model family already developed on dev."""
import random,json
from pathlib import Path
from train_v6 import read,trace,fit
from agent_final import Agent,SafeAgent,ConsensusAgent,BalancedAgent
from evaluate import run,summarise
if __name__=='__main__':
    req=read('dev.jsonl');groups=[trace(r) for r in req];idx=list(range(len(req)));random.Random(72).shuffle(idx);allrows=[]
    for fold in range(5):
        te=idx[fold::5];tr=[i for i in idx if i not in te];model=fit([groups[i] for i in tr])
        class CVAgent(Agent):
            def __init__(self,tools):super().__init__(tools);self.model=model
        rr,_=run(CVAgent,[req[i] for i in te]);allrows+=rr;print('fold',fold,summarise(rr)['score'],flush=True)
    print('CV',json.dumps(summarise(allrows)),flush=True)
    Path('results/cv_results.jsonl').write_text('\n'.join(json.dumps(r) for r in allrows)+'\n')
    results={}
    for name in ['dev','synthetic_check','synthetic_holdout','stress']:
        r=read(name+'.jsonl');results[name]={}
        for cls in (Agent,BalancedAgent,ConsensusAgent,SafeAgent):
            rr,_=run(cls,r);s=summarise(rr);results[name][cls.__name__]=s;print(name,cls.__name__,round(s['score'],2),s['wrong_commits'],flush=True)
    Path('results/comparison.json').write_text(json.dumps(results,indent=2))
