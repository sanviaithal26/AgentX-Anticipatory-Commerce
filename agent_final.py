"""AgentX final: catalogue-constrained speculative inference and selective commitment.
Default Agent maximizes the public benchmark among tested configurations. BalancedAgent
and SafeAgent offer explicit risk alternatives; the chosen class must be fixed before testing.
Only standard-library inference, counted search, no request-ID lookup or gold data access.
"""
import json
from pathlib import Path
from agent_v6 import SpeculativeAgent,FastAgent,active,features,blocked,predict,extract

class Agent(FastAgent):
    """Highest observed public score; sensitive to distribution shift."""

class ConsensusAgent(SpeculativeAgent):
    DEV_MIN=.98;AUG_MIN=.94;RISK=1.;WAIT=0.
    def __init__(self,tools):
        super().__init__(tools);self.aug=json.loads(Path(__file__).with_name('v6_aug_model.json').read_text(encoding='utf8'))
    def observe(self,word):
        self.words.append(word);f=extract(' '.join(self.words));self.stable=self.stable+1 if f==self.last_filters else 0;self.last_filters=f;out={'filters':f}
        if self.committed:return out
        self.provisional=None;self.posterior=[]
        g=active(self.words,f)
        if not self.retriever.eligible(g):return out
        hits=self.retriever.get(g)
        if not 0<len(hits)<=3:return out
        scored=[]
        for rank,row in enumerate(hits):
            x=features(self.words,f,g,hits,self.stable,row,rank);d=predict(self.model,x);a=predict(self.aug,x)
            scored.append((min(d[0],a[0]),min(d[1],a[1]),max(d[2],a[2]),d[0],a[0],row,x))
        total=max(1,sum(z[0] for z in scored));scored=[(p/total,e,w,d,a,row,x) for p,e,w,d,a,row,x in scored]
        p,e,w,d,a,row,x=max(scored,key=lambda z:.6*z[1]-self.RISK*(1-z[0])-self.WAIT*.6*z[2]);gain=.6*e-self.RISK*(1-p)-self.WAIT*.6*w
        self.provisional=row['product_id'];self.posterior=[(z[5]['product_id'],z[0]) for z in scored];out['confidence']=p
        if not blocked(x) and d>=self.DEV_MIN and a>=self.AUG_MIN and gain>0:self.committed=self.provisional;out['commit']=self.committed
        return out

class SafeAgent(ConsensusAgent):
    DEV_MIN=.90;AUG_MIN=.99;RISK=.75

class BalancedAgent(SpeculativeAgent):
    """Mixture of public and augmented distributions, trading some score for safety."""
    THRESHOLD=.85;RISK=1.;WAIT=.5;ALPHA=.85
    def __init__(self,tools):
        super().__init__(tools);self.aug=json.loads(Path(__file__).with_name('v6_aug_model.json').read_text(encoding='utf8'))
    def observe(self,word):
        self.words.append(word);f=extract(' '.join(self.words));self.stable=self.stable+1 if f==self.last_filters else 0;self.last_filters=f;out={'filters':f}
        if self.committed:return out
        self.provisional=None;self.posterior=[];g=active(self.words,f)
        if not self.retriever.eligible(g):return out
        hits=self.retriever.get(g)
        if not 0<len(hits)<=3:return out
        scored=[]
        for rank,row in enumerate(hits):
            x=features(self.words,f,g,hits,self.stable,row,rank);d=predict(self.model,x);a=predict(self.aug,x);p,e,w=[(1-self.ALPHA)*u+self.ALPHA*v for u,v in zip(d,a)];scored.append((p,e,w,row,x))
        total=max(1,sum(z[0] for z in scored));scored=[(p/total,e,w,row,x) for p,e,w,row,x in scored]
        p,e,w,row,x=max(scored,key=lambda z:.6*z[1]-self.RISK*(1-z[0])-self.WAIT*.6*z[2]);gain=.6*e-self.RISK*(1-p)-self.WAIT*.6*w
        self.provisional=row['product_id'];self.posterior=[(z[3]['product_id'],z[0]) for z in scored];out['confidence']=p
        if not blocked(x) and p>=self.THRESHOLD and gain>0:self.committed=self.provisional;out['commit']=self.committed
        return out

class FittedWaitAgent(SpeculativeAgent):
    MODEL_FILE='v6_policy_model.json';THRESHOLD=.85;RISK=1.;WAIT=.5
