"""Risk-aware streaming agent. Runtime uses only prefix and counted search results."""
import json, math, re
from pathlib import Path
from agent import EarlyAgent, extract, SIZED, NUMBER_WORDS, CORRECTION, MAPS, SIZE_RE

# Open-ended modifier/correction cues, not complete utterance templates.
PENDING = set('no not wait sorry oops actually rather nahi matlab make that change to meant mean and aur oh one more thing under below within max budget than size uk waist extra double by from only in of rs also but'.split())
CLOSURE = re.compile(r'\b(?:please|thanks|thank you|if you|for (?:my|the|a|office)|as a|nothing too|need it|chahiye|milega|dikhao)\b',re.I)
BUDGET_CUE=re.compile(r'\b(?:under|below|within|max|budget|than|up to|at most)\b',re.I)

def ready(f):
    return all(k in f for k in ('category','colour','brand')) and (f['category'] not in SIZED or 'size' in f)

def features(words,f,stable,product):
    text=' '.join(words).lower(); tail=re.findall(r'[\w.]+',text); last=tail[-1].strip('.') if tail else ''
    corr=list(CORRECTION.finditer(text)); close=list(CLOSURE.finditer(text))
    endcorr=corr[-1].end() if corr else 0
    after=text[endcorr:]
    # Count independently visible completion cues; model does not see the future.
    last_attr=0
    for _,(_,pat) in MAPS.items():
        for m in pat.finditer(text):last_attr=max(last_attr,m.end())
    for m in SIZE_RE.finditer(text):last_attr=max(last_attr,m.end())
    if 'max_price' in f:
        for m in BUDGET_CUE.finditer(text):last_attr=max(last_attr,m.end())
    return {'bias':1,'budget_known':int('max_price' in f),'correction_seen':int(bool(corr)),
            'closure_after_correction':int(bool(close and close[-1].start()>=endcorr)),
            'closure_at_end':int(bool(close and close[-1].start()>=last_attr)),
            'stable':min(stable,4)/4,'position':min(len(words),25)/25,
            'after_correction':min(len(after.split()),8)/8 if corr else 0,
            'pending':int(last in PENDING),'last_number':int(last in NUMBER_WORDS or bool(re.fullmatch(r'\d+(?:\.\d+)?',last))),
            'punctuated':int(words[-1].endswith((',', '.', ';'))),
            'terminal_punctuation':int(words[-1].endswith(('.', '?', '!'))),
            'sized_category':int(f['category'] in SIZED),
            'budget_margin':min(1,max(0,(f['max_price']-product['price'])/max(product['price'],1))) if 'max_price' in f else 0,
            'correction_and_stable':int(bool(corr))*min(stable,4)/4,
            'closure_and_stable':int(bool(close and close[-1].start()>=endcorr))*min(stable,4)/4}

def prediction(coef,x,logistic=False):
    z=coef.get('intercept',0)+sum(coef.get(k,0)*v for k,v in x.items())
    if logistic:return 1/(1+math.exp(-max(-40,min(40,z))))
    return max(0,min(1,z))

class RiskAgent(EarlyAgent):
    """One candidate, predicted correctness and expected remaining word share.
    Compare expected incremental reward to finishing without an early commit.
    """
    MODEL=None
    MIN_CONFIDENCE=.992
    RISK_MULTIPLIER=1.0
    def __init__(self,tools):
        super().__init__(tools)
        self.model=self.MODEL or json.loads(Path(__file__).with_name('risk_model.json').read_text())
    def observe(self,word):
        self.words.append(word); text=' '.join(self.words); f=extract(text)
        self.stable=self.stable+1 if f==self.last_filters else 0; self.last_filters=f
        out={'filters':f}
        if self.committed or not ready(f):return out
        # Candidate retrieval only when all identity attributes are present.
        hits=self.lookup(f)
        if len(hits)!=1:return out
        x=features(self.words,f,self.stable,hits[0]);p=prediction(self.model['correct'],x,True); e=prediction(self.model['remaining'],x)
        out['confidence']=p
        gain=.6*p*e-self.RISK_MULTIPLIER*(1-p)
        if not x['pending'] and p>=self.MIN_CONFIDENCE and gain>0:
            self.committed=hits[0]['product_id'];out['commit']=self.committed
        return out

class ConservativeAgent(RiskAgent):
    MIN_CONFIDENCE=.997

class ExploratoryAgent(RiskAgent):
    MIN_CONFIDENCE=.985
