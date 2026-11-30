"""Speculative candidate probabilities and reward-based stopping; counted retrieval only."""
import re,json
from pathlib import Path
from agent import EarlyAgent,extract,MAPS,SIZED,SHOES,APPAREL,SIZE_RE,CORRECTION,NUMBER_WORDS,CATMAP,BRANDMAP,SIZES
from agent_v2 import CLOSURE,BUDGET_CUE,PENDING
FIELDS=('category','colour','brand','size');K=25

def token(words):
    t=re.findall(r'[\w.]+',words[-1].lower());return t[-1].strip('.') if t else ''
# Unique lexical completions of a partially observed multiword attribute.
PARTIAL={}
for field,mapping in [('category',CATMAP),('brand',BRANDMAP),('size',SIZES)]:
    for phrase,value in mapping.items():
        bits=phrase.split()
        for i in range(1,len(bits)):
            PARTIAL.setdefault((field,' '.join(bits[:i])),set()).add(value)
PARTIAL={k:next(iter(v)) for k,v in PARTIAL.items() if len(v)==1}

def active(words,f):
    g=f.copy();last=token(words);text=' '.join(words).lower().rstrip(',.!? ')
    if last in NUMBER_WORDS and last not in {'hundred','thousand','sau','hazaar','hazar'}:g.pop('max_price',None)
    for (field,prefix),value in PARTIAL.items():
        if field not in f and (text==prefix or text.endswith(' '+prefix)):
            if field=='size' and f.get('category') not in APPAREL:continue
            # A single generic word such as 'pair', 'school', 'baseball' is weaker evidence.
            if prefix in {'pair','casual','school','baseball','extra'}:continue
            g[field]=value
    return g
def match(p,f):return all(p['price']<=v if k=='max_price' else str(p[k]).lower()==str(v).lower() for k,v in f.items())
class Retriever:
    def __init__(self,tools):self.tools=tools;self.cache=[]
    def get(self,f):
        for q,rows in reversed(self.cache):
            if q==f:return rows
            if len(rows)<K and all(k in f and (f[k]<=v if k=='max_price' else f[k]==v) for k,v in q.items()):return [p for p in rows if match(p,f)]
        rows=self.tools.search('',f,k=K);self.cache.append((f.copy(),rows));return rows
    def eligible(self,f):return sum(k in f for k in FIELDS)>=2 and len(f)>=3

def features(words,f,g,hits,stable,p,rank):
    text=' '.join(words).lower();last=token(words);attr=[]
    for k,(_,pat) in MAPS.items():attr.extend((m.end(),k) for m in pat.finditer(text))
    attr.extend((m.end(),'size') for m in SIZE_RE.finditer(text));attr.sort()
    cs=list(CORRECTION.finditer(text));cl=list(CLOSURE.finditer(text));bc=list(BUDGET_CUE.finditer(text));pos=attr[-1][0] if attr else 0;corr=cs[-1].end() if cs else -1;close=cl[-1].start() if cl else -1;bud=bc[-1].start() if bc else -1;gap=len(text[pos:].split());cat=f.get('category');vals=[r['price'] for r in hits]
    x={'n':len(words),'stable':stable,'known':len(f),'identity':sum(k in f for k in FIELDS),'count':len(hits),'rank':rank,'price_ratio':p['price']/max(1,vals[0]),'price_gap':(vals[1]-vals[0])/max(1,vals[0]) if len(vals)>1 else 0,'budget_ratio':f.get('max_price',0)/max(1,p['price']),'budget_active':int('max_price' in g),'corr_count':len(cs),'corr_gap':len(text[corr:].split()) if cs else -1,'corr_open':int(corr>pos),'close_gap':len(text[close:].split()) if cl else -1,'close_after_attr':int(close>=pos),'close_after_corr':int(close>=corr>=0),'attr_gap':gap,'budget_gap':len(text[bud:].split()) if bc else -1,'budget_open':int(bool(bc) and 'max_price' not in f),'budget_after_attr':int(bud>=pos),'pending':int(last in PENDING),'number':int(last in NUMBER_WORDS or bool(re.fullmatch(r'\d+(?:\.\d+)?',last))),'comma':int(words[-1].endswith(',')),'period':int(words[-1].endswith(('.', '!', '?'))),'comma_count':text.count(','),'period_count':text.count('.'),'sized':int(cat in SIZED),'shoe':int(cat in SHOES),'apparel':int(cat in APPAREL),'terminal_word':int(last in {'please','thanks','you','na','chahiye','milega','it','office','gym','wedding','gift','brother','dad','mom','sister','week','flashy'}),'numeric_size':int(str(f.get('size','')).isdigit()),'after_uk':int(last in {'uk','waist','number'}),'budget_known':int('max_price' in f),'new_identity':int(gap==0),'size_pending':int(last in {'size','extra','double','waist'}),'late_cue':int(bool(re.search(r'\b(?:also|and make sure|oh and|aur|one more thing)\b',text))),'hindi':int(bool(re.search(r'\b(?:mujhe|mere|chahiye|dikhao|bhaiya|kya|tak|hazaar|kaala|safed)\b',text)))}
    for k in FIELDS:x['known_'+k]=int(k in f);x['last_'+k]=int(bool(attr) and attr[-1][1]==k);x['distinct_'+k]=len({r[k] for r in hits})
    # Word-level grammar: structural signals independent of exact query or product IDs.
    tailwords=re.findall(r"[\w.]+",text); prev=tailwords[-2].strip('.') if len(tailwords)>1 else ''
    x.update(speculative=int(any(k not in f for k in FIELDS if k in g)),
        speculative_category=int('category' in g and 'category' not in f),
        speculative_size=int('size' in g and 'size' not in f),
        prev_size_marker=int(prev in {'size','uk','waist','number'}),
        prev_preposition=int(prev in {'by','from','in','only','of'}),
        last_pronoun=int(last in {'i','it','you','me','we'}),
        last_size_val=int(bool(SIZE_RE.fullmatch(last))),
        last_colour_value=int(bool(MAPS['colour'][1].fullmatch(last))),
        last_brand_value=int(bool(MAPS['brand'][1].fullmatch(last))),
        last_category_value=int(bool(MAPS['category'][1].fullmatch(last))),
        brand_mentions=len(list(MAPS['brand'][1].finditer(text))),
        colour_mentions=len(list(MAPS['colour'][1].finditer(text))),
        category_mentions=len(list(MAPS['category'][1].finditer(text))),
        size_markers=len(re.findall(r'\b(?:size|uk|waist|number)\b',text)),
        trailing_number_unit=int(last in {'hundred','thousand','sau','hazaar','hazar','rupees','tak'}),
        trailing_brand_marker=int(last=='brand'),
        before_uk_size=int(cat in SHOES and str(f.get('size','')).isdigit() and bool(SIZE_RE.fullmatch(last))),
        last_incomplete_clause=int(last in {'i','um','uh','oh','and','no','but','also'}),
        identity_after_budget=sum(1 for a,k in attr if a>bud) if bud>=0 else 0,
        first_attr_gap=len(text[:attr[0][0]].split()) if attr else 0,
        attr_span=len(text[attr[0][0]:pos].split()) if attr else 0,
        attr_count=len(attr),
        last_attr_repeated=int(bool(attr) and sum(k==attr[-1][1] for _,k in attr)>1))
    return x

def blocked(x):return x['pending'] or x['corr_open'] or x['budget_open'] or x['size_pending'] or x['last_incomplete_clause']
def tree_value(t,x):
    i=0
    while t[0][i]>=0:i=t[2][i] if x[t[0][i]]<=t[1][i] else t[3][i]
    return t[4][i]
def predict(model,x):
    v=[x[k] for k in model['keys']];return [max(0,min(1,m['base']+m['rate']*sum(tree_value(t,v) for t in m['trees']))) for m in model['heads']]
class SpeculativeAgent(EarlyAgent):
    MODEL_FILE='v6_model.json';THRESHOLD=.9;RISK=1.;WAIT=.5
    def __init__(self,tools):super().__init__(tools);self.model=json.loads(Path(__file__).with_name(self.MODEL_FILE).read_text(encoding='utf8'))
    def start(self,request_id):super().start(request_id);self.retriever=Retriever(self.tools);self.provisional=None;self.posterior=[]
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
            x=features(self.words,f,g,hits,self.stable,row,rank);p,a,b=predict(self.model,x);scored.append((p,a,b,row,x))
        total=max(1,sum(z[0] for z in scored));scored=[(p/total,a,b,row,x) for p,a,b,row,x in scored]
        p,a,b,row,x=max(scored,key=lambda z:.6*z[1]-self.RISK*(1-z[0])-self.WAIT*.6*z[2]);gain=.6*a-self.RISK*(1-p)-self.WAIT*.6*b
        self.provisional=row['product_id'];self.posterior=[(z[3]['product_id'],z[0]) for z in scored];out['confidence']=p
        if not blocked(x) and p>=self.THRESHOLD and gain>0:self.committed=self.provisional;out['commit']=self.committed
        return out
    def finish(self):
        f=self.last_filters.copy();hits=self.retriever.get(f)
        if hits:return hits[0]['product_id']
        for drop in ('max_price','size','brand','colour','category'):
            f.pop(drop,None);hits=self.tools.search(' '.join(self.words),f,k=1)
            if hits:return hits[0]['product_id']
        return None
Agent=SpeculativeAgent

class FastAgent(SpeculativeAgent):
    THRESHOLD=.85;WAIT=0
class LookaheadAgent(SpeculativeAgent):
    THRESHOLD=.85;WAIT=.85
class AugmentedAgent(SpeculativeAgent):
    MODEL_FILE='v6_aug_model.json';THRESHOLD=.85;WAIT=.5
