"""Offline synthetic requests; training and evaluation have separate wording and seeds.
No synthetic row is read by the inference agent. All labels derive from catalogue rows offline.
"""
import random,json
from collections import defaultdict
from pathlib import Path
from search import load_catalogue
from agent import SIZED
FIELDS=('category','brand','colour','size')

def generate(n,seed,heldout=False):
    rng=random.Random(seed);cat=load_catalogue(); groups=defaultdict(list)
    for p in cat:groups[tuple(p[k] for k in FIELDS)].append(p)
    unique=[v[0] for v in groups.values() if len(v)==1]; alternatives=defaultdict(list)
    for p in unique:
        for k in ('brand','colour','size'):
            alternatives[(k,tuple(p[j] for j in FIELDS if j!=k))].append(p)
    starts=['could I get','I am after','please find','can you show','I would like','looking to buy'] if not heldout else ['would you look for','help me find','I was hoping to get','I am trying to find']
    tails=['please','if available','thanks a lot','for my brother','for office','if you have it',''] if not heldout else ['many thanks','for a gift','if possible','please do','for my dad','']
    cues=['actually make that','sorry I meant','no wait change that to','oops make it','rather','actually'] if not heldout else ['hold on I meant','no no make that','wait I mean','sorry actually','make that']
    budgets=['under {p}','within {p} rupees','max {p}','up to {p}'] if not heldout else ['not more than {p}','below {p} rupees','budget {p}','at most {p}']
    result=[]
    for i in range(n):
        p=rng.choice(unique); budget=rng.choice(budgets).format(p=p['price']+rng.randint(0,10)*100) if rng.random()<.7 else ''
        gold_budget=int(''.join(c for c in budget if c.isdigit())) if budget else None
        def fields(q):
            f=[q['category'],q['brand'],q['colour']]+(['size '+q['size']] if q['size'] else [])
            rng.shuffle(f);return f
        tail=rng.choice(tails); start=rng.choice(starts); tag='plain'; variant=rng.random();
        if variant<.28:
            choices=[]
            for k in ('brand','colour','size'):
                if k=='size' and not p['size']:continue
                for q in alternatives[(k,tuple(p[j] for j in FIELDS if j!=k))]:
                    if q[k]!=p[k]:choices.append((k,q))
            if choices:
                k,q=rng.choice(choices); correction=rng.choice(cues)+' '+('size ' if k=='size' else '')+p[k]
                fs=fields(q); mode=rng.randrange(4)
                if mode==0: # before all fields are known
                    old='size '+q[k] if k=='size' else q[k]; idx=fs.index(old);fs.insert(idx+1,correction);text=' '.join([start,*fs,budget,tail]);tag='early_correction'
                elif mode==1:text=' '.join([start,*fs,budget,tail,correction]);tag='after_budget_correction'
                elif mode==2:text=' '.join([start,*fs,tail,correction,budget]);tag='late_correction'
                else:text=' '.join([start,*fs,correction,budget,tail]);tag='late_correction'
            else:variant=1
        if variant>=.28:
            fs=fields(p)
            if variant<.48:
                last=fs.pop(); text=' '.join([start,*fs,budget,tail,'also',last]);tag='late_constraint'
            else:
                if budget:fs.insert(rng.randrange(len(fs)+1),budget)
                text=' '.join([start,*fs,tail]);tag='plain'
        text=' '.join(text.split()); gold={k:p[k] or None for k in FIELDS};gold['max_price']=gold_budget
        result.append({'id':f'syn-{seed}-{i}','text':text,'words':text.split(),'target':p['product_id'],'filters':gold,'tags':[tag,'no_budget'] if not budget else [tag]})
    return result
if __name__=='__main__':
    for name,n,seed,h in [('synthetic_train',1400,981,False),('synthetic_holdout',300,1723,True)]:
        Path(name+'.jsonl').write_text('\n'.join(json.dumps(r) for r in generate(n,seed,h))+'\n',encoding='utf8')
