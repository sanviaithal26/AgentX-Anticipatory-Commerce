"""AgentX prototype v1: streaming filter parser and conservative search/commit policy.
No runtime access to labelled data or catalogue except counted tools.search calls.
"""
import re
from decimal import Decimal

CATEGORIES = {
    'backpacks': 'backpack|backpacks|rucksack|rucksacks|bag pack|bag packs|school bag',
    'caps': 'cap|caps|baseball cap', 'dresses': 'dress|dresses',
    'headphones': 'headphone|headphones|headset|headsets|earphones',
    'hoodies': 'hoodie|hoodies|hooded sweatshirt|hooded sweatshirts',
    'jackets': 'jacket|jackets', 'jeans': 'jeans|pair of jeans|denim|denims',
    'kurtas': 'kurta|kurtas', 'running shoes': 'running shoes|running shoe|running sneakers|jogging shoes|jogging shoe|runners',
    'sandals': 'sandals|sandal|slides|slide|floaters|floater', 'shirts': 'shirt|shirts|casual shirt|casual shirts',
    'sneakers': 'sneakers|sneaker|casual sneakers|casual shoes|casual shoe',
    't-shirts': 't shirt|t shirts|t-shirt|t-shirts|tshirt|tshirts|tee|tees',
    'track pants': 'track pants|track pant|trackpants|trackpant|joggers|jogger',
    'wallets': 'wallet|wallets|purse', 'watches': 'watch|watches|wrist watch|wristwatch|wrist watches',
}
COLOURS = {x:x for x in 'beige black blue brown gold green grey maroon navy olive pink red silver tan white yellow'.split()}
COLOURS.update({'grey':'grey','gray':'grey','navy blue':'navy','olive green':'olive','golden':'gold','kaala':'black','kala':'black','safed':'white','laal':'red','lal':'red','gulabi':'pink','bhura':'brown','neela':'blue','hara':'green','peela':'yellow'})
BRANDS = 'Audora|Carrafel|Horavo|Kesar Loom|Kudova|Ledgerly|Loomsy|Mehrin|Northweft|Pacevo|Packwise|Sonquil|Strydo|Tanaro|Tikkra|Urbanyx|Wavlo|Zentrail'.split('|')
SIZES = {'extra small':'XS','small':'S','medium':'M','large':'L','extra large':'XL','double extra large':'XXL','double xl':'XXL','2xl':'XXL','xxl':'XXL','xl':'XL','xs':'XS','s':'S','m':'M','l':'L'}
NUM = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),range(20)))
NUM.update(dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(),range(20,100,10))))
HINDI = {'ek':1,'do':2,'teen':3,'char':4,'chaar':4,'paanch':5,'panch':5,'chhe':6,'chhah':6,'saat':7,'aath':8,'nau':9,'das':10,'gyarah':11,'pandrah':15,'satrah':17,'dhai':2.5,'dedh':1.5}
NUMBER_WORDS = {**NUM,**HINDI,'hundred':100,'thousand':1000,'sau':100,'hazaar':1000,'hazar':1000,'saadhe':.5,'sadhe':.5}
BUDGET_PREFIX = r'\b(?:not\s+more\s+than|no\s+more\s+than|less\s+than|up\s+to|at\s+most|under|below|within|budget|max(?:imum)?)\s+(?:of\s+)?(?:rs\.?\s*|inr\s*|₹\s*)?'
NUMBER_PATTERN = r'(?:\d[\d,]*(?:\.\d+)?\s*k\b|\d[\d,]*(?:\.\d+)?|(?:'+ '|'.join(sorted(NUMBER_WORDS,key=len,reverse=True))+r')(?:[\s-]+(?:'+ '|'.join(sorted(NUMBER_WORDS,key=len,reverse=True))+r'))*\b)'
SUFFIX = r'\s*(?:rupees\b|rs\b|tak\b|se\s+kam\b|ke\s+andar\b)'

def parse_amount(s):
    s=s.strip().lower().replace(',','')
    m=re.fullmatch(r'(\d+(?:\.\d+)?)\s*(k)?',s)
    if m: return int(Decimal(m[1])*(1000 if m[2] else 1))
    total=0; cur=0; half=False
    for w in re.split(r'[\s-]+',s):
        if w in ('saadhe','sadhe'): half=True
        elif w in ('thousand','hazaar','hazar'): total+=(cur or 1)*1000;cur=0
        elif w in ('hundred','sau'): cur=(cur or 1)*100
        elif w in NUM or w in HINDI:
            cur+=NUMBER_WORDS[w]+(.5 if half else 0);half=False
        else: return None
    return int(total+cur) if total+cur else None

def compile_map(mapping):
    return re.compile(r'(?<![\w])(?:'+ '|'.join(re.escape(x) for x in sorted(mapping,key=len,reverse=True))+r')(?![\w])',re.I)
CATMAP={form:cat for cat,forms in CATEGORIES.items() for form in forms.split('|')}
BRANDMAP={x.lower():x for x in BRANDS}
MAPS={k:(m,compile_map(m)) for k,m in [('category',CATMAP),('colour',COLOURS),('brand',BRANDMAP)]}
APPAREL={'dresses','hoodies','jackets','kurtas','shirts','t-shirts','track pants'}
SHOES={'running shoes','sandals','sneakers'}
SIZED=APPAREL|SHOES|{'jeans'}
CORRECTION=re.compile(r'\b(?:oops|sorry|actually|rather|nahi|matlab|no\s+no|wait|make\s+that|change\s+that|i\s+meant|i\s+mean)\b')
SIZE_WORDS={**SIZES,**{str(n):str(n) for n in [6,7,8,9,10,11,28,30,32,34,36]},**{w:str(n) for w,n in {**NUM,**HINDI}.items() if n in [6,7,8,9,10,11,28,30,32,34,36]}}
SIZE_RE=compile_map(SIZE_WORDS)

def extract(text):
    text=text.lower().replace('–',' ').replace('—',' ')
    filters={}; spans=[]
    for key,(mapping,pattern) in MAPS.items():
        hits=list(pattern.finditer(text))
        if hits: filters[key]=mapping[hits[-1].group().lower()];spans.extend(m.span() for m in hits)
    amounts=[]
    for m in re.finditer(BUDGET_PREFIX+'('+NUMBER_PATTERN+')',text):
        amounts.append((m.start(),m.end(),parse_amount(m[1])))
    for m in re.finditer('('+NUMBER_PATTERN+')'+SUFFIX,text):
        amounts.append((m.start(),m.end(),parse_amount(m[1])))
    if amounts:
        best=max(amounts,key=lambda x:(x[1],-x[0])); filters['max_price']=best[2];spans.extend((a,b) for a,b,_ in amounts)
    cat=filters.get('category'); found=[]
    for m in SIZE_RE.finditer(text):
        if any(m.start()<b and m.end()>a for a,b in spans):continue
        if m.start() and text[m.start()-1] in ("'","’"):continue
        raw=m.group().lower(); val=SIZE_WORDS[raw]
        before=text[:m.start()]; after=text[m.end():]
        explicit=bool(re.search(r'\b(?:size|uk|waist)\s*$',before) or re.match(r'\s*(?:size|uk|waist|number)\b',after))
        if val.isdigit():
            if cat in SHOES and int(val) in range(6,12) or cat=='jeans' and int(val) in [28,30,32,34,36] or explicit and cat is None:found.append(val)
        elif cat in APPAREL or explicit and cat is None:found.append(val)
    if found:filters['size']=found[-1]
    return {k:v for k,v in filters.items() if v is not None}

class Agent:
    """v1: correct full-request answer first; early search only when core filters ready."""
    EARLY=False
    def __init__(self,tools):self.tools=tools
    def start(self,request_id):self.words=[];self.cache=None;self.committed=None;self.last_filters={}
    def observe(self,word):
        self.words.append(word);f=extract(' '.join(self.words));self.last_filters=f
        return {'filters':f}
    def finish(self):
        f=self.last_filters.copy();query=' '.join(self.words)
        for drop in (None,'max_price','size','brand','colour','category'):
            f.pop(drop,None); hits=self.tools.search(query,filters=f,k=1)
            if hits:return hits[0]['product_id']
        return None

class EarlyAgent(Agent):
    """Early search on informative, stable prefixes; cache only counted results.
    The initial confidence heuristic is not a calibrated probability.
    """
    def start(self,request_id):
        super().start(request_id); self.stable=0;self.searched=None;self.cache=[];self.query_filters=None
    def lookup(self,f):
        if self.query_filters==f:return self.cache
        # Reuse a complete, narrower candidate set for monotonic additions.
        if self.query_filters is not None and len(self.cache)<25 and all(k in f and (f[k]<=v if k=='max_price' else f[k]==v) for k,v in self.query_filters.items()):
            return [p for p in self.cache if all(p['price']<=v if k=='max_price' else str(p[k]).lower()==str(v).lower() for k,v in f.items())]
        self.cache=self.tools.search('',f,k=25);self.query_filters=f.copy();return self.cache
    def observe(self,word):
        self.words.append(word);text=' '.join(self.words);f=extract(text)
        self.stable=self.stable+1 if f==self.last_filters else 0;self.last_filters=f
        out={'filters':f}
        core='category' in f and 'colour' in f and (f['category'] not in SIZED or 'size' in f)
        if not core or self.committed:return out
        # Avoid committing in an unfinished modifier, correction, or budget phrase.
        tail=re.sub(r'[^\w.]+',' ',text.lower()).strip().split()
        if not tail:return out
        last=tail[-1].strip('.')
        if last in {'no','not','wait','sorry','oops','actually','rather','nahi','matlab','make','that','change','to','meant','mean','and','aur','oh','one','more','thing','under','below','within','max','budget','than','size','uk','waist','extra','double','by','from','only','in','of','rs','sure','it','s'}:return out
        if last in NUMBER_WORDS and self.stable==0:return out
        # Search after core filters, with one additional known differentiator.
        if not ('brand' in f or 'max_price' in f):return out
        hits=self.lookup(f)
        if len(hits)!=1:return out
        # Require either the full attribute set with stable reading or a clear trailing courtesy phrase.
        full='brand' in f and 'max_price' in f
        courtesy=bool(re.search(r'\b(?:please|thanks|thank you|if you have(?: it)?|for my(?: dad| brother| sister| mom)?|for the gym|for office|for a wedding|as a gift|chahiye|milega|dikhao(?: na)?|nothing too(?: flashy)?|need it(?: this week)?)\W*$',text.lower()))
        if self.stable>=1 and courtesy:
            self.committed=hits[0]['product_id'];out.update(commit=self.committed,confidence=self.confidence(f, hits))
        return out
    def confidence(self,f,hits):
        # Qualitative heuristic, not a calibrated probability.
        return .9 if len(hits)==1 else 0.0
    def finish(self):
        f=self.last_filters.copy();hits=self.lookup(f)
        if hits:return hits[0]['product_id']
        for drop in ('max_price','size','brand','colour','category'):
            f.pop(drop,None);hits=self.tools.search(' '.join(self.words),f,k=1)
            if hits:return hits[0]['product_id']
        return None
