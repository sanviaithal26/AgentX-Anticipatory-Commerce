"""Interactive terminal demonstration. Product IDs in diagnostics are not shopper-facing output."""
import argparse,json
import agent_final
from evaluate import Tools

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['Agent','BalancedAgent','ConsensusAgent','SafeAgent'],default='Agent');args=p.parse_args()
    tools=Tools();a=getattr(agent_final,args.mode)(tools);a.start('interactive-demo')
    print('Type a request. Each Enter streams the next word. Type q to stop.')
    words=input('Request: ').split();shown=None
    for i,w in enumerate(words,1):
        if input(f'[{i}/{len(words)}] Next word (Enter): ').strip().lower()=='q':return
        out=a.observe(w) or {};print('Prefix:', ' '.join(words[:i]));print('Observed filters:',json.dumps(out.get('filters',{})))
        if not shown:print('Internal candidate hypotheses (diagnostic only):',[(pid,round(prob,3)) for pid,prob in a.posterior])
        if out.get('commit'):shown=out['commit'];print('SHOPPER OUTPUT: COMMIT',shown)
        else:print('SHOPPER OUTPUT:', 'hold existing commitment' if shown else 'wait')
        print('Counted searches:',tools.searches,'\n')
    final=a.finish();print('Verified final product:',final,'| Searches:',tools.searches,'| Revised after commit:',bool(shown and shown!=final))
if __name__=='__main__':main()
