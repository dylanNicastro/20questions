"""Paired concept-level inference for controlled Experiment A."""
import argparse,json,itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

def read(p): return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def analyze(games, seed=42, repetitions=10000):
    rng=np.random.default_rng(seed); models=sorted({g['guesser'] for g in games}|{g['responder'] for g in games}); cells={}; categories={}
    for g in games:
        k=(g['secret_word_id'],g['guesser'],g['responder']);
        if k in cells: raise ValueError(f'Duplicate cell {k}')
        cells[k]=int(g['won']); categories[k[0]]=g['category']
    ids=[i for i in sorted(categories) if all((i,a,b) in cells for a in models for b in models)]
    if not ids: raise ValueError('No complete concept blocks')
    arr=np.array([[[cells[i,a,b] for b in models] for a in models] for i in ids]); strata=[np.array([j for j,i in enumerate(ids) if categories[i]==c]) for c in sorted({categories[i] for i in ids})]; draws=np.concatenate([rng.choice(s,(repetitions,len(s)),replace=True) for s in strata],axis=1)
    def ci(x): return [float(v) for v in np.quantile(x,[.025,.975])]
    result=dict(complete_concepts=len(ids),excluded_concepts=len(categories)-len(ids),games_used=int(arr.size),bootstrap_repetitions=repetitions,overall=dict(rate=float(arr.mean()),ci95=ci(arr.mean(axis=(1,2))[draws].mean(axis=1))),roles={})
    all_tests=[]
    for role,axis in [('guesser',2),('responder',1)]:
        scores=arr.mean(axis=axis); boot=scores[draws].mean(axis=1); comparisons=[]
        for a,b in itertools.combinations(range(len(models)),2):
            d=scores[:,a]-scores[:,b]; signs=rng.choice([-1,1],size=(repetitions,len(ids))); null=(signs*d).mean(axis=1); p=(1+np.sum(np.abs(null)>=abs(d.mean())-1e-12))/(repetitions+1); row=dict(a=models[a],b=models[b],difference=float(d.mean()),ci95=ci(boot[:,a]-boot[:,b]),p=float(p)); comparisons.append(row); all_tests.append(row)
        result['roles'][role]=dict(models={m:dict(rate=float(scores[:,j].mean()),ci95=ci(boot[:,j])) for j,m in enumerate(models)},comparisons=comparisons)
    prev=0
    for i,r in enumerate(sorted(all_tests,key=lambda r:r['p'])):
        prev=max(prev,min(1,r['p']*(len(all_tests)-i))); r['p_holm']=prev
    result['notes']=['Concept-block stratified bootstrap preserves pairing and category counts.','Paired Monte Carlo sign-flip tests assume exchangeability under the null; Holm adjustment across both roles.','Intervals are pointwise, not simultaneous; inference conditional on tested models and reference categories.']
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',default='results/games.jsonl'); p.add_argument('--judgments',default='results/guess_evaluation.jsonl'); p.add_argument('--output',default='results/significance.json'); a=p.parse_args(); games=read(a.input); result={'strict':analyze(games)}; path=Path(a.judgments)
    if path.exists():
        js=read(path); index={j['game_id']:j for j in js}; ids={g['game_id'] for g in games}
        if len(index)!=len(js) or not set(index)<=ids: raise ValueError('Duplicate or unknown judgment')
        matched=[g for g in games if g['game_id'] in index]; gain=sum(not g['won'] and index[g['game_id']]['judge_won'] for g in matched); loss=sum(g['won'] and not index[g['game_id']]['judge_won'] for g in matched); result['semantic_comparison']=dict(coverage=len(matched)/len(games),loss_to_win=gain,win_to_loss=loss,strict_rate=sum(g['won'] for g in matched)/len(matched) if matched else None,semantic_rate=sum(index[g['game_id']]['judge_won'] for g in matched)/len(matched) if matched else None)
        if set(index)==ids: result['semantic']=analyze([{**g,'won':index[g['game_id']]['judge_won']} for g in games])
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
