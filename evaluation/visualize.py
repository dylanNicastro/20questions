"""Offline figures; missing optional evaluations are skipped."""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def short(s): return {'openai/gpt-4o-mini':'GPT-4o mini','deepseek/deepseek-v4-flash-0731':'DeepSeek','google/gemini-2.5-flash-lite':'Gemini','meta-llama/llama-3.3-70b-instruct':'Llama'}.get(s,s)
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results',default='results'); p.add_argument('--output',default='results/figures'); a=p.parse_args(); root=Path(a.results); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    def read(name):
        path=root/name
        if not path.exists(): print('Skipping missing',name); return None
        return json.loads(path.read_text(encoding='utf-8'))
    def save(fig,name):
        fig.tight_layout(); fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    def bars(labels,values,name,title,ylabel,percent=False):
        pairs=[(l,v) for l,v in zip(labels,values) if v is not None]
        if not pairs:return
        labels,values=zip(*pairs); fig,ax=plt.subplots(figsize=(max(6,len(labels)*.8),4)); ax.bar(labels,[v*100 if percent else v for v in values]); ax.set(title=title,ylabel=ylabel); ax.tick_params(axis='x',labelrotation=25); ax.set_ylim(bottom=0); save(fig,name)
    games=[json.loads(x) for x in (root/'games.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]; models=sorted({g['guesser'] for g in games}); cells=defaultdict(list); cats=defaultdict(list)
    for g in games: cells[g['guesser'],g['responder']].append(g['won']); cats[g['category']].append(g['won'])
    matrix=np.array([[np.mean(cells[x,y])*100 if cells[x,y] else np.nan for y in models] for x in models]); fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(matrix,vmin=0,vmax=100,cmap='viridis'); ax.set_xticks(range(len(models)),[short(m) for m in models],rotation=25,ha='right'); ax.set_yticks(range(len(models)),[short(m) for m in models]); ax.set(xlabel='Responder',ylabel='Guesser',title='Strict win rate by model pairing'); fig.colorbar(im,ax=ax,label='Win rate (%)')
    for i in range(len(models)):
        for j in range(len(models)):
            if np.isfinite(matrix[i,j]): ax.text(j,i,f'{matrix[i,j]:.0f}%',ha='center',va='center',color='white' if matrix[i,j]<55 else 'black')
    save(fig,'pairing_heatmap'); bars(sorted(cats),[np.mean(cats[c]) for c in sorted(cats)],'category_win_rate','Strict win rate by category','Win rate (%)',True)
    for role in ('guesser','responder'):
        groups=[[g['won'] for g in games if g[role]==m] for m in models]; bars([short(m) for m in models],[np.mean(x) if x else None for x in groups],role+'_win_rate',f'Win rate by {role}','Win rate (%)',True)
    wins=[g['turns'] for g in games if g['won']]; fig,ax=plt.subplots(); ax.hist(wins,bins=np.arange(.5,21.5,1)); ax.set(xlabel='Turns',ylabel='Winning games',title='Turns to strict win'); save(fig,'turns_to_win')
    stats=read('statistics.json')
    if stats:
        rows=stats.get('by_guesser',[]); labels=[short(r['guesser']) for r in rows]; strict=[r['semantic'].get('strict_win_rate_on_evaluated') for r in rows]; semantic=[r['semantic'].get('judge_win_rate') for r in rows]
        if rows and all(v is not None for v in strict+semantic):
            fig,ax=plt.subplots(); x=np.arange(len(rows)); ax.bar(x-.18,np.array(strict)*100,.36,label='Strict'); ax.bar(x+.18,np.array(semantic)*100,.36,label='Semantic'); ax.set_xticks(x,labels,rotation=20); ax.set(ylabel='Win rate (%)',title='Strict vs semantic (evaluated games only)'); ax.legend(); save(fig,'semantic_comparison')
    for file,group,fields in [('responder_statistics.json','by_responder',[('accuracy','Answer accuracy',True),('contradiction_rate','Contradiction rate',True)]),('guesser_statistics.json','by_guesser',[('validity_rate','Question validity',True),('redundancy_rate','Question redundancy',True),('relevance_rate','Question relevance',True),('evidence_utilization_rate','Evidence utilization',True),('mean_specificity','Mean specificity',False)]),('information_gain.statistics.json','by_guesser',[('mean_expected_gain','Mean expected information gain (bits)',False),('mean_realized_gain_valid','Mean realized gain, valid paths (bits)',False)]),('word_selection_statistics.json','by_model',[('unique_fraction','Unique selection fraction',True),('word_entropy_bits','Selection entropy (bits)',False),('mean_list_position','Mean selected list position',False)])]:
        data=read(file)
        if not data: continue
        groups=data.get(group,{})
        if isinstance(groups,list): groups={r[group[3:]]:r for r in groups}
        for field,title,pct in fields: bars([short(m) for m in groups],[r.get(field) for r in groups.values()],file.split('.')[0]+'_'+field,title+' (available evaluations)', 'Percent (%)' if pct else title,pct)
        if group=='by_model' and groups:
            categories=sorted({c for r in groups.values() for c in r['category_counts']}); fig,ax=plt.subplots(figsize=(10,5)); x=np.arange(len(categories)); width=.8/len(groups)
            for i,(m,r) in enumerate(groups.items()): ax.bar(x+(i-(len(groups)-1)/2)*width,[100*r['category_counts'].get(c,0)/r['selections'] for c in categories],width,label=short(m))
            ax.set_xticks(x,categories,rotation=30,ha='right'); ax.set(ylabel='Selections (%)',title='Word selection category preferences'); ax.legend(); save(fig,'selection_categories')
    print('Figures saved to',out)
if __name__=='__main__': main()
