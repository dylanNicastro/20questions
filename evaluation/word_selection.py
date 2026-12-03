"""Offline analysis of Experiment B selections."""
import argparse, json, math
from collections import Counter
from pathlib import Path
from scipy.stats import chisquare, binomtest

def analyze(rows, bank):
    pool={b['id']:b for b in bank}; cats=Counter(b['category'] for b in bank); seen=set()
    for r in rows:
        key=(r['model'],r['selection_index']); b=pool[r['secret_word_id']]
        if key in seen or b['category']!=r['category'] or b['word']!=r['secret_word'] or not 1<=r['list_position']<=len(bank): raise ValueError(f'Invalid selection {key}')
        seen.add(key)
    if len({(r['bank_hash'],r['seed'],r['prompt_version']) for r in rows})>1: raise ValueError('Mixed collection configurations')
    out={}
    for m in sorted({r['model'] for r in rows}):
        rr=[r for r in rows if r['model']==m]; n=len(rr); c=Counter(r['category'] for r in rr); w=Counter(r['secret_word'] for r in rr); h=-sum(v/n*math.log2(v/n) for v in w.values()); positions=[r['list_position'] for r in rr]; half=len(bank)//2; first=sum(p<=half for p in positions); expected=[n*cats[k]/len(bank) for k in sorted(cats)]
        test=chisquare([c[k] for k in sorted(cats)],expected) if min(expected)>=5 else None
        out[m]=dict(selections=n,unique_words=len(w),unique_fraction=len(w)/n,bank_coverage=len(w)/len(bank),word_entropy_bits=h,effective_words=2**h,expected_unique_uniform=len(bank)*(1-(1-1/len(bank))**n),category_counts={k:c[k] for k in sorted(cats)},word_counts=dict(w.most_common()),mean_list_position=sum(positions)/n,first_half_fraction=first/n,position_p=float(binomtest(first,n,half/len(bank)).pvalue),category_chi_square=float(test.statistic) if test else None,category_p=float(test.pvalue) if test else None)
    return dict(total_selections=len(rows),bank_size=len(bank),by_model=out,notes=['Category chi-square omitted when any expected count is below five.','Entropy is empirical and sample-size dependent; compare equal sample sizes.','P-values are exploratory and unadjusted.'])

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',default='results/word_selection.jsonl'); p.add_argument('--bank',default='data/word_bank.json'); p.add_argument('--output',default='results/word_selection_statistics.json'); a=p.parse_args(); rows=[json.loads(x) for x in Path(a.input).read_text(encoding='utf-8').splitlines() if x.strip()]; bank=json.loads(Path(a.bank).read_text(encoding='utf-8')); result=analyze(rows,bank); Path(a.output).parent.mkdir(parents=True,exist_ok=True); Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
