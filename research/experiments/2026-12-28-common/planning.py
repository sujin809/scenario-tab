"""Reuse the original train-only prompts, screening and compiler under a new path."""
import sys,os,json
from pathlib import Path
import pandas as pd
import hypotheses_first as h
h.BASE=Path(__file__).resolve().parent
h.RES=h.BASE/'results'
import validate_train as screen
import compile_rules as spec

def run(mode):
    rows=[]
    for n,g in h.JOBS:
        if mode=='input':
            print(n,g,h.save(n,g,'propose',h.first(n,g)))
        elif mode=='screen':
            part=screen.make_contexts(n,g)
            rows.extend(part)
            print(n,g,h.save(n,g,'review',screen.review_request(n,g)))
        elif mode=='rules':
            rows.extend(spec.compile_rules(n,g))
        else: raise ValueError(mode)
    if rows:
        pd.DataFrame(rows).to_csv(h.RES/f'{mode}.csv',index=False)
if __name__=='__main__':
    run(sys.argv[1])
