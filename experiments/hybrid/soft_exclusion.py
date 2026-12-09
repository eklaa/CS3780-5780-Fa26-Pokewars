"""Validation-only sensitivity analysis of known-pair prior."""
import os
import numpy as np
import pandas as pd
import torch
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid.evaluate_decoding import posterior, predict
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data

@torch.no_grad()
def main():
    names=['v2','v3','v4','v5','v6','battle']
    temps=[.75,.525,.525,.75,.75,1.05]
    _,mapping=load_labeled_images()
    df=pd.read_csv('data/train.csv'); _,val=split_data(df)
    paths,a,b=base.prepare_rows(val)
    tune,ev=map(np.flatnonzero,base.make_evaluation_split(val))
    target=val.result.to_numpy(); matrix=base.build_matchup_matrix(mapping)
    arr=ens.collect(paths,mapping,names,True)
    known=df.dropna(subset=['pokemon_id1','pokemon_id2'])
    i=torch.tensor(known.pokemon_id1.map(mapping).to_numpy(dtype=np.int64).copy(),device=matrix.device)
    j=torch.tensor(known.pokemon_id2.map(mapping).to_numpy(dtype=np.int64).copy(),device=matrix.device)
    observed=torch.zeros_like(matrix); observed[i,j]=1; observed[j,i]=1
    def prepare(rows):
        ids,inv=np.unique(np.concatenate([a[rows],b[rows]]),return_inverse=True)
        p=posterior(arr,ids,temps,'geo'); n=len(rows)
        return p,inv[:n],inv[n:]
    p,x,y=prepare(tune)
    results=[]
    for w in (1.,.75,.5,.25,.1,.05,.01,.001,0.):
        mask=1-(1-w)*observed
        score=ens.err(predict(p,x,y,matrix,mask),target[tune])
        results.append(dict(known_pair_weight=w,tune_rmse=score)); print(results[-1],flush=True)
    best=min(results,key=lambda r:r['tune_rmse']); p,x,y=prepare(ev)
    for w in dict.fromkeys([1.,best['known_pair_weight'],0.]):
        score=ens.err(predict(p,x,y,matrix,1-(1-w)*observed),target[ev])
        print('Evaluation',w,'RMSE',score,'score',base.equivalent_score(score),flush=True)
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(results).to_csv('artifacts/results/soft_exclusion_results.csv',index=False)
    print('Selected on tuning:',best,flush=True)
    print('Validation only: test pair disjointness and competition permission remain unverified.')

if __name__=='__main__': main()
