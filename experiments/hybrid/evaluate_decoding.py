"""Evaluate cached ensemble decoding; no classifier training or submission."""
import argparse, os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data

@torch.no_grad()
def posterior(arr, indices, temps, mode, gate=None):
    chunks=[]
    for ix in np.array_split(indices,max(1,(len(indices)+255)//256)):
        p=torch.stack([base.get_probabilities(x,ix,float(t)) for x,t in zip(arr,temps)],1)
        if mode=='geo': q=p.clamp_min(1e-30).log().mean(1).softmax(-1)
        elif mode=='adaptive': q=gate(p)
        else: q=p.mean(1)
        chunks.append(q.cpu().numpy())
    return np.concatenate(chunks)

def balance(p,strength):
    q=p.copy(); target=len(q)/q.shape[1]
    for _ in range(15):
        q*= (target/np.maximum(q.sum(0),1e-12))**strength
        q/=q.sum(1,keepdims=True)
    return q

@torch.no_grad()
def predict(p,a,b,matrix,mask=None):
    out=[]
    for start in range(0,len(a),256):
        x=torch.from_numpy(p[a[start:start+256]]).to(base.DEVICE)
        y=torch.from_numpy(p[b[start:start+256]]).to(base.DEVICE)
        z=((x@matrix)*y).sum(1)
        if mask is not None:
            den=((x@mask)*y).sum(1)
            num=((x@(matrix*mask))*y).sum(1)
            z=torch.where(den>1e-8,num/den.clamp_min(1e-8),z)
        out.append(z.cpu().numpy())
    return np.concatenate(out)

def metrics(p,y):
    conf=p.max(1); correct=p.argmax(1)==y
    ece=sum(abs(correct[m].mean()-conf[m].mean())*m.mean() for i in range(15) if (m:=(np.minimum((conf*15).astype(int),14)==i)).any())
    return dict(acc=float(correct.mean()),nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()),ece=float(ece))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--pair-exclusion',action='store_true'); ap.add_argument('--batch-size',type=int,default=64); args=ap.parse_args(); base.IMAGE_BATCH_SIZE=args.batch_size
    names=[n for n in ens.NAMES if os.path.exists(ens.FILES[n])]; assert len(names)>=2
    print('Models',names,flush=True)
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    _,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    y=labels[va]; fit,check=train_test_split(np.arange(len(y)),test_size=.4,random_state=17,stratify=y)
    arr=ens.collect(labeled.iloc[va].image.tolist(),mapping,names,True)
    gates={t:ens.fit_gate(arr,y,fit,t) for t in (.5,.75,1.)}
    for mode in ('mean','geo','adaptive'):
        p=posterior(arr,check,[.5]*len(names),mode,gates[.5]); print('Identity',mode,metrics(p,y[check]),'balanced',metrics(balance(p,1.),y[check]),flush=True)
    del arr
    df=pd.read_csv('data/train.csv'); _,val=split_data(df); paths,a,b=base.prepare_rows(val); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val)); target=val.result.to_numpy(); matrix=base.build_matchup_matrix(mapping)
    arr=ens.collect(paths,mapping,names,True)
    mask=None
    if args.pair_exclusion:
        mask=torch.ones_like(matrix); known=df.dropna(subset=['pokemon_id1','pokemon_id2']); i=known.pokemon_id1.map(mapping).to_numpy(dtype=int); j=known.pokemon_id2.map(mapping).to_numpy(dtype=int); mask[i,j]=0; mask[j,i]=0
    def run(rows,mode,temps,strength=0,exclude=False):
        ids,inv=np.unique(np.concatenate([a[rows],b[rows]]),return_inverse=True); p=posterior(arr,ids,temps,mode,gates.get(temps[0])); p=balance(p,strength) if strength else p; n=len(rows); return ens.err(predict(p,inv[:n],inv[n:],matrix,mask if exclude else None),target[rows])
    results=[]
    def trial(mode,temps,strength=0,exclude=False):
        score=run(tune,mode,temps,strength,exclude); rec=dict(mode=mode,temps=list(temps),strength=strength,exclude=exclude,tune_rmse=score); results.append(rec); print(rec,flush=True); return score
    baseline=run(ev,'adaptive',[.5]*len(names)); print('Baseline evaluation RMSE',baseline,flush=True)
    for mode in ('mean','geo','adaptive'):
        for t in (.35,.5,.75,1.,1.25):
            if mode=='adaptive' and t not in gates: continue
            trial(mode,[t]*len(names))
    best=min(results,key=lambda r:r['tune_rmse']); mode=best['mode']; temps=best['temps'][:]
    if mode!='adaptive':
        for i in range(len(names)):
            candidates=[]
            for factor in (.7,1.,1.4):
                tt=temps[:]; tt[i]*=factor; candidates.append((trial(mode,tt),tt))
            temps=min(candidates,key=lambda x:x[0])[1]
    best=min(results,key=lambda r:r['tune_rmse']); mode=best['mode']; temps=best['temps']
    for strength in (.05,.2,1.): trial(mode,temps,strength)
    if mask is not None:
        best=min(results,key=lambda r:r['tune_rmse']); trial(best['mode'],best['temps'],best['strength'],True)
    best=min(results,key=lambda r:r['tune_rmse']); e=run(ev,best['mode'],best['temps'],best['strength'],best['exclude']); print('BEST',best,'evaluation_rmse',e,'equivalent_score',base.equivalent_score(e),flush=True)
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(results).to_csv('artifacts/results/decoding_experiments.csv',index=False)
    print('Battle target variance',np.var(target[ev]),flush=True)
    print('Identity truth unavailable on regression validation; cannot decompose by correctness without a separate labeled diagnostic.',flush=True)
if __name__=='__main__': main()
