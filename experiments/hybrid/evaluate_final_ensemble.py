"""Validation-only ensemble calibration, reusing existing classifier caches."""
import argparse, os, json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize
from experiments.hybrid import evaluate_decoding as dec
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data

class RawPixelAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.model=model
    def forward(self,x):
        return self.model((x+1)*127.5)

FILES={**ens.FILES,'resnet50':'models/checkpoints/pokemon_classifier_resnet50.pth','resnet50_v2':'models/checkpoints/pokemon_classifier_resnet50_v2.pth','convnext':'models/checkpoints/pokemon_classifier_convnext.pth','resnet50_recovered':'models/checkpoints/pokemon_classifier_resnet50_recovered_best_acc.pth'}
def pretrained(n): return n.startswith('resnet') or n=='convnext'

def collect(paths,mapping,names):
    out=[]
    original=base.TTA_ANGLES[:]
    try:
        for n in names:
            base.TTA_ANGLES=[0,-5,5] if pretrained(n) else [0,-20,-10,10,20]
            if not pretrained(n):
                out.extend(ens.collect(paths,mapping,[n],True)); continue
            if n=='convnext':
                from experiments.identity.train_convnext import PokemonConvNeXt as Model
            else:
                from experiments.identity.train_resnet50 import PokemonResNet50 as Model
            path=FILES[n]; ck=base.load_checkpoint(path)
            assert ck['id_to_class']==mapping
            print(n,'saved epoch',ck.get('epoch'),'accuracy',ck.get('val_accuracy'),flush=True)
            model=Model(len(mapping),pretrained=False,size=ck['size'])
            model.load_state_dict(ck['model_state_dict']); del ck
            model=RawPixelAdapter(model).to(base.DEVICE).eval()
            base.V2_PATH=path
            out.append(base.extract_outputs(model,paths,len(mapping),2,use_tta=True))
            del model
    finally:
        base.TTA_ANGLES=original
    return out

@torch.no_grad()
def posterior(arr,ids,temps,weights,mode):
    out=[]
    for ix in np.array_split(ids,max(1,(len(ids)+255)//256)):
        p=torch.stack([base.get_probabilities(x,ix,t) for x,t,w in zip(arr,temps,weights) if w>0],1)
        w=torch.as_tensor([w for w in weights if w>0],device=p.device,dtype=p.dtype)[None,:,None]
        q=(p*w).sum(1) if mode=='mean' else (p.clamp_min(1e-30).log()*w).sum(1).softmax(-1)
        out.append(q.cpu().numpy())
    return np.concatenate(out)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--batch-size',type=int,default=32); ap.add_argument('--pair-exclusion',action='store_true'); args=ap.parse_args()
    base.IMAGE_BATCH_SIZE=args.batch_size
    names=[n for n,p in FILES.items() if os.path.exists(p)]; assert 'resnet50' in names
    print('Models',names,flush=True)
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(dtype=np.int64)
    _,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y)
    arr=collect(labeled.iloc[va].image.tolist(),mapping,names)
    for n,x in zip(names,arr): print('Identity',n,dec.metrics(posterior([x],np.arange(len(va)),[1.],[1.],'mean'),y[va]),flush=True)
    del arr
    df=pd.read_csv('data/train.csv'); _,val=split_data(df); paths,a,b=base.prepare_rows(val); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val)); target=val.result.to_numpy(); matrix=base.build_matchup_matrix(mapping)
    arr=collect(paths,mapping,names)
    mask=None
    if args.pair_exclusion:
        mask=torch.ones_like(matrix); known=df.dropna(subset=['pokemon_id1','pokemon_id2']); i=known.pokemon_id1.map(mapping).to_numpy(dtype=int); j=known.pokemon_id2.map(mapping).to_numpy(dtype=int); mask[i,j]=0; mask[j,i]=0
    def run(rows,mode,temps,w,exclude=False):
        ids,inv=np.unique(np.concatenate([a[rows],b[rows]]),return_inverse=True); p=posterior(arr,ids,temps,w,mode); n=len(rows)
        return ens.err(dec.predict(p,inv[:n],inv[n:],matrix,mask if exclude else None),target[rows])
    results=[]
    def trial(group,mode,temps,w,exclude=False):
        r=dict(group=group,mode=mode,temps=list(map(float,temps)),weights=list(map(float,w)),exclude=exclude,tune_rmse=run(tune,mode,temps,w,exclude)); results.append(r); print(r,flush=True); return r
    groups={n:[n] for n in names if pretrained(n)}
    groups.update(old=[n for n in names if not pretrained(n)],all=names,resnets=[n for n in names if pretrained(n)],hybrid=[n for n in names if pretrained(n) or n in ('v3','v4','v5')])
    for group,ns in groups.items():
        if not ns: continue
        w=np.array([float(n in ns)/len(ns) for n in names])
        for mode in ('mean','geo'):
            for t in (.35,.5,.75,1.): trial(group,mode,[t]*len(names),w)
    best=min(results,key=lambda r:r['tune_rmse']); temps=best['temps'][:]; w=np.array(best['weights']); mode=best['mode']
    for i in range(len(names)):
        if w[i]==0: continue
        candidates=[]
        for f in (.7,1.,1.4):
            tt=temps[:]; tt[i]*=f; candidates.append(trial('calibrated',mode,tt,w))
        temps=min(candidates,key=lambda r:r['tune_rmse'])['temps'][:]
    # Optimize mixture weights by coordinate transfers on tuning only.
    for _ in range(2):
        for i in range(len(names)):
            candidates=[trial('weighted',mode,temps,w)]
            for f in (.1,.25,.5):
                ww=w*(1-f); ww[i]+=f; candidates.append(trial('weighted',mode,temps,ww))
            w=np.array(min(candidates,key=lambda r:r['tune_rmse'])['weights'])
    best=min(results,key=lambda r:r['tune_rmse']); chosen=[best]
    if mask is not None: chosen.append(trial('exclusion',best['mode'],best['temps'],best['weights'],True))
    for r in chosen:
        e=run(ev,r['mode'],r['temps'],r['weights'],r['exclude']); r.update(evaluation_rmse=e,equivalent_score=base.equivalent_score(e)); print('BEST',r,flush=True)
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(results).to_csv('artifacts/results/final_decoding_experiments.csv',index=False)
    with open('artifacts/results/final_decoding_config.json','w') as f: json.dump(dict(names=names,configs=chosen),f,indent=2)
    print('Validation only; test pair disjointness and permission remain unverified.',flush=True)
if __name__=='__main__': main()

