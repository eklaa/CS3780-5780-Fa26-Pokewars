"""Inference-only rotation TTA pilot; leaves existing checkpoints untouched."""
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid.combined_model_v3 import FILES, outputs
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, preprocess_v2
from experiments.hybrid.train_regression import split_data

MODES={'four':(0,90,180,270),'eight':tuple(range(0,360,45))}
@torch.inference_mode()
def wide(paths,mapping,name,batch):
    ck=base.load_checkpoint(FILES[name]); assert ck['id_to_class']==mapping
    model=PokemonClassifierV2(len(mapping)).to(base.DEVICE); model.load_state_dict(ck['model_state_dict']); model.eval(); del ck
    out={k:np.empty((len(paths),len(mapping)),np.float16) for k in ('four','eight','weighted')}
    for s in range(0,len(paths),batch):
        e=min(s+batch,len(paths)); x=torch.from_numpy(np.stack([preprocess_v2(p) for p in paths[s:e]])).to(base.DEVICE).float()/127.5-1
        views=[]
        for angle in MODES['eight']:
            z=torch.rot90(x,angle//90,(-2,-1)) if angle%90==0 else base.rotate_batch(x,-angle)
            with torch.autocast(device_type=base.DEVICE.type,enabled=base.USE_AMP): logits=model(z)
            views.append(logits.float().softmax(1))
        p=torch.stack(views); w=p.amax(2).square(); weighted=(p*w[:,:,None]).sum(0)/w.sum(0)[:,None].clamp_min(1e-12)
        for k,q in [('four',p[::2].mean(0)),('eight',p.mean(0)),('weighted',weighted)]: out[k][s:e]=q.clamp_min(1e-12).log().cpu().numpy()
        if s%(batch*50)==0 or e==len(paths): print(name,e,'/',len(paths),flush=True)
    return out

def collect(paths,mapping,name,batch):
    return {'raw':outputs(name,paths,mapping,False),'small':outputs(name,paths,mapping,True),**wide(paths,mapping,name,batch)}

def probs(arr,idx,t): return torch.as_tensor(np.asarray(arr[idx]),device=base.DEVICE).float().div(t).softmax(1)
@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--identity-samples',type=int,default=4096); ap.add_argument('--ensemble',action='store_true'); args=ap.parse_args(); base.IMAGE_BATCH_SIZE=args.batch_size
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(); _,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y); va=np.random.default_rng(42).choice(va,min(len(va),args.identity_samples),replace=False); paths=labeled.iloc[va].image.tolist()
    names=['v4','v3'] if args.ensemble else ['v4']; modes=['raw','small','four','eight','weighted']; cache=[collect(paths,mapping,n,args.batch_size) for n in names]
    for mode in modes:
        correct=top=0
        for s in range(0,len(va),512):
            idx=np.arange(s,min(s+512,len(va))); p=sum(probs(c[mode],idx,.75) for c in cache)/len(cache); truth=torch.as_tensor(y[va[idx]],device=base.DEVICE); correct+=(p.argmax(1)==truth).sum().item(); top+=(p.topk(5).indices==truth[:,None]).any(1).sum().item()
        print(f'{mode}: identity accuracy={correct/len(va):.2%} top5={top/len(va):.2%}')
    del cache
    _,val=split_data(pd.read_csv('data/train.csv')); paths,a,b=base.prepare_rows(val); tune,ev=base.make_evaluation_split(val); target=val.result.to_numpy(); cache=[collect(paths,mapping,n,args.batch_size) for n in names]; matrix=base.build_matchup_matrix(mapping)
    def score(mode,t,rows):
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows)
        pred=[]
        for s in range(0,len(rows),512):
            r=rows[s:s+512]; p=sum(probs(c[mode],a[r],t) for c in cache)/len(cache); q=sum(probs(c[mode],b[r],t) for c in cache)/len(cache); pred.extend(((p@matrix)*q).sum(1).cpu().numpy())
        return float(np.sqrt(np.mean((np.asarray(pred)-target[rows])**2)))
    results=[]
    for mode in modes:
        for t in (.5,.75,1.):
            err=score(mode,t,tune); results.append((err,mode,t)); print(f'{mode} T={t}: tuning RMSE={err:.5f}',flush=True)
    err,mode,t=min(results); e=score(mode,t,ev); print('BEST',names,mode,t,'tuning',err,'evaluation',e,'equivalent score',base.equivalent_score(e)); print('No checkpoints changed.')
if __name__=='__main__': main()

