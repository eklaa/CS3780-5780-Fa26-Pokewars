"""Cached ensemble search and adaptive gating; no classifier retraining."""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2
from experiments.identity.train_classifier_v6 import PokemonClassifierV6
from experiments.hybrid.train_regression import split_data
NAMES=['v2','v3','v4','v5','v6','battle']
FILES={n:f'models/checkpoints/pokemon_classifier_{n}.pth' for n in NAMES}

def collect(paths,mapping,names,tta):
    out=[]
    for n in names:
        base.V2_PATH=FILES[n]
        ck=base.load_checkpoint(FILES[n]); assert ck['id_to_class']==mapping
        model=(PokemonClassifierV6 if n=='v6' else PokemonClassifierV2)(len(mapping)).to(base.DEVICE)
        model.load_state_dict(ck['model_state_dict']); model.eval(); del ck
        out.append(base.extract_outputs(model,paths,len(mapping),2,use_tta=tta))
        del model
    return out

def batch(arr,idx,t):
    return torch.stack([base.get_probabilities(x,idx,t) for x in arr],dim=1)

def features(p):
    top=p.topk(2,dim=-1).values
    mean=p.mean(1,keepdim=True)
    return torch.stack([top[:,:,0],top[:,:,0]-top[:,:,1],-(p*p.clamp_min(1e-12).log()).sum(-1)/7, (p*mean).sum(-1)],-1).flatten(1)

class Gate(nn.Module):
    def __init__(self,m):
        super().__init__(); self.net=nn.Sequential(nn.Linear(4*m,32),nn.GELU(),nn.Linear(32,m)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,p): return (p*self.net(features(p)).softmax(1)[:,:,None]).sum(1)

def fit_gate(arr,y,idx,t):
    torch.manual_seed(42); g=Gate(len(arr)).to(base.DEVICE); opt=torch.optim.AdamW(g.parameters(),lr=.002,weight_decay=.01); rng=np.random.default_rng(42)
    for _ in range(8):
        for ix in np.array_split(rng.permutation(idx),max(1,len(idx)//256)):
            p=batch(arr,ix,t); truth=torch.as_tensor(y[ix],device=base.DEVICE); q=g(p); loss=-q[torch.arange(len(ix),device=base.DEVICE),truth].clamp_min(1e-12).log().mean(); opt.zero_grad(); loss.backward(); opt.step()
    return g.eval()

@torch.no_grad()
def identity(arr,y,idx,t,g=None):
    correct=[]; tops=[]; loss=[]; each=[]
    for ix in np.array_split(idx,max(1,len(idx)//256)):
        p=batch(arr,ix,t); q=g(p) if g is not None else p.mean(1); truth=torch.as_tensor(y[ix],device=base.DEVICE); each.append((p.argmax(-1)==truth[:,None]).cpu().numpy()); correct.extend((q.argmax(-1)==truth).cpu().numpy()); tops.extend((q.topk(5).indices==truth[:,None]).any(1).cpu().numpy()); loss.extend(-q[torch.arange(len(ix),device=base.DEVICE),truth].clamp_min(1e-12).log().cpu().numpy())
    return np.mean(correct),np.mean(tops),np.mean(loss),np.concatenate(each)

@torch.no_grad()
def cross(arr,a,b,rows,t,matrix,g=None):
    # C[r,i,j] = expected score using model i for first image, j for second.
    chunks=[]; adaptive=[]
    for r in np.array_split(rows,max(1,(len(rows)+255)//256)):
        p=batch(arr,a[r],t); q=batch(arr,b[r],t); chunks.append(((p@matrix)@q.transpose(1,2)).cpu().numpy())
        if g is not None: adaptive.extend(((g(p)@matrix)*g(q)).sum(1).cpu().numpy())
    return np.concatenate(chunks),np.asarray(adaptive)

def pred(c,w): return np.einsum('rij,i,j->r',c,w,w,optimize=True)
def err(p,y): return float(np.sqrt(np.mean((p-y)**2)))
def optimize(c,y):
    m=c.shape[1]; start=np.ones(m)/m
    def fun(w): return np.mean((pred(c,w)-y)**2)
    def jac(w):
        d=np.einsum('rij,j->ri',c+c.transpose(0,2,1),w); return 2*((pred(c,w)-y)[:,None]*d).mean(0)
    r=minimize(fun,start,jac=jac,bounds=[(0,1)]*m,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(m)}],method='SLSQP',options={'maxiter':80,'ftol':1e-9}); return r.x if r.success else start

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--no-tta',action='store_true'); ap.add_argument('--submit',action='store_true'); args=ap.parse_args(); base.IMAGE_BATCH_SIZE=args.batch_size
    names=[n for n in NAMES if os.path.exists(FILES[n])]; assert len(names)>=2; print('Models:',names,flush=True)
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64); _,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels); paths=labeled.iloc[va].image.tolist(); y=labels[va]; fit,check=train_test_split(np.arange(len(y)),test_size=.4,random_state=17,stratify=y)
    gates={}; temps=(.5,.75,1.,1.25); modes=[False] if args.no_tta else [False,True]
    for tta in modes:
        arr=collect(paths,mapping,names,tta)
        acc,top,nll,correct=identity(arr,y,check,1.)
        print('TTA',tta,'individual',dict(zip(names,correct.mean(0))),'oracle',correct.any(1).mean(),'equal',acc,top,nll,flush=True)
        if 'v6' in names:
            j=names.index('v6'); print('V6 unique rescues:',(correct[:,j]&~np.delete(correct,j,axis=1).any(1)).sum())
        for t in temps:
            g=fit_gate(arr,y,fit,t); gates[tta,t]=g; print('Gate identity check',tta,t,identity(arr,y,check,t,g)[:3],flush=True)
        del arr
    _,val=split_data(pd.read_csv('data/train.csv')); paths,a,b=base.prepare_rows(val); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val)); target=val.result.to_numpy(); matrix=base.build_matchup_matrix(mapping); results=[]; best=None
    for tta in modes:
        arr=collect(paths,mapping,names,tta)
        for t in temps:
            c,adaptive=cross(arr,a,b,tune,t,matrix,gates[tta,t]); w=optimize(c,target[tune]); candidates=[('optimized',w),('equal',np.ones(len(names))/len(names)),('adaptive',None)]
            if 'v3' in names and 'v4' in names:
                z=np.zeros(len(names)); z[names.index('v3')]=z[names.index('v4')]=.5; candidates.append(('v3_v4',z))
            for i,n in enumerate(names): candidates.append((n,np.eye(len(names))[i]))
            for kind,w in candidates:
                score=err(adaptive if w is None else pred(c,w),target[tune]); rec=dict(kind=kind,tta=tta,temperature=t,weights=None if w is None else w.tolist(),tuning_rmse=score); results.append(rec); print(rec,flush=True)
                if best is None or score<best['tuning_rmse']: best=rec
        del arr
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(results).sort_values('tuning_rmse').to_csv('artifacts/results/ensemble_v4_experiments.csv',index=False)
    t=best['temperature']; tta=best['tta']; g=gates[tta,t] if best['kind']=='adaptive' else None; arr=collect(paths,mapping,names,tta); c,p=cross(arr,a,b,ev,t,matrix,g); e=err(p if g is not None else pred(c,np.asarray(best['weights'])),target[ev]); del arr
    best.update(models=names,evaluation_rmse=e,equivalent_score=base.equivalent_score(e)); print('BEST',best,flush=True)
    torch.save({'config':best,'gate_state':None if g is None else g.state_dict()},'models/checkpoints/best_combined_v4_config.pth')
    if args.submit:
        test=pd.read_csv('data/test.csv'); sample=pd.read_csv('data/sample_submission.csv'); assert len(test)==len(sample) and sample.row_id.is_unique
        if 'row_id' in test: assert np.array_equal(test.row_id.to_numpy(),sample.row_id.to_numpy())
        paths,a,b=base.prepare_rows(test); arr=collect(paths,mapping,names,tta); c,p=cross(arr,a,b,np.arange(len(test)),t,matrix,g); p=p if g is not None else pred(c,np.asarray(best['weights'])); assert np.isfinite(p).all(); sample['result']=np.clip(p,0,10); sample[['row_id','result']].to_csv('submissions/submission_combined_v4.csv',index=False); print('Saved submissions/submission_combined_v4.csv')
if __name__=='__main__': main()
