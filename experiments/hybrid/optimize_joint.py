"""Optimize geometric ensemble coefficients on tuning battles only, using existing caches."""
import argparse,json,os
import numpy as np
import pandas as pd
import torch
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid import evaluate_final_ensemble as ens
from experiments.hybrid import evaluate_decoding as dec
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data
from scipy.optimize import minimize

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='artifacts/results/final_decoding_config.json'); ap.add_argument('--output',default='artifacts/results/joint_decoding_config.json'); ap.add_argument('--maxiter',type=int,default=40); args=ap.parse_args()
    with open(args.config) as f: cfg=json.load(f)
    old=min((c for c in cfg['configs'] if not c['exclude']),key=lambda c:c['tune_rmse']); assert old['mode']=='geo'
    names=cfg['names']; active=np.flatnonzero(np.asarray(old['weights'])>0); names=[names[i] for i in active]
    initial=np.asarray(old['weights'])[active]/np.asarray(old['temps'])[active]
    _,mapping=load_labeled_images(); _,val=split_data(pd.read_csv('data/train.csv')); paths,a,b=base.prepare_rows(val); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val)); target=val.result.to_numpy(); matrix=base.build_matchup_matrix(mapping).float().detach().clone()
    arr=[]; original=base.TTA_ANGLES[:]; mode='v2_ttaTrue_preprocess1'
    try:
        for n in names:
            base.TTA_ANGLES=[0,-5,5] if ens.pretrained(n) else [0,-20,-10,10,20]
            path=os.path.join(base.CACHE_DIR,mode+'_'+base.cache_signature(paths,ens.FILES[n],mode)+'.npy')
            if not os.path.exists(path): raise FileNotFoundError('Missing validation cache: '+path)
            x=np.load(path,mmap_mode='r'); assert x.shape==(len(paths),len(mapping)); arr.append(x)
    finally: base.TTA_ANGLES=original
    # Stream batches to avoid holding all classifier outputs on the GPU.
    def objective(alpha,rows,grad=False):
        coeff=torch.tensor(alpha,dtype=torch.float32,device=matrix.device,requires_grad=grad); loss=0.; g=np.zeros(len(alpha))
        for start in range(0,len(rows),256):
            r=rows[start:start+256]; ix=np.concatenate([a[r],b[r]])
            x=torch.from_numpy(np.stack([z[ix] for z in arr]).astype(np.float32)).to(matrix.device)
            p=(x*coeff[:,None,None]).sum(0).softmax(-1); p1,p2=p.chunk(2); pred=((p1@matrix)*p2).sum(1)
            y=torch.as_tensor(target[r],dtype=torch.float32,device=matrix.device); l=(pred-y).square().sum()/len(rows); loss+=l.item()
            if grad: g+=torch.autograd.grad(l,coeff)[0].detach().cpu().numpy()
        return (loss,g) if grad else loss
    def fun(alpha):
        loss,g=objective(alpha,tune,True); print('Tune RMSE',np.sqrt(loss),'coefficients',np.round(alpha,4),flush=True); return loss,g
    baseline=np.sqrt(objective(initial,tune)); print('Baseline tuning',baseline,flush=True)
    result=minimize(fun,initial,jac=True,method='L-BFGS-B',bounds=[(0,5)]*len(initial),options={'maxiter':args.maxiter,'ftol':1e-9})
    alpha=result.x if np.isfinite(result.fun) and result.fun<baseline**2 and result.x.sum()>0 else initial
    # Equivalent config: normalized weights and common temperature.
    def config(alpha):
        w=alpha/alpha.sum(); t=1/alpha.sum(); return dict(group='joint',mode='geo',weights=w.tolist(),temps=[float(t)]*len(w),exclude=False)
    def predictions(c,rows):
        ids,inv=np.unique(np.concatenate([a[rows],b[rows]]),return_inverse=True); p=ens.posterior(arr,ids,c['temps'],c['weights'],'geo'); return dec.predict(p,inv[:len(rows)],inv[len(rows):],matrix)
    # Validate using the exact submission posterior implementation (including its probability floor).
    c0=dict(old,weights=np.asarray(old['weights'])[active].tolist(),temps=np.asarray(old['temps'])[active].tolist()); c=config(alpha)
    for candidate in (c0,c):
        for rows,key in ((tune,'tune_rmse'),(ev,'evaluation_rmse')): candidate[key]=float(np.sqrt(np.mean((predictions(candidate,rows)-target[rows])**2)))
        candidate['equivalent_score']=base.equivalent_score(candidate['evaluation_rmse']); print(candidate,flush=True)
    chosen=min((c0,c),key=lambda z:z['tune_rmse']); print('Selected on tuning only:',chosen,flush=True)
    os.makedirs(os.path.dirname(args.output) or '.',exist_ok=True)
    with open(args.output+'.tmp','w') as f: json.dump(dict(names=names,configs=[chosen]),f,indent=2)
    os.replace(args.output+'.tmp',args.output)
    print('Saved',args.output,'optimizer status:',result.message,flush=True)
if __name__=='__main__': main()
