"""Cache-only confidence-dependent posterior and antisymmetric score calibration."""
import argparse,json,os
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid import evaluate_final_ensemble as ens
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data


def load_cache(paths,names,nclass):
    arr=[]; original=base.TTA_ANGLES[:]; mode='v2_ttaTrue_preprocess1'
    try:
        for n in names:
            base.TTA_ANGLES=[0,-5,5] if ens.pretrained(n) else [0,-20,-10,10,20]
            path=os.path.join(base.CACHE_DIR,mode+'_'+base.cache_signature(paths,ens.FILES[n],mode)+'.npy')
            x=np.load(path,mmap_mode='r'); assert x.shape==(len(paths),nclass); arr.append(x)
    finally: base.TTA_ANGLES=original
    return arr

@torch.no_grad()
def features(arr,a,b,rows,c,matrix):
    out=[]
    for start in range(0,len(rows),256):
        r=rows[start:start+256]; ids,inv=np.unique(np.concatenate([a[r],b[r]]),return_inverse=True)
        p=torch.from_numpy(ens.posterior(arr,ids,c['temps'],c['weights'],c['mode'])).to(matrix.device)
        conf=p.max(1).values; ia=inv[:len(r)]; ib=inv[len(r):]
        ia=torch.as_tensor(ia,device=p.device); ib=torch.as_tensor(ib,device=p.device)
        ca,cb=conf[ia],conf[ib]; lo=torch.minimum(ca,cb); hi=torch.maximum(ca,cb)
        cols=[lo,hi]
        for power in (1.,.7,1.4,2.):
            q=p.pow(power); q=q/q.sum(1,keepdim=True)
            cols.append(((q[ia]@matrix)*q[ib]).sum(1))
        out.append(torch.stack(cols,1).cpu().numpy())
        if start%8192==0: print('Features',min(start+256,len(rows)),'/',len(rows),flush=True)
    return np.concatenate(out)

def design(f,kind):
    lo,hi=f[:,0],f[:,1]; z=(f[:,2]-5)/5
    if kind=='score': return np.column_stack([z,z**3])
    return np.column_stack([z,z**3,z*(1-lo),z*(1-hi),z**3*(1-lo), *((f[:,j]-f[:,2])/5 for j in (3,4,5)), *((f[:,j]-f[:,2])/5*(1-lo) for j in (3,4,5))])

def predict(f,kind,beta):
    if kind=='baseline': return f[:,2]
    return np.clip(5+5*(design(f,kind)@beta),0,10)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',default='artifacts/results/joint_decoding_config.json'); ap.add_argument('--calibration',default='artifacts/results/final_calibration.json'); ap.add_argument('--submit',action='store_true'); ap.add_argument('--output',default='submissions/submission_calibrated.csv'); args=ap.parse_args()
    with open(args.config) as f: cfg=json.load(f)
    c=min((x for x in cfg['configs'] if not x['exclude']),key=lambda x:x['tune_rmse']); active=np.asarray(c['weights'])>0; names=[n for n,k in zip(cfg['names'],active) if k]; c=dict(c,weights=np.asarray(c['weights'])[active].tolist(),temps=np.asarray(c['temps'])[active].tolist())
    _,mapping=load_labeled_images(); matrix=base.build_matchup_matrix(mapping)
    if args.submit:
        with open(args.calibration) as f: fit=json.load(f)
        assert fit['names']==names and fit['ensemble']==c,'Ensemble config changed since calibration'
        df=pd.read_csv('data/test.csv'); paths,a,b=base.prepare_rows(df); arr=load_cache(paths,names,len(mapping)); f=features(arr,a,b,np.arange(len(df)),c,matrix); pred=predict(f,fit['kind'],np.asarray(fit['beta']))
        sample=pd.read_csv('data/sample_submission.csv'); assert len(sample)==len(df) and sample.row_id.is_unique
        if 'row_id' in df: assert np.array_equal(df.row_id.to_numpy(),sample.row_id.to_numpy())
        assert np.isfinite(pred).all(); sample['result']=pred; os.makedirs(os.path.dirname(args.output) or '.',exist_ok=True); sample[['row_id','result']].to_csv(args.output+'.tmp',index=False); os.replace(args.output+'.tmp',args.output); print('Saved',args.output); return
    _,df=split_data(pd.read_csv('data/train.csv')); paths,a,b=base.prepare_rows(df); tune,ev=map(np.flatnonzero,base.make_evaluation_split(df)); arr=load_cache(paths,names,len(mapping)); ft=features(arr,a,b,tune,c,matrix); fe=features(arr,a,b,ev,c,matrix); yt=df.result.to_numpy()[tune]; ye=df.result.to_numpy()[ev]
    candidates=[('baseline',np.array([]))]
    for kind in ('score','confidence'):
        X=design(ft,kind); init=np.zeros(X.shape[1]); init[0]=1
        # Mild shrinkage toward the original decoder; fit only tuning battles.
        beta=least_squares(lambda b: np.r_[predict(ft,kind,b)-yt,np.sqrt(len(yt)*.002)*(b-init)],init,max_nfev=100).x
        candidates.append((kind,beta))
    def rmse(f,y,k,b): return float(np.sqrt(np.mean((predict(f,k,b)-y)**2)))
    for k,b in candidates:
        t,e=rmse(ft,yt,k,b),rmse(fe,ye,k,b); print(k,'tune',t,'eval',e,'score',base.equivalent_score(e),'beta',b,flush=True)
    k,b=min(candidates,key=lambda kb:rmse(ft,yt,*kb)); print('Selected on tuning:',k,flush=True)
    os.makedirs(os.path.dirname(args.calibration) or '.',exist_ok=True)
    with open(args.calibration,'w') as f: json.dump(dict(names=names,ensemble=c,kind=k,beta=b.tolist()),f,indent=2)

if __name__=='__main__': main()
