"""Fit a small antisymmetric residual on cached ensemble predictions."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data

@torch.no_grad()
def extract(df, mapping, cfg, gate, matrix):
    paths,a,b=base.prepare_rows(df)
    arr=ens.collect(paths,mapping,cfg['models'],cfg['tta'])
    chunks=[]
    for r in np.array_split(np.arange(len(df)),max(1,(len(df)+127)//128)):
        p=ens.batch(arr,a[r],cfg['temperature']); q=ens.batch(arr,b[r],cfg['temperature'])
        if gate is not None: u,v=gate(p),gate(q)
        else:
            w=torch.tensor(cfg['weights'],device=base.DEVICE,dtype=p.dtype)[None,:,None]; u,v=(p*w).sum(1),(q*w).sum(1)
        def side(x,z):
            t=z.topk(5); return torch.cat([ens.features(x),t.values,-(z*z.clamp_min(1e-12).log()).sum(1,keepdim=True)],1)
        s,t=side(p,u),side(q,v)
        mu=((u@matrix)*v).sum(1); var=(((u@(matrix**2))*v).sum(1)-mu**2).clamp_min(0).sqrt()
        hard=matrix[u.argmax(1),v.argmax(1)]
        cross=(p@matrix)@q.transpose(1,2)
        def pack(s,t,mu,hard,cross): return torch.cat([s,t,(mu[:,None]-5)/5,(hard[:,None]-5)/5,var[:,None]/5,(cross.flatten(1)-5)/5],1)
        chunks.append(torch.stack([pack(s,t,mu,hard,cross),pack(t,s,10-mu,10-hard,10-cross.transpose(1,2))],1).cpu())
    return torch.cat(chunks)

class Correction(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,1)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,baseline):
        z=self.net(x).squeeze(-1); return (baseline+(z[:,0]-z[:,1])/2).clamp(0,10)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--submit',action='store_true'); args=ap.parse_args()
    _,mapping=load_labeled_images(); ck=torch.load('models/checkpoints/best_combined_v4_config.pth',map_location='cpu',weights_only=False); cfg=ck['config']; gate=None
    if ck['gate_state'] is not None:
        gate=ens.Gate(len(cfg['models'])).to(base.DEVICE); gate.load_state_dict(ck['gate_state']); gate.eval()
    matrix=base.build_matchup_matrix(mapping)
    _,val=split_data(pd.read_csv('data/train.csv')); tune,ev=base.make_evaluation_split(val)
    # Extract the original full path set to reuse existing caches.
    x=extract(val,mapping,cfg,gate,matrix); m=len(cfg['models']); offset=2*(4*m+6); baseline=x[:,0,offset]*5+5; y=torch.tensor(val.result.to_numpy(),dtype=torch.float32)
    # Split tuning by image, dropping cross-partition rows.
    fitmask,checkmask=base.make_evaluation_split(val.loc[tune]); ti=np.flatnonzero(tune); fit=ti[fitmask]; check=ti[checkmask]; ei=np.flatnonzero(ev)
    def rmse(p,idx): return float(((p[idx]-y[idx])**2).mean().sqrt())
    print('Fit/check/eval:',len(fit),len(check),len(ei)); print('Baseline check/eval:',rmse(baseline,check),rmse(baseline,ei))
    torch.manual_seed(42); model=Correction(x.shape[-1]); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03); rng=np.random.default_rng(42); best=rmse(baseline,check); state=None; stale=0
    for epoch in range(1,41):
        model.train()
        for ix in np.array_split(rng.permutation(fit),max(1,len(fit)//128)):
            p=model(x[ix],baseline[ix]); loss=((p-y[ix])**2).mean()+.1*((p-baseline[ix])**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): score=rmse(model(x,baseline),check)
        print(f'Epoch {epoch}: check RMSE {score:.5f}',flush=True)
        if score<best: best=score; state={k:v.clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=6: break
    if state is None: print('No improvement on check split; keeping baseline.'); return
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): score=rmse(model(x,baseline),ei)
    print('Corrected evaluation RMSE:',score,'Equivalent score:',base.equivalent_score(score)); torch.save(state,'models/checkpoints/battle_correction.pth')
    if args.submit:
        test=pd.read_csv('data/test.csv'); sample=pd.read_csv('data/sample_submission.csv'); assert len(test)==len(sample) and sample.row_id.is_unique
        if 'row_id' in test: assert np.array_equal(test.row_id,sample.row_id)
        z=extract(test,mapping,cfg,gate,matrix)
        with torch.no_grad(): p=model(z,z[:,0,offset]*5+5).numpy()
        assert np.isfinite(p).all(); sample['result']=p; sample[['row_id','result']].to_csv('submissions/submission_battle_correction.csv',index=False)
if __name__=='__main__': main()

