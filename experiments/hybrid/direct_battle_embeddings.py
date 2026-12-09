"""Frozen V4 features -> learned battle embeddings; held-out battle evaluation."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid.ensemble_retrieval import embeddings
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import build_image_cache, preprocess_v2
from experiments.hybrid.train_regression import split_data
from experiments.matchup.train_small_ids import AdvancedMLP

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--batch-size',type=int,default=64); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--battle-epochs',type=int,default=12); args=ap.parse_args()
    torch.manual_seed(42); rng=np.random.default_rng(42); device=base.DEVICE
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64); n=len(mapping)
    tr,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    train,val=split_data(pd.read_csv('data/train.csv')); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val))
    # Only unlabeled training battles: no reuse of identity validation images.
    train=train[train.pokemon_id1.isna() & train.pokemon_id2.isna()].reset_index(drop=True)
    lp=labeled.image.tolist(); tp,ta,tb=base.prepare_rows(train); vp,a,b=base.prepare_rows(val)
    assert not set(tp)&set(vp) and not set(lp)&set(vp)
    images=build_image_cache(labeled)
    def get_extra(paths,s,e): return np.stack([preprocess_v2(p) for p in paths[s:e]])
    def tensor(x): return torch.from_numpy(x).float()
    X=tensor(embeddings('v4',lp,mapping,lambda s,e:images[s:e],args.batch_size)); del images
    V=tensor(embeddings('v4',vp,mapping,lambda s,e:get_extra(vp,s,e),args.batch_size))
    T=tensor(embeddings('v4',tp,mapping,lambda s,e:get_extra(tp,s,e),args.batch_size))
    y=torch.tensor(train.result.to_numpy(),dtype=torch.float32); vy=val.result.to_numpy()
    cfg=base.load_checkpoint(base.ENSEMBLE_PATH); heads=[]; targets=[]; weights=[]
    for path,w in zip(cfg['checkpoint_paths'],cfg['weights']):
        if not w: continue
        ck=base.load_checkpoint(path); h=AdvancedMLP(n,ck['embedding_dim'],antisymmetric=True).to(device); h.load_state_dict(ck['model_state_dict']); h.eval(); h.requires_grad_(False)
        remap=[ck['id_to_class'][pid] for pid in sorted(mapping,key=mapping.get)]; targets.append(h.embedding.weight[remap].detach().cpu()); heads.append(h); weights.append(w)
    dims=[z.shape[1] for z in targets]; E=torch.cat(targets,1); mean=E.mean(0); std=E.std(0).clamp_min(1e-5); Z=(E-mean)/std; mean=mean.to(device); std=std.to(device)
    model=nn.Sequential(nn.Linear(X.shape[1],512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,sum(dims))).to(device)
    def battle(u,v):
        u=(u*std+mean).split(dims,1); v=(v*std+mean).split(dims,1)
        return sum(w*10*torch.sigmoid((h.raw_score(i,j)-h.raw_score(j,i)).reshape(-1)) for h,w,i,j in zip(heads,weights,u,v))
    @torch.no_grad()
    def predict():
        model.eval(); z=torch.cat([model(q.to(device)).cpu() for q in V.split(512)]); return torch.cat([battle(z[a[ix]].to(device),z[b[ix]].to(device)).cpu() for ix in np.array_split(np.arange(len(val)),max(1,(len(val)+511)//512))]).numpy()
    def rmse(p,ix): return float(np.sqrt(np.mean((p[ix]-vy[ix])**2)))
    opt=torch.optim.AdamW(model.parameters(),lr=.001); best=float('inf'); state=None
    for epoch in range(args.epochs):
        model.train()
        for ix in np.array_split(rng.permutation(tr),max(1,len(tr)//512)):
            loss=(model(X[ix].to(device))-Z[labels[ix]].to(device)).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): loss=float(torch.cat([(model(X[ix].to(device))-Z[labels[ix]].to(device)).square().mean(1).cpu() for ix in np.array_split(va,48)]).mean())
        p=predict(); print('Embedding epoch',epoch+1,'identity MSE',loss,'battle tuning RMSE',rmse(p,tune),flush=True)
        if rmse(p,tune)<best: best=rmse(p,tune); state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); opt=torch.optim.AdamW(model.parameters(),lr=.0002)
    for epoch in range(args.battle_epochs):
        model.train()
        for ix in np.array_split(rng.permutation(len(train)),max(1,len(train)//256)):
            p=battle(model(T[ta[ix]].to(device)),model(T[tb[ix]].to(device))); j=rng.choice(tr,len(ix)); anchor=(model(X[j].to(device))-Z[labels[j]].to(device)).square().mean(); loss=(p-y[ix].to(device)).square().mean()+anchor; opt.zero_grad(); loss.backward(); opt.step()
        p=predict(); e=rmse(p,tune); print('Battle epoch',epoch+1,'tuning RMSE',e,flush=True)
        if e<best: best=e; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); p=predict(); print('Direct evaluation RMSE',rmse(p,ev))
    ck=torch.load('models/checkpoints/best_combined_v4_config.pth',map_location='cpu',weights_only=False); c=ck['config']; gate=None
    if ck['gate_state'] is not None: gate=ens.Gate(len(c['models'])).to(device); gate.load_state_dict(ck['gate_state']); gate.eval()
    arr=ens.collect(vp,mapping,c['models'],c['tta']); matrix=base.build_matchup_matrix(mapping); out=[]
    with torch.no_grad():
        for ix in np.array_split(np.arange(len(val)),max(1,(len(val)+127)//128)):
            def prob(ids):
                q=ens.batch(arr,ids,c['temperature']); return gate(q) if gate is not None else (q*torch.tensor(c['weights'],device=device,dtype=q.dtype)[None,:,None]).sum(1)
            out.append(((prob(a[ix])@matrix)*prob(b[ix])).sum(1).cpu().numpy())
    baseline=np.concatenate(out); ws=[0,.05,.1,.2,.35,.5,1]; w=min(ws,key=lambda w:rmse((1-w)*baseline+w*p,tune)); result=(1-w)*baseline+w*p
    print('Baseline evaluation',rmse(baseline,ev),'Best blend weight',w,'Blended evaluation',rmse(result,ev),'Equivalent score',base.equivalent_score(rmse(result,ev)))
    torch.save({'state':state,'mean':mean.cpu(),'std':std.cpu(),'dims':dims,'weight':w},'models/checkpoints/direct_battle_embeddings.pth')
if __name__=='__main__': main()

