"""Evaluate joint embedding retrieval on existing battle tuning/evaluation splits."""
import argparse, hashlib, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v4 as ens
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, build_image_cache, preprocess_v2
from experiments.identity.train_classifier_v6 import PokemonClassifierV6
from experiments.hybrid.train_regression import split_data

@torch.inference_mode()
def embeddings(name, paths, mapping, get_images, bs):
    ckpath=ens.FILES[name]
    h=hashlib.sha256()
    with open(ckpath,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''): h.update(chunk)
    h.update('\n'.join(paths).encode()); h.update(b'embedding_raw_v1')
    os.makedirs('artifacts/cache/retrieval',exist_ok=True)
    cache=f'artifacts/cache/retrieval/retrieval_{name}_{h.hexdigest()[:20]}.npy'
    if os.path.exists(cache): return np.load(cache)
    ck=base.load_checkpoint(ckpath); assert ck['id_to_class']==mapping
    model=(PokemonClassifierV6 if name=='v6' else PokemonClassifierV2)(len(mapping)).to(base.DEVICE); model.load_state_dict(ck['model_state_dict']); model.eval(); del ck
    out=[]
    for s in range(0,len(paths),bs):
        x=torch.from_numpy(get_images(s,min(s+bs,len(paths)))).to(base.DEVICE).float()/127.5-1
        if name=='v6':
            z=model.stem(x).flatten(2).transpose(1,2)+model.pos
            for block in model.blocks: z=block(z)
            z=model.norm(z); z=model.head[:-1](torch.cat([z.mean(1),z.amax(1)],1))
        else: z=model.encoder(model.pool(model.features(model.stem(x))))
        out.append(F.normalize(z.float(),dim=1).cpu().numpy().astype(np.float16))
        if s%(bs*100)==0: print(name,'embedded',min(s+bs,len(paths)),'/',len(paths),flush=True)
    result=np.concatenate(out); np.save(cache,result); return result

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--per-class',type=int,default=64); ap.add_argument('--batch-size',type=int,default=64); args=ap.parse_args(); base.IMAGE_BATCH_SIZE=args.batch_size
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(dtype=np.int64); n=len(mapping)
    tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y); rng=np.random.default_rng(42)
    ref=np.concatenate([rng.permutation(tr[y[tr]==c])[:args.per_class] for c in range(n)])
    _,val=split_data(pd.read_csv('data/train.csv')); tune,ev=map(np.flatnonzero,base.make_evaluation_split(val)); paths,a,b=base.prepare_rows(val); target=val.result.to_numpy()
    rp=labeled.iloc[ref].image.tolist(); assert not set(rp)&set(paths), 'Reference/query overlap'
    images=build_image_cache(labeled); lookup=dict(zip(labeled.image,range(len(labeled))))
    def query_images(s,e): return np.stack([images[lookup[p]] if p in lookup else preprocess_v2(p) for p in paths[s:e]])
    ck=torch.load('models/checkpoints/best_combined_v4_config.pth',map_location='cpu',weights_only=False); cfg=ck['config']; gate=None
    if ck['gate_state'] is not None:
        gate=ens.Gate(len(cfg['models'])).to(base.DEVICE); gate.load_state_dict(ck['gate_state']); gate.eval()
    arr=ens.collect(paths,mapping,cfg['models'],cfg['tta']); probs=[]
    for ix in np.array_split(np.arange(len(paths)),max(1,(len(paths)+255)//256)):
        p=ens.batch(arr,ix,cfg['temperature']); q=gate(p) if gate is not None else (p*torch.tensor(cfg['weights'],device=base.DEVICE,dtype=p.dtype)[None,:,None]).sum(1); probs.append(q.cpu())
    probs=torch.cat(probs); del arr
    names=['v3','v4','v5','v6']; rs=[]; qs=[]
    for name in names:
        rs.append(embeddings(name,rp,mapping,lambda s,e:images[ref[s:e]],args.batch_size)); qs.append(embeddings(name,paths,mapping,query_images,args.batch_size))
    del images
    matrix=base.build_matchup_matrix(mapping)
    def score(p,rows):
        out=[]
        for ix in np.array_split(rows,max(1,(len(rows)+255)//256)):
            u=p[a[ix]].to(base.DEVICE); v=p[b[ix]].to(base.DEVICE); out.append(((u@matrix)*v).sum(1).cpu().numpy())
        return ens.err(np.concatenate(out),target[rows])
    baseline=score(probs,tune); print('Baseline tuning',baseline,flush=True); best=(baseline,None); records=[]
    labels=torch.tensor(y[ref],device=base.DEVICE)
    for group in [(1,), (0,1,2), (0,1,2,3)]:
        r=torch.cat([torch.from_numpy(rs[i]).to(base.DEVICE).float() for i in group],1)/len(group)**.5
        q=torch.cat([torch.from_numpy(qs[i]).float() for i in group],1)/len(group)**.5
        scores=[]
        for z in q.split(64):
            sim=z.to(base.DEVICE)@r.T; m=torch.full((len(z),n),-1.,device=base.DEVICE); m.scatter_reduce_(1,labels.expand(len(z),-1),sim,reduce='amax',include_self=True); scores.append(m.cpu())
        scores=torch.cat(scores); del r,q
        for t in (.015,.025,.05,.1):
            retrieval=(scores/t).softmax(1)
            for w in (.05,.1,.25,.5):
                p=(1-w)*probs+w*retrieval; e=score(p,tune); rec=dict(models='+'.join(names[i] for i in group),temperature=t,weight=w,tuning_rmse=e); records.append(rec); print(rec,flush=True)
                if e<best[0]: best=(e,rec); winner=p
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(records).to_csv('artifacts/results/ensemble_retrieval_results.csv',index=False)
    e0=score(probs,ev); e=score(winner,ev) if best[1] is not None else e0
    print('BEST',best,'baseline evaluation',e0,'retrieval evaluation',e,'equivalent score',base.equivalent_score(e),flush=True)
if __name__=='__main__': main()

