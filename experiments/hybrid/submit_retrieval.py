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
    ap=argparse.ArgumentParser(); ap.add_argument('--per-class',type=int,default=32); ap.add_argument('--batch-size',type=int,default=64); args=ap.parse_args(); base.IMAGE_BATCH_SIZE=args.batch_size
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(dtype=np.int64); n=len(mapping)
    tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y); rng=np.random.default_rng(42)
    ref=np.concatenate([rng.permutation(tr[y[tr]==c])[:args.per_class] for c in range(n)])
    val=pd.read_csv('data/test.csv'); paths,a,b=base.prepare_rows(val)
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
    names=['v3','v4','v5']; rs=[]; qs=[]
    for name in names:
        rs.append(embeddings(name,rp,mapping,lambda s,e:images[ref[s:e]],args.batch_size)); qs.append(embeddings(name,paths,mapping,query_images,args.batch_size))
    del images
    matrix=base.build_matchup_matrix(mapping)
    labels=torch.tensor(y[ref],device=base.DEVICE)
    r=torch.cat([torch.from_numpy(z).to(base.DEVICE).float() for z in rs],1)/len(rs)**.5
    q=torch.cat([torch.from_numpy(z).float() for z in qs],1)/len(qs)**.5
    for start in range(0,len(q),64):
        z=q[start:start+64].to(base.DEVICE); sim=z@r.T
        m=torch.full((len(z),n),-1.,device=base.DEVICE)
        m.scatter_reduce_(1,labels.expand(len(z),-1),sim,reduce='amax',include_self=True)
        probs[start:start+len(z)].mul_(.9).add_((m/.025).softmax(1).cpu(),alpha=.1)
    del r,q
    out=[]
    for ix in np.array_split(np.arange(len(val)),max(1,(len(val)+255)//256)):
        u=probs[a[ix]].to(base.DEVICE); v=probs[b[ix]].to(base.DEVICE); out.append(((u@matrix)*v).sum(1).cpu().numpy())
    pred=np.concatenate(out); sample=pd.read_csv('data/sample_submission.csv'); assert len(sample)==len(val) and sample.row_id.is_unique
    if 'row_id' in val: assert np.array_equal(val.row_id,sample.row_id)
    assert np.isfinite(pred).all(); sample['result']=np.clip(pred,0,10); sample[['row_id','result']].to_csv('submissions/submission_retrieval.csv',index=False)
    print('Saved submissions/submission_retrieval.csv',flush=True)
if __name__=='__main__': main()

