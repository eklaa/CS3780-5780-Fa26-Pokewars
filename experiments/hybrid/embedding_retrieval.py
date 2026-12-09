import argparse
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, build_image_cache, DEVICE

def main():
    p=argparse.ArgumentParser(); p.add_argument('--per-class',type=int,default=32); p.add_argument('--queries',type=int,default=4096); p.add_argument('--batch-size',type=int,default=64); args=p.parse_args()
    labeled,mapping=load_labeled_images(); y=labeled.label.to_numpy(dtype=np.int64); n=len(mapping)
    tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y)
    rng=np.random.default_rng(42); ref=np.concatenate([rng.permutation(tr[y[tr]==c])[:args.per_class] for c in range(n)]); q=rng.permutation(va)[:args.queries]
    assert not np.intersect1d(ref,q).size
    images=build_image_cache(labeled); model=PokemonClassifierV2(n).to(DEVICE).eval(); ck=torch.load('models/checkpoints/pokemon_classifier_v4.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping; model.load_state_dict(ck['model_state_dict']); del ck
    @torch.inference_mode()
    def extract(idx):
        zz=[]; pp=[]
        for s in range(0,len(idx),args.batch_size):
            x=torch.from_numpy(images[idx[s:s+args.batch_size]]).to(DEVICE).float()/127.5-1
            z=model.encoder(model.pool(model.features(model.stem(x)))); zz.append(F.normalize(z.float(),dim=1).cpu()); pp.append(model.classifier(z).float().cpu())
            if s%(args.batch_size*50)==0: print('Extracted',min(s+args.batch_size,len(idx)), '/',len(idx),flush=True)
        return torch.cat(zz),torch.cat(pp)
    r,_=extract(ref); z,logits=extract(q); del model,images
    r=r.to(DEVICE); labels=torch.tensor(y[ref],device=DEVICE); truth=torch.tensor(y[q]); base=logits.softmax(1)
    def report(name,p):
        pred=p.argmax(1); correct=pred==truth; old=base.argmax(1)==truth
        print(f'{name:32s} acc={correct.float().mean():.2%} top5={(p.topk(5,dim=1).indices==truth[:,None]).any(1).float().mean():.2%} fixed={(correct&~old).sum()} corrupted={(~correct&old).sum()}',flush=True)
    print(f'References={len(ref)} Queries={len(q)} Classes={n}'); report('Classifier',base)
    proto=torch.zeros(n,r.shape[1],device=DEVICE); proto.index_add_(0,labels,r); proto=F.normalize(proto,dim=1)
    sims=[]; neighbors=[]; classmax=[]; protos=[]
    for a in z.split(128):
        a=a.to(DEVICE); sim=a@r.T; v,i=sim.topk(min(50,len(ref)),dim=1); sims.append(v.cpu()); neighbors.append(labels[i].cpu()); m=torch.full((len(a),n),-1.,device=DEVICE); m.scatter_reduce_(1,labels.expand(len(a),-1),sim,reduce='amax',include_self=True); classmax.append(m.cpu()); protos.append((a@proto.T).cpu())
    sims=torch.cat(sims); neighbors=torch.cat(neighbors); classmax=torch.cat(classmax); protos=torch.cat(protos)
    report('Class prototype',protos); report('Nearest class exemplar',classmax)
    for k in (1,3,5,10,20,50):
        k=min(k,sims.shape[1]); votes=torch.zeros(len(q),n); votes.scatter_add_(1,neighbors[:,:k],(sims[:,:k]/.05).softmax(1)); report(f'Weighted kNN {k}',votes)
    for t in (.025,.05,.1):
        for name,score in [('prototype',protos),('exemplar',classmax)]:
            retrieval=(score/t).softmax(1)
            for w in (.1,.25,.5): report(f'{name} T={t} w={w}',(1-w)*base+w*retrieval)
    print('Pilot only: configurations compared on same held-out queries; confirm winner on a separate split before use.')
if __name__=='__main__': main()
