"""Compare V4 on real validation and training-reference synthetic images."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, DEVICE
from experiments.identity.inspect_preprocessing import load_image, preprocess_versions
from experiments.identity.synthetic.inspect_synthetic import clean, stats, synth
import argparse

@torch.inference_mode()
def predict(model, raw):
    outputs=[]
    for start in range(0,len(raw),64):
        batch=[]
        for x in raw[start:start+64]:
            v=preprocess_versions(x)
            batch.append(np.stack([v[i] for i in (0,1,2,4,5)]))
        x=torch.from_numpy(np.stack(batch)).to(DEVICE).float()/127.5-1
        outputs.append(model(x).float().cpu().numpy())
    return np.concatenate(outputs)

def report(name,z,y):
    order=np.argsort(-z,axis=1)[:,:5]
    print(f'{name}: accuracy={(order[:,0]==y).mean():.2%} top5={(order==y[:,None]).any(1).mean():.2%}',flush=True)
    return order[:,0]==y

def main():
    p=argparse.ArgumentParser(); p.add_argument('--classes',type=int,default=128); p.add_argument('--queries',type=int,default=12); args=p.parse_args()
    rng=np.random.default_rng(123); labeled,mapping=load_labeled_images()
    tr,va=train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    train=labeled.iloc[tr]; val=labeled.iloc[va]
    hard=[16,63,99,119,237,307,524,590,706,770,812,920,921,925,993]
    ids=[i for i in hard if i in mapping]; remaining=sorted(set(mapping)-set(ids)); ids+=list(rng.choice(remaining,min(len(remaining),max(0,args.classes-len(ids))),replace=False))
    model=PokemonClassifierV2(len(mapping)).to(DEVICE); ck=torch.load('models/checkpoints/pokemon_classifier_v4.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping; model.load_state_dict(ck['model_state_dict']); model.eval()
    results=[]; allstats=[[],[],[]]
    for n,pid in enumerate(ids):
        refs=np.stack([load_image(p) for p in train[train.id==pid].image]); st=np.stack([stats(x) for x in refs]); order=np.argsort(st[:,1]/(st[:,2]+5))[::-1][:24]; bank=[clean(refs[i]) for i in order]
        paths=val[val.id==pid].image.to_numpy(); q=min(args.queries,len(paths)); real=[load_image(p) for p in rng.choice(paths,q,replace=False)]
        fake=[]; adjusted=[]
        for _ in range(q):
            ref=bank[rng.integers(len(bank))]; params=st[rng.integers(len(st))].copy(); fake.append(synth(ref,params)); params[0]-=4; params[2]*=1.25; adjusted.append(synth(ref,params))
        y=np.full(q,mapping[pid]); zs=[predict(model,x) for x in (real,fake,adjusted)]; results.append((pid,y,*zs))
        for dest,imgs in zip(allstats,(real,fake,adjusted)): dest.extend(stats(x) for x in imgs)
        if (n+1)%16==0: print(f'Completed {n+1}/{len(ids)} classes',flush=True)
    for name,subset in [('All',results),('Hard', [r for r in results if r[0] in hard]),('Random',[r for r in results if r[0] not in hard])]:
        if not subset: continue
        y=np.concatenate([r[1] for r in subset]); print(f'\n{name}: {len(y)} queries per condition; all {len(mapping)} output classes')
        for j,label in enumerate(('Real validation','Original synthetic','Adjusted synthetic'),2): report(label,np.concatenate([r[j] for r in subset]),y)
    print('\nMedian statistics (background, contrast, MAD, clipped fraction):')
    for name,s in zip(('Real','Original synthetic','Adjusted synthetic'),allstats): print(name,np.round(np.median(s,axis=0),4))
    print('\nWorst adjusted synthetic classes (ID, real accuracy, synthetic accuracy):')
    rows=[(pid,(a.argmax(1)==y).mean(),(c.argmax(1)==y).mean()) for pid,y,a,b,c in results]
    for row in sorted(rows,key=lambda r:r[2]-r[1])[:15]: print(row)
if __name__=='__main__': main()
