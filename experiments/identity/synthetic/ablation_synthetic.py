"""Paired corruption ablation; no training or checkpoint writes."""
import argparse
import numpy as np
import torch
from scipy.ndimage import affine_transform
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2, DEVICE
from experiments.identity.inspect_preprocessing import load_image
from experiments.identity.synthetic.inspect_synthetic import clean, stats, synth
from experiments.identity.synthetic.evaluate_synthetic import predict

CENTER=np.array([15.5,15.5])
HARD=[16,63,99,119,237,307,524,590,706,770,812,920,921,925,993]
NAMES=['raw','reconstructed','small_rotation','full_rotation','scale_shift','noise','occlusion','all_original','all_adjusted']

def warp(f,a=0,s=1,shift=(0,0)):
    m=s*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return affine_transform(f,m,offset=CENTER-m@CENTER+np.asarray(shift),order=1,mode='constant',cval=0.)

def variants(x,params,rng):
    f=clean(x); bg,c,mad,extreme=params
    def render(g,noise=0):
        z=bg-c*g+noise
        return np.clip(z,0,255).astype(np.uint8)
    oc=f.copy(); ys,xs=np.where(oc>.65)
    if len(ys):
        j=rng.integers(len(ys)); y,z=ys[j],xs[j]; h,w=rng.integers(2,7,2)
        oc[max(0,y-h//2):min(32,y+(h+1)//2),max(0,z-w//2):min(32,z+(w+1)//2)]*=rng.uniform(0,.3)
    noise=rng.normal(0,mad/.6745,(32,32)); noisy=render(f,noise)
    mask=rng.random((32,32))<min(.06,extreme*.25); noisy[mask]=rng.choice([0,255],mask.sum())
    adj=params.copy(); adj[0]-=4; adj[2]*=1.25
    return [x,render(f),render(warp(f,rng.uniform(-np.pi/4,np.pi/4))),render(warp(f,rng.uniform(-np.pi,np.pi))),render(warp(f,s=rng.uniform(.85,1.2),shift=rng.uniform(-3,3,2))),noisy,render(oc),synth(f,params),synth(f,adj)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--classes',type=int,default=128); p.add_argument('--queries',type=int,default=8); args=p.parse_args()
    rng=np.random.default_rng(123); labeled,mapping=load_labeled_images()
    tr,va=train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    train=labeled.iloc[tr]; val=labeled.iloc[va]
    ids=[i for i in HARD if i in mapping]; remaining=sorted(set(mapping)-set(ids)); ids+=list(rng.choice(remaining,min(len(remaining),max(0,args.classes-len(ids))),replace=False))
    model=PokemonClassifierV2(len(mapping)).to(DEVICE); ck=torch.load('models/checkpoints/pokemon_classifier_v4.pth',map_location='cpu',weights_only=False); assert ck['id_to_class']==mapping; model.load_state_dict(ck['model_state_dict']); model.eval(); del ck
    results={k:[] for k in ('train_clean','validation')}
    for n,pid in enumerate(ids):
        refs=np.stack([load_image(p) for p in train[train.id==pid].image]); st=np.stack([stats(x) for x in refs]); order=np.argsort(st[:,1]/(st[:,2]+5))[::-1][:24]
        paths=val[val.id==pid].image.to_numpy(); q=min(args.queries,len(paths),len(order))
        for group,images in [('train_clean',refs[rng.choice(order,q,replace=False)]),('validation',[load_image(p) for p in rng.choice(paths,q,replace=False)])]:
            # Same image and sampled intensity parameters for every isolated condition.
            panels=[variants(x,st[rng.integers(len(st))],rng) for x in images]
            logits=predict(model,[x for row in panels for x in row]).reshape(q,len(NAMES),len(mapping))
            top=np.argsort(-logits,axis=2)[:,:,:5]; truth=mapping[pid]
            results[group].append((pid,top[:,:,0]==truth,(top==truth).any(2)))
        if (n+1)%16==0: print(f'Completed {n+1}/{len(ids)} classes',flush=True)
    for group,rows in results.items():
        for subset,rr in [('all',rows),('hard',[r for r in rows if r[0] in HARD]),('random',[r for r in rows if r[0] not in HARD])]:
            if not rr: continue
            a=np.concatenate([r[1] for r in rr]); b=np.concatenate([r[2] for r in rr]); print(f'\n{group} / {subset}: {len(a)} paired images')
            for j,name in enumerate(NAMES):
                base=0 if j==0 else 1
                print(f'{name:18s} acc={a[:,j].mean():.2%} top5={b[:,j].mean():.2%} delta_vs_reconstruction={(a[:,j].mean()-a[:,1].mean())*100:+.2f}pp fixed={(~a[:,base]&a[:,j]).sum()} lost={(a[:,base]&~a[:,j]).sum()}')
    print('\nIsolated transforms are compared to reconstructed, not raw. Full-generator conditions use independent random draws. No checkpoints changed.')
if __name__=='__main__': main()

