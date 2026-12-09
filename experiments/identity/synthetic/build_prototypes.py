"""Small, CPU-only silhouette reconstruction pilot; no validation images used in prototypes."""
import argparse
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter, affine_transform
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.inspect_preprocessing import load_image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=32
CENTER=np.array([15.5,15.5])

def prepare(raw):
    x=gaussian_filter(median_filter(raw.astype(np.float32),3),.55)
    border=np.concatenate([x[0],x[-1],x[:,0],x[:,-1]])
    bg=np.percentile(border,75)
    contrast=max(bg-np.percentile(x,10),1.)
    f=np.clip((bg-x)/contrast,0,1)
    w=np.maximum(f-.35,0)**2
    mass=w.sum()
    if mass<1e-5: return f,0.
    yy,xx=np.indices(f.shape); center=np.array([(yy*w).sum(),(xx*w).sum()])/mass
    radius=np.sqrt((w*((yy-center[0])**2+(xx-center[1])**2)).sum()/mass)
    scale=np.clip(radius/7.,.45,1.8)
    f=affine_transform(f,np.eye(2)*scale,offset=center-scale*CENTER,order=1,mode='constant',cval=0.)
    quality=contrast/(np.median(np.abs(raw.astype(float)-median_filter(raw,3)))+5)
    return f.astype(np.float32),quality

def variants(x,step=15):
    out=[]
    for angle in range(0,360,step):
        a=np.deg2rad(angle); r=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        for scale in (.85,1.,1.15):
            m=r*scale
            out.append(affine_transform(x,m,offset=CENTER-m@CENTER,order=1,mode='constant',cval=0.))
    return np.asarray(out,dtype=np.float32)

def distances(v,p):
    # Cap large residuals to reduce the influence of missing patches.
    return np.minimum((v-p)**2,.25).mean(axis=(-1,-2))

def reconstruct(images,qualities):
    order=np.argsort(qualities)[::-1]; seed=images[order[0]]
    bank=[variants(images[i]) for i in order]
    p=seed.copy()
    for _ in range(3):
        aligned=np.stack([v[distances(v,p).argmin()] for v in bank])
        p=np.median(aligned,axis=0).astype(np.float32)
    return p,aligned

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--random-classes',type=int,default=8); ap.add_argument('--references',type=int,default=48); ap.add_argument('--queries',type=int,default=12); args=ap.parse_args()
    rng=np.random.default_rng(123); out=Path('artifacts/synthetic/prototype_pilot'); out.mkdir(parents=True,exist_ok=True)
    labeled,_=load_labeled_images(); tr,va=train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    train=labeled.iloc[tr]; val=labeled.iloc[va]; hard=[63,770,99,993,119,706,237,524,307,812,590,925,920,921]
    other=sorted(set(train.id)-set(hard)); random_ids=list(rng.choice(other,args.random_classes,replace=False)); ids=hard+random_ids
    prototypes=[]; queries=[]; truths=[]
    for pid in ids:
        refs=[prepare(load_image(p)) for p in train[train.id==pid].image]
        refs.sort(key=lambda t:t[1],reverse=True); refs=refs[:args.references]
        p,aligned=reconstruct(np.stack([r[0] for r in refs]),np.array([r[1] for r in refs])); prototypes.append(p)
        fig,ax=plt.subplots(2,6,figsize=(9,3)); panels=[refs[0][0],p]+list(aligned[:10])
        for a,x in zip(ax.flat,panels): a.imshow(x,cmap='gray_r',vmin=0,vmax=1); a.axis('off')
        ax.flat[0].set_title('Seed'); ax.flat[1].set_title('Prototype'); fig.suptitle(f'ID {pid}: aligned training references'); fig.savefig(out/f'id_{pid}.png',dpi=110); plt.close(fig)
        paths=val[val.id==pid].image.to_numpy(); paths=rng.choice(paths,min(args.queries,len(paths)),replace=False)
        for path in paths: queries.append(prepare(load_image(path))[0]); truths.append(pid)
        print('Built prototype',pid,flush=True)
    ps=np.stack(prototypes); scores=[]
    for q in queries:
        v=variants(q); scores.append([distances(v,p).min() for p in ps])
    scores=np.array(scores); truth=np.array(truths); pred=np.array(ids)[scores.argmin(1)]
    for name,mask in [('Hard classes',np.isin(truth,hard)),('Random classes',np.isin(truth,random_ids)),('All',np.ones(len(truth),bool))]:
        if mask.any(): print(f'{name}: {np.mean(pred[mask]==truth[mask]):.2%} ({mask.sum()} queries; {len(ids)} candidate classes)')
    for a,b in [(63,770),(99,993),(119,706),(237,524),(307,812),(590,925),(770,993),(920,921)]:
        mask=np.isin(truth,[a,b]); pp=np.array([a,b])[scores[mask][:,[ids.index(a),ids.index(b)]].argmin(1)]; print(f'{a} vs {b}: {np.mean(pp==truth[mask]):.2%}')
    np.savez(out/'pilot.npz',ids=ids,prototypes=ps,truth=truth,scores=scores)
    print('Pilot only: restricted candidate set, not full 1025-class accuracy.')
if __name__=='__main__': main()
