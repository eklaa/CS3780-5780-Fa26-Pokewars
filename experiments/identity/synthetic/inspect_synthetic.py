"""Training-only synthetic corruption pilot; no model training."""
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter, affine_transform
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.inspect_preprocessing import load_image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng=np.random.default_rng(42)
CENTER=np.array([15.5,15.5])
IDS=[16,63,237,524,590,770,921,925,993]

def stats(x):
    x=x.astype(np.float32); m=median_filter(x,3)
    border=np.r_[m[0],m[-1],m[:,0],m[:,-1]]
    bg=np.percentile(border,75); fg=np.percentile(m,10)
    return np.array([bg,max(bg-fg,1),np.median(np.abs(x-m)),np.mean((x<=2)|(x>=253))])

def clean(x):
    bg,c,_,_=stats(x); m=median_filter(x.astype(np.float32),3)
    return np.clip((bg-m)/c,0,1)

def synth(ref,params):
    bg,c,mad,extreme=params
    a=rng.uniform(-np.pi,np.pi); s=rng.uniform(.85,1.2)
    M=s*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    shift=rng.uniform(-3,3,2)
    f=affine_transform(ref,M,offset=CENTER-M@CENTER+shift,order=1,mode='constant',cval=0.)
    if rng.random()<.4:
        ys,xs=np.where(f>.65)
        if len(ys):
            j=rng.integers(len(ys)); y,x=ys[j],xs[j]; h,w=rng.integers(2,7,2)
            f[max(0,y-h//2):min(32,y+(h+1)//2),max(0,x-w//2):min(32,x+(w+1)//2)]*=rng.uniform(0,.3)
    z=bg-c*f+rng.normal(0,mad/0.6745,(32,32))
    # Impulse rate is a heuristic, not inferred directly from clipped pixels.
    mask=rng.random((32,32))<min(.06,extreme*.25)
    z[mask]=rng.choice([0,255],mask.sum())
    return np.clip(z,0,255).astype(np.uint8)

def main():
    out=Path('artifacts/synthetic/synthetic_pilot'); out.mkdir(parents=True,exist_ok=True)
    labeled,_=load_labeled_images(); tr,_=train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    train=labeled.iloc[tr]; real_stats=[]; fake_stats=[]
    for pid in IDS:
        imgs=np.stack([load_image(p) for p in train[train.id==pid].image]); st=np.stack([stats(x) for x in imgs]); order=np.argsort(st[:,1]/(st[:,2]+5))[::-1]
        refs=[clean(imgs[i]) for i in order[:12]]
        fake=np.stack([synth(refs[rng.integers(len(refs))],st[rng.integers(len(st))]) for _ in range(len(imgs))]); real_stats.extend(st); fake_stats.extend(stats(x) for x in fake)
        fig,ax=plt.subplots(3,8,figsize=(12,5)); panels=[imgs[i] for i in rng.choice(len(imgs),8,replace=False)]+[255*(1-r) for r in refs[:8]]+list(fake[:8]);
        for a,x in zip(ax.flat,panels): a.imshow(x,cmap='gray',vmin=0,vmax=255); a.set_xticks([]); a.set_yticks([])
        for a,t in zip(ax[:,0],['Real','References','Synthetic']): a.set_ylabel(t)
        fig.suptitle(f'ID {pid}'); fig.tight_layout(); fig.savefig(out/f'id_{pid}.png',dpi=120); plt.close(fig)
        print('Completed',pid,flush=True)
    for i,name in enumerate(['Background','Contrast','Residual MAD','Clipped pixel fraction']):
        print(name, '| real p10/50/90:',np.round(np.percentile(np.array(real_stats)[:,i],[10,50,90]),3),'| synthetic:',np.round(np.percentile(np.array(fake_stats)[:,i],[10,50,90]),3))
    print('Saved comparison grids in',out)
if __name__=='__main__': main()
