import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import hashlib
import argparse

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--hash-images',action='store_true'); args=ap.parse_args()
    tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
    print('Shapes:',tr.shape,te.shape,'Columns:',list(te.columns))
    cols=['noisy_image1','noisy_image2']
    def paths(d): return pd.concat([d[c] for c in cols],ignore_index=True).dropna().astype(str)
    a,b=paths(tr),paths(te); A,B=set(a),set(b)
    known=set(paths(tr.loc[tr.pokemon_id1.notna() & tr.pokemon_id2.notna()]))
    for name,p in [('train',a),('test',b)]:
        print(name,'unique paths',p.nunique(),'occurrence histogram',dict(sorted(Counter(p.value_counts()).items())))
    print('Exact path overlap:',len(A&B),'with known IDs:',len(known&B))
    print('Test rows touching training paths:',te[cols].isin(A).any(axis=1).sum(),'both:',te[cols].isin(A).all(axis=1).sum())
    print('Filename overlap:',len({Path(p).name for p in A}&{Path(p).name for p in B}))
    def pairs(d): return Counter(tuple(sorted((str(x),str(y)))) for x,y in d[cols].itertuples(index=False,name=None))
    p,q=pairs(tr),pairs(te); print('Repeated unordered image pairs train/test:',sum(v-1 for v in p.values()),sum(v-1 for v in q.values()),'cross:',len(p.keys()&q.keys()))
    print('Self image pairs train/test:',*[int((d[cols[0]]==d[cols[1]]).sum()) for d in (tr,te)])
    k=tr.dropna(subset=['pokemon_id1','pokemon_id2']); ids=Counter(tuple(sorted((int(x),int(y)))) for x,y in k[['pokemon_id1','pokemon_id2']].itertuples(index=False,name=None)); print('Known unordered ID pairs:',len(ids),'repeated:',sum(v-1 for v in ids.values()))
    print('Known ID degree histogram:',dict(sorted(Counter(Counter([i for pair in ids for i in pair]).values()).items())))
    if args.hash_images:
        from PIL import Image
        def hashes(P):
            out={}; missing=0
            for i,p in enumerate(sorted(P)):
                try:
                    with Image.open(p) as im: key=hashlib.sha256(str(im.size).encode()+im.convert('L').tobytes()).digest()
                    out.setdefault(key,[]).append(p)
                except (OSError,ValueError): missing+=1
                if i%20000==0: print('Hashed',i,'/',len(P),flush=True)
            print('Unreadable:',missing,'duplicate pixel groups:',sum(len(v)>1 for v in out.values())); return out
        h,j=hashes(A),hashes(B); print('Cross-split exact pixel groups:',len(h.keys()&j.keys()),'test paths involved:',sum(len(j[k]) for k in h.keys()&j.keys()))
    print('Diagnostic only; no predictions generated.')
if __name__=='__main__': main()

