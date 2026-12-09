import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.inspect_preprocessing import load_image, preprocess_versions


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,default=8)
    p.add_argument('--output',default='artifacts/results/confusion_inspection')
    args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    errors=pd.read_csv('artifacts/results/ensemble_identity_errors.csv')
    labeled,_=load_labeled_images()
    tr,va=train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    train=labeled.iloc[tr]; val=labeled.iloc[va].set_index('image')
    assert errors.image.isin(val.index).all(), 'Error CSV does not match validation split'
    assert np.array_equal(val.loc[errors.image,'id'].to_numpy(),errors.true_id.to_numpy())
    groups={int(i):g.image.to_numpy() for i,g in train.groupby('id')}
    modern=['v2','v3','v4','battle']
    errors['all_wrong']=errors[modern].ne(errors.true_id,axis=0).all(axis=1)
    errors['lo']=errors[['true_id','ensemble']].min(axis=1)
    errors['hi']=errors[['true_id','ensemble']].max(axis=1)
    pairs=errors.groupby(['lo','hi']).size().sort_values(ascending=False)
    rng=np.random.default_rng(42)
    print(f'Ensemble errors: {len(errors)}; all modern models wrong: {errors.all_wrong.sum()}')
    for (a,b),count in pairs.head(args.pairs).items():
        subset=errors[(errors.lo==a)&(errors.hi==b)]
        chosen=[]
        for true in (a,b):
            s=subset[subset.true_id==true].sort_values('all_wrong',ascending=False)
            if len(s): chosen.append(s.iloc[0])
        if len(chosen)==1 and len(subset)>1:
            chosen.append(subset[subset.image!=chosen[0].image].iloc[0])
        fig,axes=plt.subplots(9,8,figsize=(14,15),squeeze=False)
        for ax in axes.flat: ax.axis('off')
        for block,row in enumerate(chosen):
            versions=preprocess_versions(load_image(row.image))
            for j,(idx,name) in enumerate([(0,'Raw'),(1,'Median'),(2,'Contrast'),(4,'Normalized')]):
                ax=axes[0,block*4+j]; ax.imshow(versions[idx],cmap='gray',vmin=0,vmax=255,interpolation='nearest'); ax.set_title(name,fontsize=10)
            axes[0,block*4].set_title(f'{row.true_id} → {row.ensemble}\nRaw',fontsize=10)
        for block,pid in enumerate((a,b)):
            paths=rng.choice(groups[pid],size=min(8,len(groups[pid])),replace=False)
            for j,path in enumerate(paths):
                versions=preprocess_versions(load_image(path))
                for r,(idx,name) in enumerate([(0,'Raw'),(1,'Median'),(2,'Contrast'),(4,'Normalized')]):
                    ax=axes[1+block*4+r,j]; ax.imshow(versions[idx],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
                    if j==0: ax.text(-.15,.5,f'ID {pid}\n{name}',transform=ax.transAxes,ha='right',va='center',fontsize=10)
        fig.suptitle(f'IDs {a} and {b}: {count} ensemble confusions | top row: validation errors; remaining rows: training references',fontsize=13)
        fig.subplots_adjust(left=.13,right=.98,top=.94,bottom=.02,wspace=.08,hspace=.20)
        path=out/f'pair_{a}_{b}.png'; fig.savefig(path,dpi=120); plt.close(fig)
        print('Saved',path)

if __name__=='__main__': main()
