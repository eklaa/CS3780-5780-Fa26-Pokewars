"""Inference-only ensemble selection and identity error diagnostics."""
import argparse
import itertools
import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from experiments.hybrid import combined_model_v2 as base
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import PokemonClassifierV2
from experiments.hybrid.train_regression import split_data

FILES={name:f'models/checkpoints/pokemon_classifier_{name}.pth' for name in ('v2','v3','v4','battle')}
FILES['v1']='models/checkpoints/pokemon_classifier.pth'

def outputs(name,paths,mapping,tta):
    ck=base.load_checkpoint(FILES[name]); assert ck['id_to_class']==mapping
    version=1 if name=='v1' else 2
    model=(base.PokemonClassifier if version==1 else PokemonClassifierV2)(len(mapping)).to(base.DEVICE)
    model.load_state_dict(ck['model_state_dict']); model.eval(); del ck
    base.V2_PATH=FILES[name] if version==2 else FILES['v2']
    result=base.extract_outputs(model,paths,len(mapping),version,use_tta=tta)
    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return result

def probabilities(arr,idx,t):
    return base.get_probabilities(arr,idx,t)

def mix(cache,config,idx):
    names,weights,t,tta=config
    p=None
    for name,w in zip(names,weights):
        if not w: continue
        q=probabilities(cache[name,tta and name!='v1'],idx,1.5 if name=='v1' else t)
        p=q*w if p is None else p+q*w
    return p

@torch.inference_mode()
def identity(cache,config,y):
    pred=[]; top=[]; loss=0.
    for s in range(0,len(y),512):
        idx=np.arange(s,min(s+512,len(y))); p=mix(cache,config,idx)
        truth=torch.as_tensor(y[idx],device=base.DEVICE)
        pred.extend(p.argmax(1).cpu().numpy()); top.extend((p.topk(5,dim=1).indices==truth[:,None]).any(1).cpu().numpy())
        loss-=p[torch.arange(len(idx),device=base.DEVICE),truth].clamp_min(1e-12).log().sum().item()
    pred=np.asarray(pred); return pred,np.mean(top),loss/len(y)

@torch.inference_mode()
def battle(cache,config,a,b,matrix):
    result=[]
    for s in range(0,len(a),512):
        p=mix(cache,config,a[s:s+512]); q=mix(cache,config,b[s:s+512]); result.extend(((p@matrix)*q).sum(1).cpu().numpy())
    return np.asarray(result)

def configs(tta_options):
    groups=[('v2',),('v3',),('v4',),('battle',),('v1',),('v2','v4'),('v3','v4'),('battle','v4'),('v2','v3','battle'),('v2','v3','v4','battle')]
    weighted=[(g,tuple([1/len(g)]*len(g))) for g in groups]
    weighted += [(('v2','v3','v4','battle'),(.15,.15,.5,.2)),(('v2','v4','v1'),(.45,.45,.1)),(('v2','v3','v4','battle','v1'),(.225,.225,.225,.225,.1))]
    return [(g,w,t,tta) for g,w in weighted for t in ([1.] if g==('v1',) else [.5,.75,1.,1.25]) for tta in tta_options if not (g==('v1',) and tta)]

def main():
    os.makedirs('artifacts/results',exist_ok=True)
    parser=argparse.ArgumentParser(); parser.add_argument('--no-tta',action='store_true'); parser.add_argument('--submit',action='store_true'); parser.add_argument('--batch-size',type=int,default=64); args=parser.parse_args()
    base.IMAGE_BATCH_SIZE=args.batch_size; base.MATRIX_BATCH_SIZE=2048
    labeled,mapping=load_labeled_images(); labels=labeled.label.to_numpy(dtype=np.int64)
    _,va=train_test_split(np.arange(len(labels)),test_size=.15,random_state=42,stratify=labels)
    paths=labeled.iloc[va].image.tolist(); y=labels[va]
    cache={(n,False):outputs(n,paths,mapping,False) for n in FILES}
    preds={}
    for n in FILES:
        pred,top,loss=identity(cache,((n,),(1.,),1.,False),y); preds[n]=pred
        print(f'{n}: accuracy={(pred==y).mean():.2%} top5={top:.2%} NLL={loss:.4f}',flush=True)
    modern=['v2','v3','v4','battle']; correct=np.stack([preds[n]==y for n in modern]); wrong=~correct[0]
    print(f'Oracle modern ensemble: {correct.any(0).mean():.2%}; all wrong: {(~correct.any(0)).sum()}; V2 errors rescued by another: {(wrong & correct[1:].any(0)).sum()}/{wrong.sum()}')
    for n in modern[1:]: print(f'{n}: fixes {(wrong & (preds[n]==y)).sum()}, corrupts {((~wrong)&(preds[n]!=y)).sum()}')
    pred,top,loss=identity(cache,(tuple(modern),(.25,)*4,1.,False),y)
    print(f'Equal modern ensemble: acc={(pred==y).mean():.2%} top5={top:.2%} NLL={loss:.4f}')
    inv={v:k for k,v in mapping.items()}; errors=pd.DataFrame({'image':paths,'true_id':[inv[int(i)] for i in y],**{n:[inv[int(i)] for i in p] for n,p in preds.items()},'ensemble':[inv[int(i)] for i in pred]})
    errors.loc[pred!=y].to_csv('artifacts/results/ensemble_identity_errors.csv',index=False)
    print('Most frequent ensemble confusions:'); print(errors.loc[pred!=y].groupby(['true_id','ensemble']).size().sort_values(ascending=False).head(20))
    del cache
    _,val=split_data(pd.read_csv('data/train.csv')); paths,a,b=base.prepare_rows(val); tune,ev=base.make_evaluation_split(val); target=val.result.to_numpy(dtype=np.float32)
    cache={(n,False):outputs(n,paths,mapping,False) for n in FILES}
    if not args.no_tta:
        for n in modern: cache[n,True]=outputs(n,paths,mapping,True)
    matrix=base.build_matchup_matrix(mapping)
    results=[]; best=None; best_rmse=float('inf')
    for c in configs([False] if args.no_tta else [False,True]):
        p=battle(cache,c,a[tune],b[tune],matrix); err=base.rmse(p,target[tune]); print(f'{c}: tuning RMSE={err:.5f}',flush=True)
        results.append(dict(models=','.join(c[0]),weights=str(c[1]),temperature=c[2],tta=c[3],tuning_rmse=err))
        if err<best_rmse: best,best_rmse=c,err
    os.makedirs('artifacts/results',exist_ok=True)
    pd.DataFrame(results).sort_values('tuning_rmse').to_csv('artifacts/results/ensemble_v3_experiments.csv',index=False)
    p=battle(cache,best,a[ev],b[ev],matrix); err=base.rmse(p,target[ev]); print('BEST:',best,'tuning RMSE:',best_rmse,'evaluation RMSE:',err,'equivalent score:',base.equivalent_score(err))
    torch.save(dict(config=best,tuning_rmse=best_rmse,evaluation_rmse=err),'models/checkpoints/best_combined_v3_config.pth')
    if args.submit:
        del cache
        test=pd.read_csv('data/test.csv'); sample=pd.read_csv('data/sample_submission.csv'); assert len(test)==len(sample) and sample.row_id.is_unique
        paths,a,b=base.prepare_rows(test); cache={(n,best[3] and n!='v1'):outputs(n,paths,mapping,best[3] and n!='v1') for n in best[0]}
        p=battle(cache,best,a,b,matrix); assert np.isfinite(p).all(); sample['result']=np.clip(p,0,10); sample[['row_id','result']].to_csv('submissions/submission_combined_v3.csv',index=False)
        print('Saved submissions/submission_combined_v3.csv')

if __name__=='__main__': main()
