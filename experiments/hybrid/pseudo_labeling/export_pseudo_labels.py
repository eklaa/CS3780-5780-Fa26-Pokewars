"""Export training-only pseudo-labels using the diagnostic's BP settings."""
import os
import numpy as np
import pandas as pd
import torch
from experiments.identity.train_classifier import load_labeled_images
from experiments.hybrid.train_regression import split_data
from experiments.hybrid.train_battle_aware import load_model, DEVICE
from experiments.hybrid.combined_model_v2 import build_matchup_matrix
from experiments.hybrid.pseudo_labeling.generate_pseudo_labels import refine, infer
from experiments.identity.train_classifier_v2 import preprocess_v2

TOP_K, SIGMA, THRESHOLD = 20, 2.0, .95

def eligible_rows():
    df = pd.read_csv('data/train.csv')
    train, val = split_data(df)
    rows = train[train[['pokemon_id1','pokemon_id2']].isna().all(axis=1)].copy()
    paths = sorted(set(rows.noisy_image1) | set(rows.noisy_image2))
    assert not set(paths) & (set(val.noisy_image1) | set(val.noisy_image2))
    return rows, paths

def load_images(paths):
    # Reuse existing extra cache without overwriting it.
    images = np.empty((len(paths),5,32,32), dtype=np.uint8)
    missing = list(range(len(paths)))
    if os.path.exists('artifacts/cache/battle_extra_images.npz'):
        with np.load('artifacts/cache/battle_extra_images.npz', allow_pickle=False) as cache:
            lookup = {p:i for i,p in enumerate(cache['paths'])}
            old = cache['images']
            missing = []
            for i,p in enumerate(paths):
                if p in lookup: images[i] = old[lookup[p]]
                else: missing.append(i)
    print('Images requiring preprocessing:',len(missing))
    for i in missing: images[i] = preprocess_v2(paths[i])
    return images

def main():
    labeled,mapping = load_labeled_images()
    rows,paths = eligible_rows()
    assert not set(paths) & set(labeled.image)
    print('Eligible battles:',len(rows),'Eligible images:',len(paths))
    images = load_images(paths)
    model = load_model(mapping).eval()
    # Keep only top-k probabilities to limit host memory.
    candidates, priors, original_conf = [], [], []
    for start in range(0,len(paths),1024):
        p = infer(model,images,np.arange(start,min(start+1024,len(paths))))
        c = np.argsort(-p,axis=1)[:,:TOP_K]
        candidates.append(c); priors.append(np.take_along_axis(p,c,axis=1)); original_conf.append(p.max(1))
        if start % 8192 == 0: print('Classified',min(start+1024,len(paths)),'/',len(paths))
    del model
    candidates,prior,original_conf = map(np.concatenate,(candidates,priors,original_conf))
    lookup = {p:i for i,p in enumerate(paths)}
    a = rows.noisy_image1.map(lookup).to_numpy(dtype=np.int64)
    b = rows.noisy_image2.map(lookup).to_numpy(dtype=np.int64)
    matrix = build_matchup_matrix(mapping).cpu().numpy()
    posterior = refine(prior,candidates,a,b,rows.result.to_numpy(dtype=np.float32),matrix,SIGMA,5)
    pos = posterior.argmax(1); pred = candidates[np.arange(len(paths)),pos]; conf = posterior.max(1)
    keep = conf >= THRESHOLD
    inverse = {v:k for k,v in mapping.items()}
    out = pd.DataFrame({'image':paths,'label':pred,'id':[inverse[int(p)] for p in pred],'confidence':conf,'teacher_confidence':original_conf,'changed':pred!=candidates[:,0]})
    os.makedirs('artifacts/pseudo_labels',exist_ok=True)
    out.loc[keep].to_csv('artifacts/pseudo_labels/pseudo_labels_v3.csv',index=False)
    np.savez('artifacts/pseudo_labels/pseudo_images_v3.npz',paths=np.asarray(paths,dtype=str)[keep],images=images[keep])
    print('Ordinary >=95%:',(original_conf>=.95).sum())
    print('Exported:',keep.sum(),'/',len(paths),'coverage:',keep.mean())
    print('Changed labels retained:',(keep & (pred!=candidates[:,0])).sum())
    print('Confidence >=98%:',(conf>=.98).sum())
    print('Saved pseudo-labels under artifacts/pseudo_labels/')

if __name__=='__main__': main()
