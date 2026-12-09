"""Diagnostic only: run from project root; no checkpoint changes or test data."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from experiments.identity.train_classifier import load_labeled_images
from experiments.identity.train_classifier_v2 import build_image_cache
from experiments.hybrid.train_battle_aware import load_model, normalize, DEVICE
from experiments.hybrid.combined_model_v2 import build_matchup_matrix
from experiments.matchup.train_id_models import load_data, split_data as split_ids

@torch.inference_mode()
def infer(model, images, indices):
    outputs = []
    for start in range(0, len(indices), 128):
        x = normalize(torch.from_numpy(images[indices[start:start+128]]))
        with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type=='cuda'):
            logits = model(x)
        outputs.append(torch.softmax(logits.float()/0.75, dim=1).cpu().numpy())
    return np.concatenate(outputs)

def report(name, probs, candidates, truth, original):
    pos = probs.argmax(1)
    pred = candidates[np.arange(len(pos)), pos]
    conf = probs.max(1)
    correct = pred == truth
    before = original == truth
    print(f'{name}: acc={correct.mean():.2%} | fixed={(~before & correct).sum()} | corrupted={(before & ~correct).sum()}')
    for threshold in (.90,.95,.98,.99):
        mask = conf >= threshold
        acc = correct[mask].mean() if mask.any() else float('nan')
        print(f'  conf>={threshold:.2f}: n={mask.sum():5d} coverage={mask.mean():.2%} accuracy={acc:.2%}')
    return correct.mean()

def refine(prior, candidates, a, b, y, matrix, sigma, iterations=5):
    # Sum-product belief propagation on sparse battle graph. Each directed
    # message excludes the reverse message, avoiding immediate double counting.
    n,k = prior.shape
    logprior = np.log(np.maximum(prior, 1e-30))
    potential = -0.5*((matrix[candidates[a,:,None],candidates[b,None,:]]-y[:,None,None])/sigma)**2
    ma = np.zeros((len(a),k),np.float32) # b -> a
    mb = np.zeros_like(ma) # a -> b
    from scipy.special import logsumexp
    for _ in range(iterations):
        total = logprior.copy()
        np.add.at(total,a,ma); np.add.at(total,b,mb)
        na = logsumexp(potential + (total[b]-mb)[:,None,:],axis=2)
        nb = logsumexp(potential + (total[a]-ma)[:,:,None],axis=1)
        na -= logsumexp(na,axis=1,keepdims=True)
        nb -= logsumexp(nb,axis=1,keepdims=True)
        ma,mb = .5*ma+.5*na,.5*mb+.5*nb
    total = logprior.copy()
    np.add.at(total,a,ma); np.add.at(total,b,mb)
    return np.exp(total-logsumexp(total,axis=1,keepdims=True))

def main():
    labeled,mapping = load_labeled_images()
    _, val = train_test_split(np.arange(len(labeled)),test_size=.15,random_state=42,stratify=labeled.label)
    ids, idmap = load_data()
    assert mapping == idmap
    _, heldout = split_ids(ids)
    # Both images must be held out from classifier training, and the true
    # matchup must be in the original ID-model validation split.
    paths = set(labeled.iloc[val].image)
    rows = heldout[heldout.noisy_image1.isin(paths)&heldout.noisy_image2.isin(paths)].copy()
    used = sorted(set(rows.noisy_image1)|set(rows.noisy_image2))
    if not used: raise RuntimeError('No jointly held-out diagnostic images')
    lookup = {p:i for i,p in enumerate(used)}
    a = rows.noisy_image1.map(lookup).to_numpy(dtype=np.int64)
    b = rows.noisy_image2.map(lookup).to_numpy(dtype=np.int64)
    y = rows.result.to_numpy(dtype=np.float32)
    indexed = labeled.reset_index().set_index('image').loc[used]
    truth = indexed.label.to_numpy()
    print(f'Diagnostic: {len(rows)} battles, {len(used)} unique images')
    print('Note: matchup validation was used for checkpoint selection; not a pristine test.')
    images = build_image_cache(labeled)
    model = load_model(mapping).eval()
    probs = infer(model,images,indexed["index"].to_numpy())
    del images,model
    matrix = build_matchup_matrix(mapping).cpu().numpy()
    print('Oracle matchup RMSE:',np.sqrt(np.mean((matrix[truth[a],truth[b]]-y)**2)))
    original = probs.argmax(1)
    report('Classifier only',probs,np.broadcast_to(np.arange(len(mapping)),probs.shape),truth,original)
    order = np.argsort(-probs,axis=1)[:,:50]
    for k in (5,10,20,50):
        candidates = order[:,:k]
        prior = np.take_along_axis(probs,candidates,axis=1)
        print(f'\nTOP {k} | true identity coverage={np.mean((candidates==truth[:,None]).any(1)):.2%} | mean retained mass={prior.sum(1).mean():.3f}')
        for sigma in (.5,1.,2.,3.):
            posterior = refine(prior,candidates,a,b,y,matrix,sigma)
            report(f'k={k}, sigma={sigma}',posterior,candidates,truth,original)
    print('\nDiagnostic complete. No pseudo-labels exported; choose settings after reviewing results.')

if __name__=='__main__':
    main()
