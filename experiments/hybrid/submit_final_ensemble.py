"""Cache test classifiers and decode battles using the validation-selected config."""
import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
from experiments.hybrid import combined_model_v2 as base
from experiments.hybrid import evaluate_final_ensemble as ens
from experiments.hybrid import evaluate_decoding as dec
from experiments.identity.train_classifier import load_labeled_images


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--config', default='artifacts/results/final_decoding_config.json')
    ap.add_argument('--cache-only', action='store_true')
    ap.add_argument('--models', nargs='+', choices=list(ens.FILES))
    ap.add_argument('--output', default='submissions/submission_final.csv')
    args = ap.parse_args()
    if args.models and not args.cache_only:
        ap.error('--models is only for --cache-only; submission uses the config exactly')
    base.IMAGE_BATCH_SIZE = args.batch_size
    test = pd.read_csv('data/test.csv')
    paths, a, b = base.prepare_rows(test)
    _, mapping = load_labeled_images()
    print(f'Test: {len(test)} battles, {len(paths)} unique images', flush=True)
    if args.cache_only and args.models:
        names = list(dict.fromkeys(args.models))
    else:
        with open(args.config) as f:
            config = json.load(f)
        candidates = [c for c in config['configs'] if not c['exclude']]
        if not candidates:
            raise ValueError('Config has no standard-decoding candidate')
        chosen = min(candidates, key=lambda c: c['tune_rmse'])
        names = config['names']
        weights = np.asarray(chosen['weights'], dtype=float)
        temps = np.asarray(chosen['temps'], dtype=float)
        assert len(names) == len(weights) == len(temps)
        assert len(set(names)) == len(names)
        assert np.isfinite(weights).all() and (weights >= 0).all() and np.isclose(weights.sum(), 1)
        assert np.isfinite(temps).all() and (temps > 0).all()
        assert chosen['mode'] in ('mean', 'geo')
        active = weights > 0
        names = [n for n, keep in zip(names, active) if keep]
        weights, temps = weights[active], temps[active]
        weights /= weights.sum()
        print('Selected:', chosen, flush=True)
    for n in names:
        if not os.path.isfile(ens.FILES[n]):
            raise FileNotFoundError(ens.FILES[n])
    print('Models:', names, flush=True)
    # The shared collector hashes checkpoint contents, paths and TTA settings.
    # Completed caches survive interruption and are reused automatically.
    arr = ens.collect(paths, mapping, names)
    if args.cache_only:
        print('Requested test caches complete.', flush=True)
        return
    sample = pd.read_csv('data/sample_submission.csv')
    assert len(sample) == len(test) and sample.row_id.is_unique
    if 'row_id' in test:
        assert np.array_equal(test.row_id.to_numpy(), sample.row_id.to_numpy()), 'Test/sample row order mismatch'
    matrix = base.build_matchup_matrix(mapping)
    predictions = np.empty(len(test), dtype=np.float32)
    # Bound posterior memory by decoding batches of battles, not all test images.
    with torch.inference_mode():
        for start in range(0, len(test), 1024):
            end = min(start + 1024, len(test))
            ids, inv = np.unique(np.concatenate([a[start:end], b[start:end]]), return_inverse=True)
            p = ens.posterior(arr, ids, temps, weights, chosen['mode'])
            n = end - start
            predictions[start:end] = dec.predict(p, inv[:n], inv[n:], matrix)
            if start % 8192 == 0 or end == len(test):
                print(f'Decoded {end}/{len(test)} battles', flush=True)
    assert np.isfinite(predictions).all()
    sample['result'] = np.clip(predictions, 0, 10)
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    tmp = args.output + '.tmp'
    sample[['row_id', 'result']].to_csv(tmp, index=False)
    os.replace(tmp, args.output)
    print(f'Saved {args.output}: {len(sample)} rows; range {sample.result.min():.4f}–{sample.result.max():.4f}', flush=True)


if __name__ == '__main__':
    main()

