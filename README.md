# Pokewars model experiments

This repository collects experiments on predicting battle results from noisy
Pokemon images. The work explores two related questions: can an image reveal
which Pokemon it contains, and can that identity information help estimate
the outcome of a matchup?

## Repository overview

- [`data/`](./data/) contains the training, test, and sample-submission CSVs.
- [`images/`](./images/) contains the image files referenced by the CSVs.
- [`experiments/`](./experiments/) contains the training, evaluation, and
  analysis code, organized by the idea each experiment investigates.
- [`models/checkpoints/`](./models/checkpoints/) contains saved model weights
  from earlier experiments.
- [`notebooks/`](./notebooks/) contains exploratory notebooks, including the
  original image-pair model and later hosted-GPU investigations.
- [`submissions/`](./submissions/) contains saved prediction files.
- [`artifacts/`](./artifacts/) holds intermediate experiment outputs such as
  caches, pseudo-labels, evaluation results, and synthetic-image results.

## What the experiments explored

### [`experiments/direct_regression/`](./experiments/direct_regression/)

These early models predict the battle result directly from a pair of images,
without first identifying the Pokemon. The versions experiment with
image-pair CNNs and a pretrained ResNet-18 approach.

### [`experiments/identity/`](./experiments/identity/)

This group asks whether the noisy images can be classified as Pokemon
identities. The classifier versions explore different preprocessing,
augmentation, pseudo-label training, model architectures, and training
signals. The ResNet-50, ConvNeXt, DINOv2, and distillation experiments compare
alternative image encoders and ways to improve identity predictions.

#### [`experiments/identity/synthetic/`](./experiments/identity/synthetic/)

These experiments investigate prototypes and synthetic image variations as
ways to represent Pokemon identities, and examine their effects through
ablations and evaluations.

### [`experiments/matchup/`](./experiments/matchup/)

These models use known Pokemon IDs instead of images to learn matchup
strengths. The experiments progress from simple strength estimates to
offense/defense matrix factorization and embedding-based models, including
variants that enforce matchup structure and compare model sizes or ensembles.

### [`experiments/hybrid/`](./experiments/hybrid/)

The hybrid experiments connect image identity to battle prediction. They
combine classifier probabilities with learned matchup scores, explore
predicting results from image embeddings, and test whether battle outcomes
can provide a useful training signal for the image classifier. Later
experiments compare classifier ensembles, retrieval, calibration, image
rotation, and other ways to turn identity predictions into matchup scores.

#### [`experiments/hybrid/pseudo_labeling/`](./experiments/hybrid/pseudo_labeling/)

These scripts use battle data to produce additional identity labels and
prepare them for classifier experiments. This tests whether matchup evidence
can help identify Pokemon when image labels are limited or uncertain.

### [`experiments/analysis/`](./experiments/analysis/)

These utilities inspect the dataset, checkpoints, and matchup structure.
They provide context for interpreting model behavior and comparing
experiments.

## Notebooks

- [`notebooks/pokemon.ipynb`](./notebooks/pokemon.ipynb) is a later exploratory
  workbench for classifier ensembles, matchup matrices, battle-derived
  pseudo-labels, and pretrained image models.
- [`notebooks/notebookc64d2f50e9.ipynb`](./notebooks/notebookc64d2f50e9.ipynb)
  contains an early direct image-pair CNN experiment.

Taken together, the experiments move from predicting battles directly from
images, to learning image identities and ID-based matchup strengths
separately, and then to combining those signals and using battle data to
improve them.
