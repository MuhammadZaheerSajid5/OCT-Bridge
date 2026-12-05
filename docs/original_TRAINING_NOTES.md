# OCT-Bridge training notes

## Correct heterogeneous classification objective
For OCT2017 samples, classification is computed only over CNV, DME, DRUSEN,
and NORMAL. For OCT-C8 samples, classification is computed over all eight
OCT-C8 classes. This permits label smoothing without assigning probability mass
to nonexistent OCT2017 classes.

## Balanced joint optimization
Every optimizer step uses one batch from each dataset. With the default batch
size, that is 16 OCT2017 + 16 OCT-C8 images. The default Mac run limits each
epoch to 600 such steps so the smaller OCT-C8 dataset is not recycled four to
five times per epoch.

## Auxiliary-loss curriculum
Epoch 1 is classification-dominated. Prototype transport, counterfactual style
consistency, supervised contrastive loss, normal-anatomy residual regularization,
and prototype diversity are ramped to their configured weights over the next
four epochs. This is intended to stabilize randomly initialized OCT-Bridge
modules while preserving pretrained visual features.

## Test-set policy
Neither test folder is used for checkpoint selection or hyperparameter tuning.
For final paper experiments, prefer `config_paper.yaml`, which creates a fixed,
stratified 5% validation split from OCT2017 training data because its supplied
validation folder has only 32 images. The official test set is untouched.
