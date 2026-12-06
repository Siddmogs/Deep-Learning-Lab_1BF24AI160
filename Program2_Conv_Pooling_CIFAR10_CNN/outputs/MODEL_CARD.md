---
license: mit
datasets:
- uoft-cs/cifar10
metrics:
- accuracy
pipeline_tag: image-classification
tags:
- cnn
- cifar10
- pytorch
---

# Basic CIFAR-10 CNN (lab model card)

## Model description
Three conv blocks (Conv3x3 + ReLU + MaxPool2x2; 32/64/128 channels) followed by a 128-unit
fully connected layer with dropout 0.3 and a 10-way output. 356,810 trainable parameters.

## Intended use
Educational demonstration of convolution, pooling and CNN training. Not for production use.

## Training data
20,000-image random subset of the CIFAR-10 training split loaded from the Hugging Face Hub
(`uoft-cs/cifar10`); per-channel mean/std normalisation; random horizontal flip.

## Training procedure
Adam (lr 1e-3), batch size 128, 12 epochs, CPU.

## Evaluation
Accuracy on a 5,000-image random subset of the CIFAR-10 test split: **0.7196**.

| class | accuracy |
|---|---|
| airplane | 0.763 |
| automobile | 0.884 |
| bird | 0.610 |
| cat | 0.525 |
| deer | 0.636 |
| dog | 0.567 |
| frog | 0.848 |
| horse | 0.765 |
| ship | 0.880 |
| truck | 0.709 |

## Limitations and bias
32x32 low-resolution images of ten object classes only; trained on a subset for few epochs, so
accuracy is well below state of the art. Cat/dog and deer/horse are most often confused. The model
should not be used on data far from the CIFAR-10 distribution.
