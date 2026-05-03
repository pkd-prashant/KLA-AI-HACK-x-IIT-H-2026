# KLA x IIT-H 2026 Image Restoration Hackathon

This repository contains the final notebook for the KLA x IIT-H 2026 hackathon solution for restoring degraded images affected by speckle noise, blur, and reduced spatial resolution.

## Problem

The challenge was to build robust AI methods that reconstruct degraded images back to their original or near-original signal quality, including recovering the target spatial resolution. The provided training data contained supervised pairs of degraded low-resolution images and corresponding 256x256 ground-truth images. The test data included samples from both familiar and shifted distributions to evaluate generalization.

## Dataset Examples

![Figure 1: Ground-truth high-resolution image, degraded low-resolution noisy image, and intensity histograms showing information loss due to image degradation.](assets/figure-1.png)

![Figure 2: Ground-truth high-resolution image, degraded low-resolution noisy image, and intensity histograms showing information loss due to image degradation.](assets/figure-2.png)

## Result

- Public leaderboard: 0.88749, 11th place
- Private leaderboard: 0.89580, 2nd place

## Approach

The solution uses a joint denoising and 2x super-resolution pipeline:

1. Preprocessing with aligned crops, real and synthetic low-resolution samples, Gamma speckle augmentation, and D4 augmentation.
2. HAT-L, a Hybrid Attention Transformer model, initialized from ImageNet SRx2 pretrained weights and adapted to 1-channel grayscale inputs.
3. Composite training loss combining Charbonnier loss, MS-SSIM loss, and FFT-L1 loss.
4. EMA shadow weights for validation and inference.
5. Multi-scale overlap-tile inference with 8-fold D4 test-time augmentation.
6. Final unsharp-mask postprocessing before generating the submission CSV.

## Files

- `KLA_Hackathon.ipynb`: Complete notebook containing setup, preprocessing, model definition, training, inference, postprocessing, and CSV submission generation.

## Expected Data Layout

The notebook assumes the following local layout:

```text
kla-ai-hack-x-iit-h-2026/
  train/train/GT/*.npy
  train/train/NoisyLR/*.npy
  Test_NoisyLR/NoisyLR/*.npy

klahack/
  third_party/HAT/
  third_party/HAT/pretrained/HAT_Pretrained_Models/HAT-L_SRx2_ImageNet-pretrain.pth
  checkpoints/hat_large_ft/best.pt
```

The dataset, pretrained model, generated checkpoints, and submission CSV are not included in this repository.

## Notes

Training the full model takes roughly 10 hours on an A100 80GB GPU. If a trained checkpoint already exists at `klahack/checkpoints/hat_large_ft/best.pt`, the training cell can be skipped and the notebook can be run from inference onward.
