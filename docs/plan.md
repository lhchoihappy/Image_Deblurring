# Development plan
Tick a box only when its check passes. Commit after each step.

## 1. P000 and P100
- [x] Shared contracts, metrics, P100 code, offline tests
- [ ] Run `pytest` on your laptop
- [ ] Download GoPro into `data/raw/gopro/`, run with `--gopro-limit 10`
- [ ] Add phone pairs, inspect every overlay, remove bad pairs
- [ ] Run on the full dataset
Check: manifest counts match the files; no unexplained warnings.

## 2. P300 skeleton
- [ ] Read the manifest, run `IdentityRestorer`, write per-image and mean PSNR/SSIM
Check: this gives the baseline that every method must beat.
Develop against `val`; use `test` and `real_test` only for final reports.

## 3. P210 inverse filtering
- [ ] Naive inverse filter (observe noise amplification)
- [ ] Wiener with a known kernel (synthetic data)
- [ ] Richardson-Lucy with a known kernel
- [ ] Blind motion estimate (spectrum or cepstrum: length, angle)
Check: beats identity on synthetic motion blur.

## 4. P220 GAN model
- [ ] Dataset loader with paired random 128x128 crops and flips
- [ ] Multi-scale residual CNN, about 32 base channels, batch 4-8
- [ ] Overfit 10 images
- [ ] Train with L1/Charbonnier loss; save and resume checkpoints
- [ ] Add PatchGAN, perceptual loss, small adversarial weight
Check: beats identity on GoPro val; CNN and GAN reported separately.
GTX 1650: if mixed precision gives NaN, use FP32.

## 5. P400 optimisation
- [ ] Tiled inference, then ONNX export
Check: same output quality within tolerance; record time and memory.

## 6. P500 deployment
- [ ] Gradio: upload, choose method, before/after
Check: a large phone photo works without running out of memory.