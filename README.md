# Synthetic Data Generation on Dogs vs Cats using a Conditional VAE and a Conditional GAN

Learning the distribution of real cat and dog photos and generating new labelled images with two conditional generative models, then measuring how realistic and how useful the synthetic data is.

**Author:** Agampreet Kaur

## Dataset

Kaggle **Dogs vs. Cats**, included in this repo:

- `train/train/`: 25,000 labelled images (`cat.N.jpg`, `dog.N.jpg`), 12,500 per class
- `test/`: 12,500 unlabelled images, used only as the real reference set for FID

All images are center cropped and resized to 128 x 128.

## Models

- **Conditional VAE:** 5-layer conv encoder/decoder, 128-d latent space, class as an extra input channel (encoder) and a 32-d embedding (decoder). 50 epochs.
- **Conditional GAN (SNGAN style):** spectral norm, hinge loss, projection discriminator, TTUR, minibatch standard deviation and upsample + conv generator (added after the first version mode-collapsed). 60 epochs.

## Evaluation

- **FID** with ImageNet ResNet-18 features (not InceptionV3, so not comparable to published FID values).
- **TSTR (Train on Synthetic, Test on Real):** the same small CNN classifier trained on different data and tested on 5,000 real held-out images.

| | FID overall | FID cats | FID dogs |
|---|---|---|---|
| Real train vs real test | 1.66 | 3.60 | 4.03 |
| Conditional VAE | 442.90 | 479.93 | 430.43 |
| Conditional GAN | **184.71** | **210.00** | **187.30** |

| Training data | Accuracy on real test images |
|---|---|
| Real only (20,000) | **89.84%** |
| VAE only (25,000 synthetic) | 63.60% |
| GAN only (25,000 synthetic) | 72.40% |
| Real + GAN | 83.64% |

The GAN beats the VAE clearly (sharper fur, eyes and backgrounds); the VAE is blurry but has a smooth latent space. Synthetic data carries real class information but does not yet improve on 20,000 real images.

## Repository layout

| Path | Description |
|---|---|
| `VAE_GAN_Synthetic_Data.ipynb` | Full notebook with outputs |
| `VAE_GAN_Synthetic_Data.pdf` | PDF export of the notebook |
| `train/`, `test/` | Dataset |
| `outputs/*.png` | Loss curves, sample grids, interpolations, FID and TSTR plots |
| `outputs/vae_progress/`, `outputs/gan_progress/` | Sample grids saved during training |
| `outputs/synthetic/{vae,gan}/{cat,dog}/` | Generated dataset: 12,500 images per class per model |
| `outputs/vae.pt`, `outputs/gan.pt` | Trained checkpoints (stored with Git LFS) |

## How to run

```bash
git lfs install
git clone <this repo>
pip install numpy matplotlib pillow scipy torch torchvision jupyter
jupyter notebook VAE_GAN_Synthetic_Data.ipynb
```

Training resumes from the checkpoints in `outputs/`, so a re-run skips straight to evaluation. A full run from scratch takes several hours on an Apple Silicon laptop.
