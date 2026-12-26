# P100_data_preparation
Builds `data/processed/manifest.json` and `P100_result.json`.

## Input layout (under `data/raw/`)
    gopro/{train,test}/<scene>/{blur,sharp}/*.png
    sharp_only/*.jpg                 # any sharp images, blurred synthetically
    phone/blur/001.jpg  phone/sharp/001.jpg   # paired by file name

Each source is optional; a missing one gives `W_EMPTY_SOURCE`.
HEIC is not supported: export phone photos as JPG.

## Run
    python -m P100_data_preparation.P100_main --gopro-limit 10

`--gopro-limit` applies to the official train and test folders separately.

## Splits
`train`, `val`, `test`, `real_test` (accepted phone pairs), `review` (low score).
Check every image in `data/processed/phone/review/`, including accepted ones:
the score is global and can miss a local moving object.
Paths in the manifest are relative to the data directory.

## Synthetic Blur (`domain.py`)
| Kernel | Imitates | How it is built | 
| --- | --- | --- | 
| Motion | Camera shake in a line | Draw a line, rotate it | 
| Gaussian | Soft blur | Outer product of two 1D Gaussians | 
| Disk | Defocus | Filled circle | 

## Algorithm
1. Reads paired GoPro images
2. Matches files with the same stem.
3. Groups scenes to prevent frame leakage.
4. Assigns each training scene to train or `val`.
5. Marks official test scenes as test.
6. Generates synthetic blurred images from `data/raw/sharp_only`.
7. Creates `data/processed/manifest.json`.
8. Creates `data/processed/P100_result.json`.

