# P100_data_preparation
Builds `data/processed/manifest.json` and `P100_result.json`.

## Input layout (under `data/raw/`)
    DBlur/<dataset>/{train,validation,test}/{blur,sharp}/   # paired by file name
    sharp_only/                                             # optional, blurred synthetically

A dataset needs only the split folders it has. A missing source gives `W_EMPTY_SOURCE`.

## Execution guide
Run from the project root.

1. Install: `pip install -r requirements.txt`
2. Test: `python -m pytest`
3. Trial run: `python -m P100_data_preparation.P100_main --image-set-limit 10`
4. Check the counts and warnings in `data/processed/P100_result.json`.
5. Full run: `python -m P100_data_preparation.P100_main`

Each run overwrites the manifest and result files.

| Option | Meaning | Default |
|---|---|---|
| `--image_folder` | Name under `data/raw/`, or an absolute path | `DBlur` |
| `--image-set` | Dataset to load; repeat for several | all found |
| `--image-set-limit` | Max pairs per dataset and official split | no limit |
| `--data-dir` | Data root | `data` |
| `--seed` | Seed for splits and synthetic blur | 42 |

Examples:

    python -m P100_data_preparation.P100_main --image-set Gopro --image-set HIDE
    python -m P100_data_preparation.P100_main --image_folder my_set

## Splits
`train`, `val`, `test`. An official `validation` folder becomes `val`.
Without one, blocks of 100 sorted training files are assigned to `train` or `val`.
This assumes file names follow capture order.

## Synthetic blur (`domain.py`)
| Kernel | Imitates | How it is built |
|---|---|---|
| Motion | Camera shake in a line | Draw a line, rotate it |
| Gaussian | Soft blur | Outer product of two 1D Gaussians |
| Disk | Defocus | Filled circle |

Gaussian noise is added after blurring.
## Algorithm
1. Reads paired GoPro images
2. Matches files with the same stem.
3. Groups scenes to prevent frame leakage.
4. Assigns each training scene to train or `val`.
5. Marks official test scenes as test.
6. Generates synthetic blurred images from `data/raw/sharp_only`.
7. Creates `data/processed/manifest.json`.
8. Creates `data/processed/P100_result.json`.

