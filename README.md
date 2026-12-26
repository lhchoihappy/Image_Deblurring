# Image_Deblurring

Restore a sharp image from a blurred one without knowing the sharp image or the
blur kernel (blind deblurring). A classical method and a multi-scale CNN/GAN are
compared on the same data and metrics.

## Status
| Stage | Purpose | State |
|---|---|---|
| P000_common | contracts, metrics, image I/O | done |
| P100_data_preparation | pairs, synthetic blur, alignment, splits | done |
| P200_modelling | P210 inverse filtering, P220 GAN model | planned |
| P300_evaluation | PSNR, SSIM, LPIPS reports | planned |
| P400_optimisation | speed and memory | planned |
| P500_deployment | Gradio app | planned |
  
## High Level Implementation Steps:
1. Data preparation & processing
2a. Develop a inverse filter (using traditional image processing techniques)
2b. Develop a multi-scale GAN model (using deep learning techniques)
3. Implement various evaluation metrics like Peak Signal-to-Noise Ratio (PSNR)
4. Optimize the model
5. Deploy a user-friendly web application / simple API

## Setup
    python -m venv .venv
    # Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

PyTorch is added at P220; use the install command from pytorch.org.

## Run (from the project root)
    pytest
    python -m P000_common.P000_main
    python -m P100_data_preparation.P100_main --gopro-limit 10
    python run_pipeline.py      # all implemented stages, default settings

See `P100_data_preparation/README.md` for the data layout.

## Conventions
- Each module has `config.py`, `providers.py`, `domain.py`, `io.py`, `Pxxx_main.py`, `README.md`
  (P000 has no stage settings beyond constants).
- Domain logic takes injected providers, so tests run offline.
- Images are RGB float32 in [0, 1].
- Each pipeline stage writes a JSON result: `metadata`, `models`, `params`,
  `warnings` (list of `{code, detail}`), `outputs`.