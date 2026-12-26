# P000_common
Shared contracts used by every later stage.

- `config.py`: schema version, image extensions, warning codes
- `providers.py`: `Restorer` protocol and `IdentityRestorer`
- `domain.py`: result document, PSNR, SSIM
- `io.py`: image and JSON read/write

Check: `python -m P000_common.P000_main`
