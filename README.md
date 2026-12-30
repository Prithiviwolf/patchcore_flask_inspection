# PatchCore Flask Industrial Surface Inspection

Flask app using pretrained MVTec AD PatchCore category memory banks from https://github.com/aqeeelmirza/patchcore

## Windows setup
Install Python 3.10 and Git, extract this ZIP, then open PowerShell in this folder:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```
First startup clones the PatchCore source and downloads/extracts the pretrained archive. Internet access and free disk space are required. The archive link is configured in `model_manager.py`; if the host redirects to a preview/login page, replace it with a direct archive URL. First inference may also download ImageNet WideResNet backbone weights.

Open http://127.0.0.1:5000

## Linux
```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Categories: bottle, cable, capsule, carpet, grid, hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper.

**Score caution:** PatchCore raw nearest-neighbor distance is not a calibrated probability. The UI threshold of 1.0 is an initial placeholder, not a validated quality-control threshold. Calibrate with normal and defective images from your own camera/product/lighting. Heatmap is normalized per image for visualization.

Models are category-specific MVTec AD reference models; they are not universal detectors for arbitrary products. Research prototype, not certified industrial QA.
