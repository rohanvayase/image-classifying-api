# Scalable Image Classification API (with Visualization)

## Dataset
- **CIFAR-100**: 100 classes, 60,000 images (50k train / 10k test), 32×32 RGB.
- TorchVision auto-downloads into `./data/` on first run.

## Setup (local)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env