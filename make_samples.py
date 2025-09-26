from torchvision import datasets
from pathlib import Path

# Output folder
out_dir = Path("sample_images")
out_dir.mkdir(parents=True, exist_ok=True)

# Download CIFAR-100 test split
testset = datasets.CIFAR100(root="data", train=False, download=True)

# Save first 10 test images
for i in range(10):
    img, label = testset[i]
    fname = f"sample_{i}_{testset.classes[label]}.png"
    img.save(out_dir / fname)

print("Saved sample images to:", out_dir)