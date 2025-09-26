import torch
from PIL import Image
from torchvision import transforms
from .config import settings
from .model import create_model, select_device
from .utils import load_checkpoint
from .datasets import cifar100_labels

def get_infer_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size*1.15)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])

class Classifier:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.device = select_device(settings.DEVICE)
        self.labels = list(cifar100_labels())
        self.tf = get_infer_transform(settings.IMAGE_SIZE)
        self.model = create_model(settings.MODEL_NAME, settings.NUM_CLASSES, pretrained=False)
        load_checkpoint(self.model, settings.CKPT_PATH, map_location=self.device)
        self.model.to(self.device).eval()

    def predict(self, img: Image.Image, top_k: int | None = None):
        top_k = top_k or settings.TOP_K
        x = self.tf(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            vals, idxs = torch.topk(probs, k=top_k)
        return [
            {"label": self.labels[i.item()], "prob": float(v.item())}
            for v, i in zip(vals, idxs)
        ]