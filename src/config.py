from dataclasses import dataclass
import os

@dataclass
class Settings:
    MODEL_NAME: str = os.getenv("MODEL_NAME", "resnet50")
    NUM_CLASSES: int = int(os.getenv("NUM_CLASSES", "100"))
    CKPT_PATH: str = os.getenv("CKPT_PATH", "data/checkpoints/resnet50_cifar100.pt")

    EPOCHS: int = int(os.getenv("EPOCHS", "15"))
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "128"))
    LR: float = float(os.getenv("LR", "3e-4"))
    WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", "1e-4"))
    EARLY_STOP: int = int(os.getenv("EARLY_STOP", "3"))

    DEVICE: str = os.getenv("DEVICE", "auto")
    IMAGE_SIZE: int = int(os.getenv("IMAGE_SIZE", "224"))
    TOP_K: int = int(os.getenv("TOP_K", "5"))

settings = Settings()