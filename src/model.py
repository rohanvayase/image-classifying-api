import torch
import timm

def create_model(model_name: str, num_classes: int, pretrained: bool=True):
    model = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
    return model

def select_device(pref: str="auto"):
    if pref == "cpu":
        return torch.device("cpu")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")