import torch
from pathlib import Path

def save_checkpoint(model, ckpt_path: str):
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)

def load_checkpoint(model, ckpt_path: str, map_location="cpu"):
    sd = torch.load(ckpt_path, map_location=map_location)
    model.load_state_dict(sd)
    return model

def accuracy_topk(outputs, targets, topk=(1,)):
    maxk = max(topk)
    _, pred = outputs.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append((correct_k.item()))
    return res