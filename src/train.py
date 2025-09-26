import torch
import torch.nn as nn
from torch.optim import SGD
from tqdm import tqdm
import torch.nn.utils as nn_utils  # gradient clipping
from math import isnan, isfinite

from .config import settings
from .datasets import get_cifar100_loaders
from .model import create_model, select_device
from .utils import save_checkpoint, accuracy_topk


def _get_classifier_module(model: nn.Module) -> nn.Module:
    if hasattr(model, "get_classifier"):
        return model.get_classifier()
    for name in ["classifier", "fc", "head"]:
        if hasattr(model, name):
            return getattr(model, name)
    raise AttributeError("Could not find classifier head in model.")


def _epoch_loop(model, loader, device, criterion, optimizer=None, desc="train"):
    is_train = optimizer is not None
    model.train(mode=is_train)

    loss_sum = 0.0
    correct1 = 0.0
    correct5 = 0.0
    count = 0

    for x, y in tqdm(loader, desc=desc):
        x, y = x.to(device), y.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)

        # NaN/Inf guard on loss
        if (not isfinite(loss.item())) or isnan(loss.item()):
            print("⚠️  Non-finite loss encountered. Skipping batch.")
            continue

        if is_train:
            loss.backward()
            nn_utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # Guard on grads (rare, but helpful on MPS)
            bad_grad = False
            for p in model.parameters():
                if p.grad is not None:
                    if not torch.isfinite(p.grad).all():
                        bad_grad = True
                        break
            if bad_grad:
                print("⚠️  Non-finite gradient encountered. Skipping optimizer.step().")
                continue

            optimizer.step()

        loss_sum += loss.item() * x.size(0)

        with torch.no_grad():
            top1, top5 = accuracy_topk(logits, y, topk=(1, 5))
            correct1 += top1
            correct5 += top5
            count += x.size(0)

    loss_avg = loss_sum / max(1, count)
    top1_acc = 100.0 * correct1 / max(1, count)
    top5_acc = 100.0 * correct5 / max(1, count)
    return loss_avg, top1_acc, top5_acc


def train():
    device = select_device(settings.DEVICE)
    print(">>> Using device:", device)

    # Reduce batch size for stability on MPS if needed
    batch_size = min(settings.BATCH_SIZE, 64)
    train_loader, val_loader, test_loader = get_cifar100_loaders(
        batch_size=batch_size, image_size=settings.IMAGE_SIZE
    )

    model = create_model(settings.MODEL_NAME, settings.NUM_CLASSES, pretrained=True).to(device)

    # Label smoothing stabilizes fine-tuning a lot
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # -----------------------------
    # Phase 1: Warm up classifier head only (1–2 epochs)
    # -----------------------------
    WARMUP_EPOCHS = 2

    for p in model.parameters():
        p.requires_grad = False

    head = _get_classifier_module(model)
    for p in head.parameters():
        p.requires_grad = True

    # fast head-only warmup with SGD (stable & quick)
    optimizer = SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=5e-3, momentum=0.9, nesterov=True
    )

    best_val_top1 = 0.0
    patience = 0

    for epoch in range(1, WARMUP_EPOCHS + 1):
        tr_loss, tr_top1, tr_top5 = _epoch_loop(
            model, train_loader, device, criterion, optimizer, desc=f"Warmup {epoch}/{WARMUP_EPOCHS} [train]"
        )
        val_loss, val_top1, val_top5 = _epoch_loop(
            model, val_loader, device, criterion, optimizer=None, desc=f"Warmup {epoch}/{WARMUP_EPOCHS} [val]"
        )
        print(f"[Warmup {epoch}] train_loss={tr_loss:.4f} train@1={tr_top1:.2f}% "
              f"val_loss={val_loss:.4f} val@1={val_top1:.2f}% val@5={val_top5:.2f}%")

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            patience = 0
            save_checkpoint(model, settings.CKPT_PATH)
            print(f"✔ Saved checkpoint (warmup) → {settings.CKPT_PATH} (val@1={val_top1:.2f}%)")
        else:
            patience += 1

    # -----------------------------
    # Phase 2: Unfreeze all, reload best warmup ckpt, very gentle LRs
    # -----------------------------
    for p in model.parameters():
        p.requires_grad = True

    # reload best warmup checkpoint
    model.load_state_dict(torch.load(settings.CKPT_PATH, map_location=device))
    model.to(device)

    head = _get_classifier_module(model)
    head_params = list(head.parameters())
    head_param_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_param_ids]

    # VERY conservative LRs for stability on MPS
    optimizer = SGD(
        [
            {"params": backbone_params, "lr": 5e-6},   # tiny for pretrained backbone
            {"params": head_params,     "lr": 5e-5},   # head still higher, but small
        ],
        momentum=0.9, nesterov=True
    )

    remaining_epochs = max(0, settings.EPOCHS - WARMUP_EPOCHS)
    patience = 0
    last_good_top1 = best_val_top1

    for e in range(1, remaining_epochs + 1):
        epoch = WARMUP_EPOCHS + e
        tr_loss, tr_top1, tr_top5 = _epoch_loop(
            model, train_loader, device, criterion, optimizer, desc=f"Epoch {epoch}/{settings.EPOCHS} [train]"
        )
        val_loss, val_top1, val_top5 = _epoch_loop(
            model, val_loader, device, criterion, optimizer=None, desc=f"Epoch {epoch}/{settings.EPOCHS} [val]"
        )

        print(f"Epoch {epoch}: train_loss={tr_loss:.4f} train@1={tr_top1:.2f}% "
              f"val_loss={val_loss:.4f} val@1={val_top1:.2f}% val@5={val_top5:.2f}%")

        # NaN/Inf guard on epoch metrics
        if (not isfinite(val_loss)) or isnan(val_loss) or val_top1 < 1.0:
            print("⚠️  Detected collapse/NaN. Reloading last good checkpoint and shrinking LR x10.")
            # reload last good
            model.load_state_dict(torch.load(settings.CKPT_PATH, map_location=device))
            model.to(device)
            # shrink LRs by 10x
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * 0.1
            continue

        if val_top1 > best_val_top1:
            best_val_top1 = val_top1
            last_good_top1 = val_top1
            patience = 0
            save_checkpoint(model, settings.CKPT_PATH)
            print(f"✔ Saved checkpoint → {settings.CKPT_PATH} (val@1={val_top1:.2f}%)")
        else:
            patience += 1
            if patience >= settings.EARLY_STOP:
                print("Early stop (no val improvement).")
                break

    # -----------------------------
    # Final test evaluation
    # -----------------------------
    model.load_state_dict(torch.load(settings.CKPT_PATH, map_location=device))
    model.to(device).eval()
    test_loss, test_top1, test_top5 = _epoch_loop(
        model, test_loader, device, criterion, optimizer=None, desc="Test"
    )
    print(f"Test: loss={test_loss:.4f}  @1={test_top1:.2f}%  @5={test_top5:.2f}%")

if __name__ == "__main__":
    train()