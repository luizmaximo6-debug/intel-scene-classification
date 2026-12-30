import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from dataloader import get_dataloaders, load_config
from evaluation import evaluate, full_report


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(n_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_classes)  # nova cabeça: 512 -> n_classes
    return model


def run_phase(model, params, lr, epochs, name, train_dl, val_dl,
              criterion, device, ckpt, best_acc, history):
    """Treina `epochs` épocas e guarda o melhor modelo (pela acurácia de validação)."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train_dl)
    )
    for ep in range(epochs):
        model.train()
        run_loss = 0.0
        t0 = time.perf_counter()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * len(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t_ep = time.perf_counter() - t0

        train_loss = run_loss / len(train_dl.dataset)
        val_loss, val_acc = evaluate(model, val_dl, criterion, device)
        print(f"[{name}] época {ep+1}/{epochs} | "
              f"loss treino {train_loss:.4f} | loss val {val_loss:.4f} | acc val {val_acc:.4f} | "
              f"{t_ep:.0f}s ({len(train_dl.dataset)/t_ep:.0f} img/s)")
        history.append({"fase": name, "epoca": ep + 1, "train_loss": train_loss,
                        "val_loss": val_loss, "val_acc": val_acc, "tempo_s": t_ep})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt)
    return best_acc


def main():
    cfg = load_config()
    seed_everything(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print("device:", device, gpu)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(exist_ok=True)
    ckpt = out_dir / "best.pt"

    train_dl, val_dl, classes = get_dataloaders(cfg)
    (out_dir / "classes.json").write_text(json.dumps(classes), encoding="utf-8")

    model = build_model(len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    history, best = [], 0.0

    t_start = time.perf_counter()                       # o relógio começa aqui

    # Fase 1: backbone congelado, treina só a cabeça (pule com epochs_head = 0)
    if cfg["epochs_head"] > 0:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        best = run_phase(model, model.fc.parameters(), cfg["lr_head"], cfg["epochs_head"],
                         "cabeça", train_dl, val_dl, criterion, device, ckpt, best, history)

    # Fase 2: descongela tudo, learning rate menor
    for p in model.parameters():
        p.requires_grad = True
    best = run_phase(model, model.parameters(), cfg["lr_finetune"], cfg["epochs_finetune"],
                     "ajuste fino", train_dl, val_dl, criterion, device, ckpt, best, history)

    # Resumo de tempo e da melhor época (só depois das duas fases)
    tempo_total = time.perf_counter() - t_start
    tempos = [h["tempo_s"] for h in history]
    melhor = max(history, key=lambda h: h["val_acc"])
    resumo = {
        "tempo_treino_total_s": round(tempo_total, 1),
        "epoca_media_s": round(sum(tempos) / len(tempos), 1),
        "melhor_epoca": f'{melhor["fase"]} {melhor["epoca"]}',
        "melhor_acc_val": round(melhor["val_acc"], 4),
        "gpu": gpu,
        "torch": torch.__version__,
    }
    (out_dir / "resumo.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
    print(resumo)

    # Relatório final com o melhor modelo
    model.load_state_dict(torch.load(ckpt, map_location=device))
    acc = full_report(model, val_dl, device, classes, tta=True)
    print(f"\nMelhor acc val (sem TTA): {best:.4f} | com TTA: {acc:.4f}")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "config_usado.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


if __name__ == "__main__":   # obrigatório no Windows por causa do num_workers
    main()