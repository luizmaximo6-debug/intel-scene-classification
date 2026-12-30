import time

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix


@torch.no_grad()
def predict(model, dl, device, tta=False):
    """Devolve (rótulos verdadeiros, probabilidades) de um DataLoader com rótulos."""
    model.eval()
    ys, ps = [], []
    for x, y in dl:
        x = x.to(device)
        probs = model(x).softmax(1)
        if tta:  # média com a imagem espelhada
            probs = (probs + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        ps.append(probs.cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def evaluate(model, dl, criterion, device):
    """Devolve (loss, acurácia) na validação."""
    model.eval()
    total_loss, certos, n = 0.0, 0, 0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * len(y)
        certos += (out.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, certos / n


def full_report(model, dl, device, classes, tta=True):
    """Matriz de confusão e métricas por classe. Devolve a acurácia."""
    y_true, probs = predict(model, dl, device, tta=tta)
    y_pred = probs.argmax(1)
    print("\nMatriz de confusão (linhas = verdadeiro, colunas = previsto):")
    print(classes)
    print(confusion_matrix(y_true, y_pred))
    print()
    print(classification_report(y_true, y_pred, target_names=classes, digits=3))
    return float((y_true == y_pred).mean())


@torch.no_grad()
def benchmark_inference(model, device, img_size, batch_size, n_iter=30):
    """Velocidade do modelo puro (sem ler disco): devolve imagens por segundo."""
    model.eval()
    x = torch.randn(batch_size, 3, img_size, img_size, device=device)
    for _ in range(5):                      # aquecimento (a 1ª passada é sempre lenta)
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return batch_size * n_iter / (time.perf_counter() - t0)