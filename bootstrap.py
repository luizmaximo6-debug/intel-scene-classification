"""Intervalos de confiança por bootstrap e resumo de várias seeds.

Uso (na pasta do projeto, com o ambiente do PyTorch):
  python bootstrap.py outputs_exp04                  IC 95% da acurácia de 1 modelo (validação)
  python bootstrap.py outputs_a outputs_b            compara 2 modelos (bootstrap pareado)
  python bootstrap.py --seeds outputs_seed1 outputs_seed2 ...   média e desvio entre treinos
Acrescente --tta para usar a predição com flip (nos modos de 1 ou 2 modelos).
"""
import json
import sys
from pathlib import Path

import numpy as np

N_BOOT = 10000


def bootstrap_mean(values, n_boot=N_BOOT, seed=0, chunk=500):
    """IC 95% (método do percentil) da média de `values`, reamostrando COM reposição.

    Devolve (média, limite inferior, limite superior, todas as médias reamostradas).
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    means = []
    for _ in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(chunk, n))   # chunk reamostragens de tamanho n
        means.append(values[idx].mean(axis=1))
    means = np.concatenate(means)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return values.mean(), lo, hi, means


def val_correct(out_dir, tta=False):
    """Devolve (acertou 0/1 por imagem de validação, rótulos, cfg) do melhor modelo de out_dir.

    Usa o config_usado.json da própria pasta, então reconstrói exatamente a mesma
    divisão treino/validação com que aquele modelo foi treinado.
    """
    import torch
    from dataloader import get_dataloaders
    from evaluation import predict
    from train import build_model

    out_dir = Path(out_dir)
    cfg = json.loads((out_dir / "config_usado.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_dl, classes = get_dataloaders(cfg)
    model = build_model(len(classes)).to(device)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    y_true, probs = predict(model, val_dl, device, tta=tta)
    return (probs.argmax(1) == y_true).astype(int), y_true, cfg


def um_modelo(out_dir, tta):
    c, _, _ = val_correct(out_dir, tta)
    acc, lo, hi, _ = bootstrap_mean(c)
    se = np.sqrt(acc * (1 - acc) / len(c))
    print(f"\n{out_dir} ({'com' if tta else 'sem'} TTA), n = {len(c)} imagens de validação")
    print(f"  acurácia: {acc*100:.2f}%")
    print(f"  IC 95% (bootstrap): [{lo*100:.2f}%, {hi*100:.2f}%]  -> ±{(hi-lo)/2*100:.2f} pt")
    print(f"  conferência pela fórmula binomial: ±{1.96*se*100:.2f} pt")


def dois_modelos(dir_a, dir_b, tta):
    ca, ya, _ = val_correct(dir_a, tta)
    cb, yb, _ = val_correct(dir_b, tta)
    if len(ya) != len(yb) or not np.array_equal(ya, yb):
        print("AVISO: os dois modelos não usam a mesma divisão treino/validação "
              "(split_seed diferente?). A comparação pareada não vale.")
        return
    diff = ca - cb   # +1: só A acertou | 0: igual | -1: só B acertou
    media, lo, hi, _ = bootstrap_mean(diff)
    so_a = int(((ca == 1) & (cb == 0)).sum())
    so_b = int(((ca == 0) & (cb == 1)).sum())
    print(f"\nA = {dir_a} | B = {dir_b} ({'com' if tta else 'sem'} TTA), n = {len(ca)}")
    print(f"  acurácia A: {ca.mean()*100:.2f}% | acurácia B: {cb.mean()*100:.2f}%")
    print(f"  só A acertou: {so_a} imagens | só B acertou: {so_b} imagens")
    print(f"  diferença A - B: {media*100:+.2f} pt | IC 95%: [{lo*100:+.2f}, {hi*100:+.2f}] pt")
    if lo > 0 or hi < 0:
        print("  -> o IC não inclui 0: há indício de diferença real nesta validação.")
    else:
        print("  -> o IC inclui 0: não dá para distinguir os dois modelos.")


def resumo_seeds(dirs):
    if len(dirs) < 2:
        print("Passe pelo menos 2 pastas.")
        return
    accs = []
    for d in dirs:
        r = json.loads((Path(d) / "resumo.json").read_text(encoding="utf-8"))
        accs.append(r["melhor_acc_val"] * 100)
        print(f"  {d}: {accs[-1]:.2f}%")
    a = np.array(accs)
    dp = a.std(ddof=1)
    print(f"\nn = {len(a)} treinos | média {a.mean():.2f}% | desvio {dp:.2f} pt | "
          f"mín {a.min():.2f}% | máx {a.max():.2f}%")
    print(f"erro padrão da média: {dp/np.sqrt(len(a)):.2f} pt")


def main():
    args = sys.argv[1:]
    tta = "--tta" in args
    args = [a for a in args if a != "--tta"]
    if args and args[0] == "--seeds":
        resumo_seeds(args[1:])
    elif len(args) == 1:
        um_modelo(args[0], tta)
    elif len(args) == 2:
        dois_modelos(args[0], args[1], tta)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()