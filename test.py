import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from dataloader import get_test_loader, get_transforms, load_config
from evaluation import benchmark_inference, full_report
from train import build_model


def main():
    cfg = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(cfg["output_dir"])

    classes = json.loads((out_dir / "classes.json").read_text(encoding="utf-8"))
    model = build_model(len(classes)).to(device)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    model.eval()

    # 1) Nota honesta: seg_test tem rótulos e nunca participou de nenhuma decisão
    _, eval_tf = get_transforms(cfg["img_size"])
    ds = datasets.ImageFolder(cfg["seg_test_dir"], transform=eval_tf)
    assert ds.classes == classes, "classes do seg_test diferentes das do treino"
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                    num_workers=cfg["num_workers"])

    # Velocidade do modelo puro (sem ler disco)
    ips = benchmark_inference(model, device, cfg["img_size"], cfg["batch_size"])
    print(f"Modelo puro: {ips:.0f} img/s ({1000/ips:.2f} ms por imagem)")

    # Tempo real no seg_test (com leitura de disco e TTA)
    t0 = time.perf_counter()
    acc = full_report(model, dl, device, classes, tta=True)
    if device == "cuda":
        torch.cuda.synchronize()
    t_test = time.perf_counter() - t0
    print(f"Tempo no seg_test ({len(ds)} imgs, com disco e TTA): {t_test:.1f}s")
    print(f"\nAcurácia no seg_test: {acc:.4f}")

    # 2) Previsões para imagens sem rótulo -> CSV no formato id,label
    names, preds = [], []
    with torch.no_grad():
        for x, fnames in get_test_loader(cfg):
            x = x.to(device)
            probs = model(x).softmax(1) + model(torch.flip(x, dims=[3])).softmax(1)  # TTA
            preds += probs.argmax(1).cpu().tolist()
            names += list(fnames)

    sub = pd.DataFrame({
        "id": [Path(n).stem for n in names],          # "42.jpg" -> "42"
        "label": [classes[i] for i in preds],         # nome da classe, não o índice
    })
    sub.to_csv(out_dir / "submission.csv", index=False)
    print("\nsubmission.csv:", len(sub), "linhas")
    print(sub["label"].value_counts())
    print(sub.head())

    # Resumo do teste para a tabela de experimentos
    teste = {
        "acc_seg_test_tta": round(acc, 4),
        "modelo_puro_img_por_s": round(ips, 1),
        "tempo_seg_test_s": round(t_test, 1),
        "n_seg_test": len(ds),
    }
    (out_dir / "teste.json").write_text(json.dumps(teste, indent=2), encoding="utf-8")
    print(teste)


if __name__ == "__main__":
    main()