import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms as T

# Estatísticas da ImageNet: a rede pré-treinada espera entradas nessa escala
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_config(path=None):
    """Lê o config.json que está ao lado deste arquivo (funciona de qualquer pasta)."""
    path = Path(path) if path else Path(__file__).parent / "config.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_transforms(img_size):
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),            # sem flip vertical: céu em cima, mar embaixo
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def _loader_kwargs(cfg):
    nw = cfg["num_workers"]
    # persistent_workers: mantém os processos vivos entre épocas (evita o custo de
    # recriá-los a cada passada, que no Windows é alto)
    return dict(batch_size=cfg["batch_size"], num_workers=nw,
                pin_memory=True, persistent_workers=nw > 0)


def get_dataloaders(cfg):
    """Devolve train_dl, val_dl e a lista de nomes das classes."""
    train_tf, eval_tf = get_transforms(cfg["img_size"])

    # Duas visões da mesma pasta: treino com augmentation, validação sem
    ds_train = datasets.ImageFolder(cfg["data_dir"], transform=train_tf if cfg.get("augment", True) else eval_tf)
    ds_val = datasets.ImageFolder(cfg["data_dir"], transform=eval_tf)

    idx = np.arange(len(ds_train))
    tr_idx, va_idx = train_test_split(
        idx, test_size=cfg["val_split"],
        stratify=ds_train.targets, random_state=cfg.get("split_seed", cfg["seed"]),
    )

    kw = _loader_kwargs(cfg)
    train_dl = DataLoader(Subset(ds_train, tr_idx), shuffle=True, **kw)
    val_dl = DataLoader(Subset(ds_val, va_idx), shuffle=False, **kw)
    return train_dl, val_dl, ds_train.classes


class UnlabeledImages(Dataset):
    """Imagens soltas, sem rótulo (para o test.py). Devolve (tensor, nome do arquivo)."""

    def __init__(self, folder, tf):
        self.files = sorted(Path(folder).glob("*.jpg"))
        self.tf = tf

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.tf(img), self.files[i].name


def get_test_loader(cfg):
    _, eval_tf = get_transforms(cfg["img_size"])
    ds = UnlabeledImages(cfg["test_dir"], eval_tf)
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False,
                      num_workers=cfg["num_workers"])


if __name__ == "__main__":   # teste rápido: python dataloader.py
    cfg = load_config()
    train_dl, val_dl, classes = get_dataloaders(cfg)
    x, y = next(iter(train_dl))
    print("classes:", classes)
    print("treino:", len(train_dl.dataset), "| validação:", len(val_dl.dataset))
    print("batch:", x.shape, y[:10])