"""experimentos.py: roda experimentos com várias seeds, nunca sobrescreve e registra tudo sozinho.

Uso (na pasta do projeto, junto do train.py):
  python experimentos.py --nome lr1e3 --set lr_finetune=0.001 --seeds 3
  python experimentos.py --grade grade.json            # vários experimentos em sequência
  python experimentos.py --tabela                      # só refaz a tabela, sem treinar
  python experimentos.py --grade grade.json --teste    # também avalia no seg_test (só no final!)

Regras:
  * cada experimento vai para pastas outputs_<nome>_seed<s>; pasta pronta (com resumo.json) é PULADA,
    nunca sobrescrita. Se o --nome já existe com outra configuração, o script para com erro.
  * as tabelas (resultados_auto.csv e resultados_auto.md) são refeitas a partir das pastas, então
    incluem também os experimentos antigos (outputs_exp04, outputs_demoC_*, ...) e o base (outputs_seed1..5).
  * o config.json original é restaurado no fim, mesmo com Ctrl+C.
"""
import argparse
import csv
import json
import math
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CONFIG = AQUI / "config.json"

# Configuração base (a mesma do rodar_seeds.py). --set sobrescreve só o que for pedido.
BASE = {
    "split_seed": 42,
    "img_size": 160,
    "val_split": 0.2,
    "batch_size": 64,
    "num_workers": 4,
    "epochs_head": 3,
    "epochs_finetune": 8,
    "lr_head": 0.001,
    "lr_finetune": 0.0003,
    "label_smoothing": 0.1,
    "augment": True,
}
# Chaves que definem "o que é o experimento" (num_workers fica de fora: só muda velocidade).
HIPER = ["lr_head", "lr_finetune", "label_smoothing", "augment", "epochs_head",
         "epochs_finetune", "img_size", "batch_size", "val_split", "split_seed"]
PADRAO = {"augment": True}          # valor quando a chave não existe num config_usado antigo
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
NOME_PASTA = re.compile(r"^(?:(.*)_)?seed(\d+)$")


# ----------------------------------------------------------------- leitura das pastas
def valor(cfg, k):
    if k == "split_seed":
        return cfg.get("split_seed", cfg.get("seed"))
    return cfg.get(k, PADRAO.get(k))


def ler(p, arq):
    f = Path(p) / arq
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def acc_val(p):
    return 100 * ler(p, "resumo.json")["melhor_acc_val"]


def acc_teste(p):
    x = ler(p, "teste.json").get("acc_seg_test_tta")
    if x is None:
        return None
    return 100 * x if x <= 1 else x


def grupos():
    """{nome do experimento: [pastas]} a partir de outputs_* que têm resumo.json."""
    g = {}
    for p in sorted(AQUI.glob("outputs_*")):
        if not (p / "resumo.json").exists():
            continue
        resto = p.name[len("outputs_"):]
        m = NOME_PASTA.match(resto)
        nome = (m.group(1) or "base") if m else resto
        g.setdefault(nome, []).append(p)
    return g


def mudanca(cfg, cfg_base):
    dif = []
    for k in HIPER:
        a, b = valor(cfg, k), valor(cfg_base, k)
        if a != b:
            dif.append(f"{k}={a}")
    return ", ".join(dif) if dif else "–"


# ----------------------------------------------------------------- estatística
def comparar(novo, base):
    """(diferença de médias, IC95 baixo, IC95 alto, veredito) ou None."""
    n1, n2 = len(novo), len(base)
    if n2 < 2:
        return None
    s2 = st.stdev(base)
    s1 = st.stdev(novo) if n1 >= 2 else s2     # 1 execução: usa o ruído medido no base
    se = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    t = T95.get((min(n1, n2) if n1 >= 2 else n2) - 1, 1.96)
    d = st.mean(novo) - st.mean(base)
    lo, hi = d - t * se, d + t * se
    ver = "melhor" if lo > 0 else ("pior" if hi < 0 else "empate")
    return d, lo, hi, ver


def linhas_tabela():
    g = grupos()
    base = g.get("base", [])
    cfg_base = ler(base[0], "config_usado.json") if base else {}
    vals_base = [acc_val(p) for p in base]
    ordem = (["base"] if base else []) + sorted(k for k in g if k != "base")
    out = []
    for nome in ordem:
        ps = g[nome]
        vs = [acc_val(p) for p in ps]
        ts = [t for t in (acc_teste(p) for p in ps) if t is not None]
        tempos = [ler(p, "resumo.json").get("tempo_treino_total_s") for p in ps]
        tempos = [t for t in tempos if t]
        cfg = ler(ps[0], "config_usado.json")
        r = {
            "nome": nome,
            "mudanca": "base" if nome == "base" else (mudanca(cfg, cfg_base) if cfg and cfg_base else "?"),
            "n": len(vs),
            "val_media": st.mean(vs),
            "val_std": st.stdev(vs) if len(vs) > 1 else None,
            "val_min": min(vs), "val_max": max(vs),
            "teste_media": st.mean(ts) if ts else None,
            "teste_n": len(ts),
            "treino_s": st.mean(tempos) if tempos else None,
            "dif": None, "lo": None, "hi": None, "veredito": "",
        }
        if nome != "base":
            c = comparar(vs, vals_base)
            if c:
                r["dif"], r["lo"], r["hi"], r["veredito"] = c
        out.append(r)
    return out


def f(x, d=2):
    return "–" if x is None else f"{x:.{d}f}".replace(".", ",")


def escrever_tabelas():
    rows = linhas_tabela()
    if not rows:
        print("Nenhuma pasta com resumo.json encontrada.")
        return
    with open(AQUI / "resultados_auto.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["nome", "mudanca", "n_seeds", "acc_val_media", "acc_val_std", "acc_val_min",
                    "acc_val_max", "dif_vs_base", "ic95_baixo", "ic95_alto", "veredito",
                    "acc_teste_media", "treino_s_medio"])
        for r in rows:
            w.writerow([r["nome"], r["mudanca"], r["n"], round(r["val_media"], 3),
                        "" if r["val_std"] is None else round(r["val_std"], 3),
                        round(r["val_min"], 3), round(r["val_max"], 3),
                        "" if r["dif"] is None else round(r["dif"], 3),
                        "" if r["lo"] is None else round(r["lo"], 3),
                        "" if r["hi"] is None else round(r["hi"], 3), r["veredito"],
                        "" if r["teste_media"] is None else round(r["teste_media"], 3),
                        "" if r["treino_s"] is None else round(r["treino_s"], 1)])
    linhas = [
        "# Resultados (gerado automaticamente; não edite)\n",
        "Validação = melhor época, sem TTA. Δ = média do experimento menos média do base, com IC 95%.",
        "'empate' = o IC inclui zero. Experimentos com n=1 usam o ruído medido no base.\n",
        "| experimento | mudança vs. base | n | acc val (%) | min–max | Δ vs. base [IC 95%] | veredito | acc teste (%) | treino (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        val = f(r["val_media"]) + (f" ± {f(r['val_std'])}" if r["val_std"] is not None else "")
        dif = "–" if r["dif"] is None else f"{r['dif']:+.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}]".replace(".", ",")
        teste = f(r["teste_media"]) + (f" (n={r['teste_n']})" if r["teste_n"] > 1 else "")
        linhas.append(f"| {r['nome']} | {r['mudanca']} | {r['n']} | {val} | "
                      f"{f(r['val_min'])}–{f(r['val_max'])} | {dif} | {r['veredito'] or '–'} | "
                      f"{teste} | {f(r['treino_s'], 0)} |")
    (AQUI / "resultados_auto.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\n" + "\n".join(linhas[5:]))
    print("\nSalvo em resultados_auto.md e resultados_auto.csv")


# ----------------------------------------------------------------- execução
def gravar(cfg):
    CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def valor_cli(txt):
    try:
        return json.loads(txt)          # 224 -> int, 0.001 -> float, true -> True
    except ValueError:
        return txt


def checar_existente(p, cfg):
    stored = ler(p, "config_usado.json")
    if not stored:
        return
    for k in HIPER:
        a, b = valor(stored, k), valor(cfg, k)
        if a != b:
            sys.exit(f"ERRO: {p.name} já existe com {k}={a}, mas o pedido tem {k}={b}.\n"
                     f"Use outro --nome (nunca reaproveite o nome de um experimento).")


def executar(nome, extras, seeds, base_cfg, com_teste):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_\-]*", nome) or NOME_PASTA.match(nome) or nome == "base" and extras:
        sys.exit("Nome inválido: use letras, números, _ ou -, e não termine em 'seedN' "
                 "nem use 'base' com --set.")
    print(f"\n######## {nome}  {extras or '(configuração base)'}  seeds=1..{seeds}")
    pastas = []
    for s in range(1, seeds + 1):
        out = f"outputs_{nome}_seed{s}"
        p = AQUI / out
        pastas.append(p)
        cfg = {**base_cfg, **BASE, **extras, "seed": s, "output_dir": out}
        if (p / "resumo.json").exists():
            checar_existente(p, cfg)
            print(f"[{out}] já pronta, pulando.")
            continue
        gravar(cfg)
        print(f"\n=== {out} ===", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "train.py"], cwd=AQUI)
        if r.returncode != 0:
            sys.exit(f"train.py falhou em {out}; veja o erro acima.")
        print(f"[{out}] terminou em {time.time() - t0:.0f}s")
    if com_teste:
        for p in pastas:
            if (p / "teste.json").exists() or not (p / "best.pt").exists():
                continue
            gravar({**base_cfg, **ler(p, "config_usado.json"), "output_dir": p.name})
            print(f"\n=== teste: {p.name} ===", flush=True)
            r = subprocess.run([sys.executable, "test.py"], cwd=AQUI)
            if r.returncode != 0:
                sys.exit(f"test.py falhou em {p.name}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--nome")
    ap.add_argument("--set", action="append", default=[], metavar="chave=valor")
    ap.add_argument("--seeds", type=int, default=None, help="padrão: 3")
    ap.add_argument("--grade", help="arquivo json com a lista de experimentos")
    ap.add_argument("--teste", action="store_true", help="também avalia no seg_test")
    ap.add_argument("--tabela", action="store_true", help="só refaz a tabela")
    a = ap.parse_args()

    if a.tabela:
        escrever_tabelas()
        return
    if not a.nome and not a.grade:
        ap.error("use --nome (com --set) ou --grade")

    if a.grade:
        g = json.loads(Path(a.grade).read_text(encoding="utf-8"))
        seeds = a.seeds or g.get("seeds", 3)
        lista = [(e["nome"], e.get("set", {})) for e in g["experimentos"]]
    else:
        seeds = a.seeds or 3
        extras = {}
        for kv in a.set:
            k, v = kv.split("=", 1)
            extras[k] = valor_cli(v)
        lista = [(a.nome, extras)]

    original = CONFIG.read_text(encoding="utf-8")
    shutil.copy(CONFIG, AQUI / "config.backup.json")
    base_cfg = json.loads(original)
    t0 = time.time()
    try:
        for nome, extras in lista:
            executar(nome, extras, seeds, base_cfg, a.teste)
    finally:
        CONFIG.write_text(original, encoding="utf-8")
        print("\nconfig.json original restaurado.")
    print(f"Tempo total: {(time.time() - t0) / 60:.1f} min")
    escrever_tabelas()


if __name__ == "__main__":
    main()
