"""Roda o treino base com várias seeds e resume média, desvio e nº de seeds necessário.

Uso (na pasta do projeto):
    python rodar_seeds.py                 # seeds 1..5
    python rodar_seeds.py 1 2 3 4 5 6 7   # seeds à escolha
    python rodar_seeds.py --set img_size=224 --prefix img224 1 2 3
                                          # outra configuração: muda só o que está em --set,
                                          # salva em outputs_img224_seed<s> e compara com o base
    python rodar_seeds.py --resumo        # refaz o resumo das pastas já prontas (base)
    python rodar_seeds.py --resumo img224 # idem para o prefixo img224
    python rodar_seeds.py --teste         # avalia no seg_test os modelos de outputs_seed* (sem treinar)
    python rodar_seeds.py --teste outputs_a outputs_b   # idem, só nessas pastas

O que ele faz, para cada seed s:
  1. guarda uma cópia do config.json
  2. escreve um config.json com seed=s, split_seed=42, output_dir=outputs_seed<s>
     e os hiperparâmetros da configuração base (fixados abaixo)
  3. roda `python train.py`
  4. restaura o config.json original (mesmo se você apertar Ctrl+C)
Pastas que já têm resumo.json são puladas, então dá para parar e continuar depois.
"""
import json
import math
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
CONFIG = AQUI / "config.json"

# Configuração base: só o que define o experimento. Caminhos vêm do config.json atual.
BASE = {
    "split_seed": 42,        # divisão treino/val fixa, igual à dos experimentos anteriores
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

# valores críticos t de Student (bicaudal, 95%) para df = n-1
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def estatisticas(accs):
    """Imprime média, desvio, IC (t de Student) e n necessário para uma lista de acurácias (%)."""
    n = len(accs)
    if n < 2:
        print("\nPrecisa de pelo menos 2 execuções para calcular desvio.")
        return
    media = st.mean(accs)
    s = st.stdev(accs)                     # desvio amostral (n-1)
    ep = s / math.sqrt(n)                  # erro padrão da média
    t = T95.get(n - 1, 1.96)
    print(f"\nn = {n} seeds")
    print(f"média = {media:.2f}%   desvio padrão (s) = {s:.2f} pt   "
          f"min–max = {min(accs):.2f}–{max(accs):.2f}")
    print(f"erro padrão da média = s/√n = {ep:.2f} pt")
    print(f"IC 95% da média (t de Student) = [{media - t * ep:.2f}, {media + t * ep:.2f}]")

    print("\nQuantas seeds para a média ter incerteza ±Δ (95%)?   n ≈ (1,96·s/Δ)²")
    for d in (0.5, 0.3, 0.2, 0.1):
        need = math.ceil((1.96 * s / d) ** 2) if s > 0 else 1
        print(f"  Δ = ±{d:.1f} pt  ->  n ≈ {need}")
    print("\nObs.: com poucas seeds, s é ele mesmo incerto; use como ordem de grandeza.")


def resumir(pastas):
    """Lê resumo.json de cada pasta (validação) e imprime a tabela + estatísticas."""
    accs = []
    print("\nseed/pasta               acc val (%)   melhor época   treino (s)")
    for p in pastas:
        r = json.loads((Path(p) / "resumo.json").read_text(encoding="utf-8"))
        a = 100 * r["melhor_acc_val"]
        accs.append(a)
        print(f"{Path(p).name:<24} {a:>9.2f} {str(r.get('melhor_epoca', '?')):>14} "
              f"{r.get('tempo_treino_total_s', float('nan')):>12.1f}")
    estatisticas(accs)
    print("Obs.: 'melhor_acc_val' é a melhor época; tende a ser um pouco otimista.")


def acc_das_pastas(pastas):
    return [100 * json.loads((Path(p) / "resumo.json").read_text(encoding="utf-8"))["melhor_acc_val"]
            for p in pastas]


def comparar(novo, base, nome_novo):
    """Diferença de médias (novo - base) com IC 95% e veredito. Listas de acurácias em %."""
    n1, n2 = len(novo), len(base)
    if n1 < 2 or n2 < 2:
        print("\nPrecisa de >= 2 seeds em cada lado para comparar.")
        return
    m1, m2 = st.mean(novo), st.mean(base)
    s1, s2 = st.stdev(novo), st.stdev(base)
    ep = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
    t = T95.get(min(n1, n2) - 1, 1.96)       # conservador
    d = m1 - m2
    lo, hi = d - t * ep, d + t * ep
    print(f"\n=== {nome_novo} contra o base ===")
    print(f"{nome_novo}: {m1:.2f}% ± {s1:.2f} (n={n1})   base: {m2:.2f}% ± {s2:.2f} (n={n2})")
    print(f"diferença das médias = {d:+.2f} pt   IC 95% = [{lo:+.2f}, {hi:+.2f}]")
    if lo > 0:
        print("-> MELHOR que o base (o IC fica todo acima de zero).")
    elif hi < 0:
        print("-> PIOR que o base (o IC fica todo abaixo de zero).")
    else:
        print("-> NÃO dá para distinguir do base (o IC inclui zero): trate como empate.")


def acuracias_teste(caminho):
    """Procura em teste.json os números que parecem acurácia. Devolve {chave: valor em %}."""
    d = json.loads(Path(caminho).read_text(encoding="utf-8"))
    achados = {}
    def varre(x, prefixo=""):
        if isinstance(x, dict):
            for k, v in x.items():
                varre(v, f"{prefixo}{k}.")
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            nome = prefixo[:-1]
            if "acc" in nome.lower():
                achados[nome] = 100 * x if x <= 1 else x
    varre(d)
    return achados


def testar(pastas):
    """Roda test.py (avaliação no seg_test) para cada pasta e resume. NÃO treina."""
    original = CONFIG.read_text(encoding="utf-8")
    shutil.copy(CONFIG, AQUI / "config.backup.json")
    base = json.loads(original)
    try:
        for p in pastas:
            p = Path(p)
            if not (p / "best.pt").exists():
                print(f"[{p.name}] sem best.pt, pulando.")
                continue
            cfg = {**base, "output_dir": p.name}
            CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n=== teste: {p.name} ===", flush=True)
            r = subprocess.run([sys.executable, "test.py"], cwd=AQUI)
            if r.returncode != 0:
                print("test.py falhou; parando para você ver o erro acima.")
                break
    finally:
        CONFIG.write_text(original, encoding="utf-8")
        print("\nconfig.json original restaurado.")

    tabelas = {}
    for p in pastas:
        f = Path(p) / "teste.json"
        if f.exists():
            tabelas[Path(p).name] = acuracias_teste(f)
    if not tabelas:
        print("Nenhum teste.json encontrado.")
        return
    chaves = list(next(iter(tabelas.values())).keys())
    print("\nChaves de acurácia encontradas em teste.json:", chaves)
    if not chaves:
        print("Não achei nenhuma chave com 'acc'. Abra um teste.json e me mande o conteúdo.")
        return
    escolhida = next((k for k in chaves if "tta" in k.lower()), chaves[0])

    def val_de(nome):
        f = Path(nome) / "resumo.json"
        if not f.exists():
            f = AQUI / nome / "resumo.json"
        if f.exists():
            return 100 * json.loads(f.read_text(encoding="utf-8"))["melhor_acc_val"]
        return float("nan")

    print("\npasta                       acc val (%) | " + " | ".join(f"teste: {k}" for k in chaves))
    for nome, d in tabelas.items():
        cols = " | ".join(f"{d.get(k, float('nan')):>{len('teste: ' + k)}.2f}" for k in chaves)
        print(f"{nome:<27} {val_de(nome):>10.2f} | {cols}")

    sao_seeds = all("seed" in n for n in tabelas)
    if sao_seeds:
        print(f"\n(Estatística sobre a chave '{escolhida}')")
        estatisticas([d[escolhida] for d in tabelas.values() if escolhida in d])
        print("Obs.: este desvio mede só a variação do TREINO. O ruído de amostragem do")
        print("      conjunto de teste (~±0,8 pt p/ 3000 imgs) é à parte.")
    else:
        print("\nAs pastas são configurações diferentes (não seeds): sem média/desvio.")
        print("Obs.: com 3000 imagens de teste, cada número tem ±~0,8 pt (95%); diferenças")
        print("      menores que isso entre configurações são empate. Não escolha config pelo teste.")


def rodar(seeds, extras=None, prefixo=None):
    original = CONFIG.read_text(encoding="utf-8")
    backup = AQUI / "config.backup.json"
    shutil.copy(CONFIG, backup)
    base = json.loads(original)
    pastas = []
    try:
        for s in seeds:
            out = f"outputs_{prefixo}_seed{s}" if prefixo else f"outputs_seed{s}"
            pastas.append(AQUI / out)
            if (AQUI / out / "resumo.json").exists():
                print(f"[seed {s}] {out}/resumo.json já existe, pulando.")
                continue
            cfg = {**base, **BASE, **(extras or {}), "seed": s, "output_dir": out}
            CONFIG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\n=== seed {s} -> {out} ===", flush=True)
            t0 = time.time()
            r = subprocess.run([sys.executable, "train.py"], cwd=AQUI)
            print(f"[seed {s}] terminou em {time.time() - t0:.0f}s (código {r.returncode})")
            if r.returncode != 0:
                print("Treino falhou; parando para você ver o erro acima.")
                break
    finally:
        CONFIG.write_text(original, encoding="utf-8")
        print("\nconfig.json original restaurado.")
    return [p for p in pastas if (p / "resumo.json").exists()]


def _valor(txt):
    try:
        return json.loads(txt)          # 224 -> int, 0.001 -> float, true -> True
    except ValueError:
        return txt                      # texto puro


def main():
    args = sys.argv[1:]
    if args and args[0] == "--teste":
        pastas = [AQUI / a for a in args[1:]] or sorted(AQUI.glob("outputs_seed*"))
        testar(pastas)
        return
    if args and args[0] == "--resumo":
        padrao = f"outputs_{args[1]}_seed*" if len(args) > 1 else "outputs_seed*"
        pastas = [p for p in sorted(AQUI.glob(padrao)) if (p / "resumo.json").exists()]
        if pastas:
            resumir(pastas)
            if len(args) > 1:
                base = [p for p in sorted(AQUI.glob("outputs_seed*")) if (p / "resumo.json").exists()]
                comparar(acc_das_pastas(pastas), acc_das_pastas(base), args[1])
        return

    extras, prefixo, seeds, i = {}, None, [], 0
    while i < len(args):
        if args[i] == "--set":
            k, v = args[i + 1].split("=", 1)
            extras[k] = _valor(v)
            i += 2
        elif args[i] == "--prefix":
            prefixo = args[i + 1]
            i += 2
        else:
            seeds.append(int(args[i]))
            i += 1
    if extras and not prefixo:
        sys.exit("Com --set você precisa de --prefix (nome da configuração), "
                 "senão sobrescreveria as pastas do base.")
    seeds = seeds or [1, 2, 3, 4, 5]
    if extras:
        print("Mudanças em relação ao base:", extras)
    pastas = rodar(seeds, extras, prefixo)
    if pastas:
        resumir(pastas)
        if prefixo:
            base = [p for p in sorted(AQUI.glob("outputs_seed*")) if (p / "resumo.json").exists()]
            comparar(acc_das_pastas(pastas), acc_das_pastas(base), prefixo)


if __name__ == "__main__":
    main()