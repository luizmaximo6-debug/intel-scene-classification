# Classificação de cenas (Intel Image Classification) com ResNet18

Projeto de aprendizado em visão computacional: classificar imagens de 6 tipos de cena
(`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`) com **transfer learning** (ResNet18 pré-treinada
no ImageNet), dando atenção especial a **como medir se uma mudança realmente melhora o modelo**:
várias seeds, intervalos de confiança (bootstrap) e separação rigorosa entre validação e teste.

## Resultado

| | acurácia |
|---|---|
| **Teste** (`seg_test`, 3000 imagens, 5 seeds, com TTA) | **94,55% ± 0,22** (desvio entre seeds) |
| Validação (2807 imagens, 5 seeds, melhor época) | 93,84% ± 0,28 |

A incerteza pelo tamanho do conjunto de teste é de **±0,8 pt** (IC 95%), à parte da variação entre seeds.
O treino completo leva ~2,3 min numa RTX 4060 Ti (8 GB).

## Dados

[Intel Image Classification (Kaggle)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification):
imagens 150×150, 6 classes. **Os dados não estão neste repositório**; baixe do Kaggle e aponte os caminhos no `config.json`.

- `seg_train`: 14.034 imagens, divididas em 80/20 **estratificado** (11.227 treino / 2.807 validação, divisão fixa por `split_seed`).
- `seg_test`: 3.000 imagens rotuladas, usadas **só no final** para reportar o resultado.
- `seg_pred`: 7.301 imagens sem rótulo (usadas apenas para gerar `submission.csv`).

## Método

- **Modelo:** ResNet18 (pesos ImageNet), última camada trocada por 512→6.
- **Duas fases:** (1) só a cabeça, backbone congelado, 3 épocas, lr 1e-3; (2) ajuste fino de toda a rede, 8 épocas, lr 3e-4.
- **Treino:** AdamW (weight decay 1e-2), OneCycleLR, `label_smoothing` 0,1, batch 64, imagens 160×160.
- **Augmentation:** recorte aleatório (70–100%), espelhamento horizontal, variação de cor 0,2. Sem espelhamento vertical (cenas têm "em cima" e "embaixo").
- **Seleção:** melhor época pela acurácia de validação (`best.pt`).
- **TTA:** média das probabilidades da imagem original e espelhada.

## Como as comparações foram feitas

1. **Todas as comparações de configuração usam a validação.** O `seg_test` só é aberto no fim, para a configuração escolhida.
2. **Uma mudança por vez** em relação ao base, cada uma com 3 seeds (o base tem 5).
3. **Seeds:** a seed muda só o treino (pesos iniciais, ordem dos lotes, augmentation); a divisão treino/validação é fixa.
4. **Veredito** por IC 95% da diferença de médias: "melhor", "pior" ou "empate" (IC inclui zero).
5. **Bootstrap** (`bootstrap.py`) para o IC de um modelo e para comparar dois modelos de forma pareada.

## Experimentos (validação, 2807 imagens)

| experimento | mudança | n | acc val (%) | Δ vs. base [IC 95%] | veredito | treino (s) |
|---|---|---|---|---|---|---|
| base | – | 5 | 93,84 ± 0,28 | – | – | 136 |
| img224 | `img_size` 224 | 3 | 94,10 ± 0,16 | +0,26 [−0,40; +0,92] | empate | 225 |
| lr1e4 | `lr_finetune` 1e-4 | 3 | 93,99 ± 0,14 | +0,15 [−0,48; +0,79] | empate | 142 |
| semaug | sem augmentation | 3 | 93,98 ± 0,07 | +0,14 [−0,41; +0,70] | empate | 137 |
| ep15 | 15 épocas de ajuste fino | 3 | 93,75 ± 0,13 | −0,08 [−0,70; +0,53] | empate | 218 |
| lr1e3 | `lr_finetune` 1e-3 | 3 | 93,45 ± 0,02 | −0,38 [−0,92; +0,15] | empate | 146 |
| ls0 | `label_smoothing` 0 | 3 | 93,43 ± 0,06 | −0,41 [−0,95; +0,14] | empate | 140 |

Tabela completa (incluindo execuções avulsas anteriores): [`resultados_auto.md`](resultados_auto.md).
Diário dos experimentos: [`experimentos.md`](experimentos.md).

## O que aprendi

- **Nenhuma das 6 mudanças superou o base além do ruído.** Com 3 seeds contra 5, só se enxergam diferenças acima de ~0,6 pt;
  se há algum efeito, ele é menor que isso. Sem repetir com seeds, execuções isoladas teriam apontado "vencedores" que eram só sorte
  (duas seeds da *mesma* configuração diferiram em 0,64 pt).
- **Mais custo não comprou nada mensurável:** imagem 224 (+65% de tempo) e 15 épocas (+60%) ficaram em empate.
- **Indício, não conclusão:** todas as execuções com `label_smoothing` 0 ficaram abaixo da pior seed do base (~−0,4 pt).
  Foram 6 comparações, então um falso positivo ao acaso era plausível.
- **Os erros são sistemáticos:** `glacier`↔`mountain` e `buildings`→`street` em todas as seeds e configurações; cerca de
  69% dos erros de um modelo também foram erros do outro (comparação pareada), sugerindo um núcleo de imagens ambíguas.
- **O teste foi ~0,7 pt mais alto que a validação** em todos os modelos: o `seg_test` parece um pouco mais fácil que a nossa validação.
  A melhor seed na validação não foi a melhor no teste, então escolher a "seed campeã" seria apenas sorte.
- **Velocidade (RTX 4060 Ti):** ~1250 img/s no ajuste fino (limitado pela GPU), ~2000 img/s na fase da cabeça (limitada pelo
  carregamento de dados), ~4800 img/s de inferência só do modelo.

## Estrutura do repositório

| arquivo | função |
|---|---|
| `config.example.json` | modelo de configuração (copie para `config.json` e ajuste os caminhos) |
| `dataloader.py` | leitura dos dados, divisão estratificada, augmentation |
| `train.py` | treino em duas fases; salva `best.pt`, `resumo.json`, `history.json`, `config_usado.json` |
| `evaluation.py` | métricas, matriz de confusão, TTA, benchmark de inferência |
| `test.py` | avaliação no `seg_test` e geração do `submission.csv` |
| `experimentos.py` | roda experimentos com várias seeds, nunca sobrescreve pastas e gera `resultados_auto.md/.csv` |
| `grade.json` | lista de experimentos de hiperparâmetros |
| `rodar_seeds.py` | roda seeds do base e avalia pastas no `seg_test` (`--teste`) |
| `bootstrap.py` | IC por bootstrap (um modelo, comparação pareada, resumo de seeds) |
| `outputs_*/` | resultados de cada execução (apenas JSONs; os `.pt` ficam de fora) |

## Como reproduzir

```bash
pip install torch torchvision scikit-learn numpy pandas   # com GPU NVIDIA, instale o torch pelo índice CUDA do PyTorch
cp config.example.json config.json                         # ajuste os 3 caminhos dos dados
python train.py                                            # treina com o config.json
python test.py                                             # avalia no seg_test
python experimentos.py --grade grade.json                  # bateria de experimentos (~50 min)
python rodar_seeds.py --teste                              # teste final das seeds do base
python bootstrap.py outputs_seed1                          # IC 95% por bootstrap de um modelo
```

## Limitações e próximos passos

- Uma única arquitetura (ResNet18) e uma única divisão treino/validação.
- Só 3 seeds por configuração: efeitos menores que ~0,6 pt não são detectáveis.
- A hipótese de imagens ambíguas ou com rótulo errado ainda não foi verificada visualmente (análise de erros).
- Não foram testados: outras arquiteturas, treino sem pesos pré-treinados, `weight_decay`, tamanho de batch.

Projeto feito para aprendizado; a competição original já estava encerrada.
