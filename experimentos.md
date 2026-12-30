# Experimentos
Baseline (defaut)
//-"data_dir": "C:/Users/luiz_/OneDrive/Área de Trabalho/Kaggle-desafio/archive/seg_train/seg_train",
 "seg_test_dir": "C:/Users/luiz_/OneDrive/Área de Trabalho/Kaggle-desafio/archive/seg_test/seg_test",
"test_dir": "C:/Users/luiz_/OneDrive/Área de Trabalho/Kaggle-desafio/archive/seg_pred/seg_pred",
  "output_dir": "outputs",
  "seed": 42,
  "img_size": 160,
  "val_split": 0.2,
  "batch_size": 64,
  "num_workers": 2,
  "epochs_head": 3,
  "epochs_finetune": 8,
  "lr_head": 0.001,
  "lr_finetune": 0.0003,
  "label_smoothing": 0.1//


Baseline: exp01. Cada experimento muda **uma** coisa em relação ao baseline.
Seleção pela acurácia de validação (2807 imgs, ruído ≈ ±0,4 pt). O seg_test só no final.

| id | mudança (vs. baseline) | acc val | acc val TTA | melhor época | treino (s) | img/s | observação | pasta |
|---|---|---|---|---|---|---|---|---|
| exp01 | — (baseline: lr_finetune 3e-4, 2 workers) | 93,87 | 94,05 | — | — | — | erros: glacier↔mountain, buildings→street | outputs_exp01 |
| exp02 | lr_finetune 1e-4 | 94,12 | 94,23 | 94,77 | – | – | – | uma execução; dentro do ruído | `outputs_exp02` |
| exp03 | nenhuma (repetição do baseline; confirmar lr no config_usado.json) | 93,77 | 94,12 | ajuste fino 8 | 341,5 | ~580 | mesma config do exp01 com 0,1 pt de diferença: ruído entre rodadas | outputs_exp03 |
| exp04 | num_workers 2→4 + persistent_workers | 93,98 | 94,34 | ajuste fino 7 | 146,3 | ~1100 | acurácia ≈ baseline; treino 2,4× mais rápido | outputs_exp04 |
| demoA | augment true→false + label_smoothing 0,1→0 | 93,80 | 93,73 | ajuste fino 8 | 128,6 | cabeça ~3500 / ajuste ~1220 | loss treino 0,002 vs val 0,278: overfit; acurácia ≈ baseline; val loss mínima na época 1 | outputs_demo_sem_augment |
| demoB | controle: augment true, label_smoothing 0 | 93,37 | 93,12 | ajuste fino 7 | 141,0 | cabeça ~1800 / ajuste ~1200 | loss treino 0,031 vs val 0,233: distância 0,20 (menor que sem augment) | outputs_demo_com_augment |
| demoC1 | controle (augment true, ls 0) com 30 épocas | 93,44 | 93,12 | ajuste fino 26 | 363,5 | ~1240 | val loss mínima na época 2 (0,213), depois ~0,35; treino 0,004; sem ganho de acurácia vs 8 épocas | outputs_demoC_30ep_aug |
| demoC2 | sem augment, 30 épocas, ls 0 | 93,30 | 93,23 | ajuste fino 25 | 359,6 | ~1240 | val loss mínima época 2 (0,215), pico 0,476 na época 8, final 0,379; treino 0,0008; instável no pico do lr | outputs_demoC_30ep_noaug |