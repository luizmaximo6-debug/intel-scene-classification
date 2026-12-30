# Resultados (gerado automaticamente; não edite)

Validação = melhor época, sem TTA. Δ = média do experimento menos média do base, com IC 95%.
'empate' = o IC inclui zero. Experimentos com n=1 usam o ruído medido no base.

| experimento | mudança vs. base | n | acc val (%) | min–max | Δ vs. base [IC 95%] | veredito | acc teste (%) | treino (s) |
|---|---|---|---|---|---|---|---|---|
| base | base | 5 | 93,84 ± 0,28 | 93,59–94,23 | – | – | – | 136 |
| demoC_30ep_aug | label_smoothing=0.0, epochs_finetune=30 | 1 | 93,44 | 93,44–93,44 | -0,40 [-1,23; +0,44] | empate | 94,23 | 364 |
| demoC_30ep_noaug | label_smoothing=0.0, augment=False, epochs_finetune=30 | 1 | 93,30 | 93,30–93,30 | -0,54 [-1,37; +0,30] | empate | 93,63 | 360 |
| demo_sem_augment | label_smoothing=0.0 | 1 | 93,37 | 93,37–93,37 | -0,47 [-1,30; +0,37] | empate | 94,23 | 141 |
| ep15 | epochs_finetune=15 | 3 | 93,75 ± 0,13 | 93,62–93,87 | -0,08 [-0,70; +0,53] | empate | – | 217 |
| exp04 | – | 1 | 93,84 | 93,84–93,84 | +0,00 [-0,83; +0,84] | empate | 94,83 | 133 |
| img224 | img_size=224 | 3 | 94,10 ± 0,16 | 93,94–94,26 | +0,26 [-0,40; +0,92] | empate | – | 225 |
| lr1e3 | lr_finetune=0.001 | 3 | 93,45 ± 0,02 | 93,44–93,48 | -0,38 [-0,92; +0,15] | empate | – | 146 |
| lr1e4 | lr_finetune=0.0001 | 3 | 93,99 ± 0,14 | 93,84–94,12 | +0,15 [-0,48; +0,79] | empate | – | 142 |
| ls0 | label_smoothing=0.0 | 3 | 93,43 ± 0,06 | 93,37–93,48 | -0,41 [-0,95; +0,14] | empate | – | 140 |
| semaug | augment=False | 3 | 93,98 ± 0,07 | 93,91–94,05 | +0,14 [-0,41; +0,70] | empate | – | 137 |
