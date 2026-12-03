# Classificador de encaixe de parafuso (Teachable Machine)

Classificador que reconhece o tipo de encaixe na cabeça de um parafuso apresentado à webcam:
**Fenda**, **Phillips**, **Allen** e **background**. Amostras e treino no Teachable Machine (TM);
inferência, avaliação e gravação da demo em Python (`src/classificador_webcam.py`).

## Objetivo e critérios de aceitação

- Pelo menos 1000 amostras por classe de treino, nas 4 classes.
- Avaliação fora do TM (o número do TM usa uma fração aleatória do treino e é otimista): acurácia, F1 por
  classe e matriz de confusão num conjunto de teste separado no tempo.
- Demo em tempo real na webcam com luz e distâncias diferentes, gravada em vídeo.

## Estrutura

```
src/                    classificador_webcam.py, montar_dataset.py, gerar_dataset.py
modelo/                 keras_model.h5 e labels.txt do TM (2ª versão); modelo_v1/ = 1ª versão
resultados/             métricas, matriz de confusão e predições no teste
videos_originais/       3 vídeos 720x1280 de ~12 s (dados brutos, não editar)
dataset_real/           frames extraídos dos vídeos (ffmpeg, recorte 480x480 -> 224x224)
dataset_tm/             train/ (1000 por classe) e test/ (frames reais intactos) + metadata.csv
```

| Vídeo | Classe | Frames |
|---|---|---|
| `WhatsApp Video 2026-12-02 at 20.08.35.mp4` | phillips | 401 |
| `WhatsApp Video 2026-12-02 at 20.08.35(1).mp4` | fenda | 345 |
| `WhatsApp Video 2026-12-02 at 20.08.35(2).mp4` | allen | 372 |

`background` vem da região da mesa e do teclado (sem parafuso) dos mesmos vídeos.

## Pipeline

1. **Extração:** `ffmpeg -i <video> -vf "crop=480:480:120:460,scale=224:224" -q:v 2 dataset_real/<classe>/<classe>_%04d.jpg`
   (background: `crop=480:480:<x>:0`, x = 0 e 240).
2. **Montagem:** `python src/montar_dataset.py --src dataset_real --out dataset_tm`.
   Split temporal por vídeo (80% treino, 20% teste, intervalo de 15 frames entre os blocos). A augmentation
   (rotação, zoom, flip, gamma, brilho, cor, blur, ruído) só ocorre no treino, completando 1000 por classe.
   O teste é só frames reais. `metadata.csv` marca `real` ou `aug` e o frame-base.
3. **Treino:** no TM, upload de `dataset_tm/train/<classe>/`, export em Keras.
4. **Avaliação e demo:** `src/classificador_webcam.py`.

## Como rodar

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# avaliação no teste (gera resultados/test_metricas.txt e test_matriz_confusao.png)
python src/classificador_webcam.py pasta dataset_tm/test --sem-janela

# demo ao vivo gravando o vídeo; teclas f/p/a/b = classe real, x = limpa, q = sai
python src/classificador_webcam.py webcam --gravar resultados/demo.mp4

# vídeo novo (outra luz/distância), com a classe real conhecida
python src/classificador_webcam.py video novo.mp4 --classe-real phillips --sem-janela
```

O pré-processamento é o do TM (recorte quadrado central, 224x224, RGB, x/127.5 - 1). O `keras_model.h5` do TM
não carrega no Keras 3; o script usa o pacote `tf_keras`. Para webcam, mantenha o parafuso dentro do quadrado
branco do overlay, ocupando cerca de 1/4 da largura dele (escala do treino).

## Resultados

Duas versões do modelo (ambas treinadas no TM). O teste próprio vem dos mesmos vídeos do treino; o externo são
as 4042 imagens de [1PedroGabriel/CV_screw-head-classifier](https://github.com/1PedroGabriel/CV_screw-head-classifier)
(MIT, mesma atividade; usadas **só como teste**, não estão neste repositório).

| Versão | Teste próprio (300) | Externo (4042) | F1 macro externo |
|---|---|---|---|
| 1 (augmentation básica) | 1,000 | 0,545 | 0,472 |
| 2 (zoom-in, cor, fundo) | 1,000 | 0,683 | 0,670 |

Versão 2 no externo: recall Phillips 0,395, fenda 0,460, Allen 0,914, background 0,972. Phillips e fenda ainda
são previstos como Allen em boa parte. Arquivos: `resultados/` (v2) e `modelo_v1/` (v1). Ordem das classes da v2:
Phillips, fenda, Allen, background. A versão 1 tinha 0,399 em 800 imagens sintéticas de `gerar_dataset.py`.

`src/estimar_cabeca.py` congela a base do modelo e retreina só a cabeça para comparar versões da base sem
retreinar no navegador. Deu 0,754 (média de 3 sementes) para a v2, acima do 0,683 real: é só uma estimativa.

## Mudanças da versão 2 da base (`montar_dataset.py`)

- Zoom-in (recorte de 25 a 100%, p=0,8): no vídeo o parafuso ocupa ~1/4 da largura; no externo, metade ou mais.
- Hue/saturação aleatórios e escala de cinza (p=0,3): no vídeo cada classe tem um metal de cor diferente.
- Tinta de fundo, gama e contraste mais amplos; o background também recebe augmentation (60%).
- Misturar imagens sintéticas não ajudou (0,708 contra 0,754 na estimativa) e ficou fora (`--sinteticas` opcional).
- `--fraco` reproduz a base da versão 1.

## Relatório

`relatorio/relatorio.tex` (template UEMA, abntex2), `refs.bib` e `relatorio.pdf`. Compilar:
`cd relatorio && latexmk -pdf relatorio.tex`. Marcadores `\pend{...}` em vermelho indicam o que falta.

## Limitações

- Cada classe vem de um único vídeo (um parafuso, uma sessão); 261 a 305 frames reais por classe no treino,
  o resto é augmentation. O teste próprio é fácil e não mede generalização.
- O externo foi usado para escolher a configuração do augmentation, então não é mais independente.
- O background não tem mão vazia: uma mão pode ser classificada como parafuso.
- Falta o teste exigido pelo enunciado com luz e distâncias diferentes (novas gravações).

## Status

- [x] Dataset, treino no TM (2 versões), exportação e avaliação (próprio e externo)
- [x] Scripts de avaliação e demo
- [x] Relatório (esqueleto com resultados)
- [ ] Gravações novas (luz e distâncias diferentes) e background com mão
- [ ] Vídeo da demo (`resultados/demo.mp4`)
- [ ] Preencher no relatório: hiperparâmetros e capturas do TM, figura dos encaixes, demo e testes de luz/distância
