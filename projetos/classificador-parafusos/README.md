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
modelo/                 keras_model.h5 e labels.txt exportados do TM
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

| Conjunto | N | Acurácia |
|---|---|---|
| `dataset_tm/test` (frames reais, bloco final de cada vídeo) | 300 | 1,000 (confiança média 1,000) |
| imagens sintéticas de `gerar_dataset.py` (não usadas no treino) | 800 | 0,399 |

Matriz de confusão e métricas por classe: `resultados/test_metricas.txt` e `resultados/test_matriz_confusao.png`.

## Limitações

- O teste real é fácil: vem dos mesmos vídeos do treino (mesma mesa, luz, mão e parafuso), separado só no
  tempo. A queda nas imagens sintéticas mostra que o modelo aprendeu o domínio dos vídeos.
- Cada classe tem 345 a 401 frames originais, quase idênticos entre vizinhos; o resto do treino é augmentation.
- O background não tem mão: uma mão vazia pode ser classificada como parafuso.
- Falta o teste exigido pelo enunciado com luz e distâncias diferentes (novas gravações).

## Status

- [x] Dataset, treino no TM, exportação e avaliação no teste
- [x] Scripts de avaliação e demo
- [ ] Gravações novas (luz e distâncias diferentes) e background com mão
- [ ] Vídeo da demo (`resultados/demo.mp4`)
- [ ] Relatório
