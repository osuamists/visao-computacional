#!/usr/bin/env python3
"""Classificador de encaixe de parafuso (Fenda / Phillips / Allen / background)
usando o modelo exportado do Teachable Machine (Keras .h5 ou TFLite).

Subcomandos
  webcam   ao vivo; grava o vídeo da entrega com --gravar. Teclas: f/p/a/b = classe REAL
           (para o log e a matriz de confusão), x = limpa a classe real, q/ESC = sair.
  pasta    avalia <dir>/<classe>/*.jpg (classe real = nome da pasta) -> métricas + matriz.
  video    classifica um arquivo de vídeo (opcionalmente com --classe-real).

Exemplos
  python classificador_webcam.py webcam --gravar resultados/demo.mp4
  python classificador_webcam.py pasta dataset_tm/test --sem-janela
  python classificador_webcam.py video meu_video.mp4 --classe-real phillips --gravar resultados/v.mp4

Pré-processamento idêntico ao do Teachable Machine: recorte quadrado central,
resize 224x224, RGB, normalização x/127.5 - 1.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

TAM = 224
TECLAS = {ord("f"): "fenda", ord("p"): "phillips", ord("a"): "allen", ord("b"): "background"}
CORES = {"fenda": (60, 180, 255), "phillips": (80, 220, 80), "allen": (255, 140, 60), "background": (170, 170, 170)}


# ----------------------------------------------------------------------------- modelo
def ler_labels(caminho: Path) -> list[str]:
    """labels.txt do TM: linhas '0 Fenda', '1 Phillips'..."""
    out = []
    for ln in caminho.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            out.append(re.sub(r"^\d+\s+", "", ln.strip()))
    return out


class Modelo:
    """Encapsula Keras (.h5/.keras) ou TFLite (.tflite). prever(lote NHWC float32) -> (N, K)."""

    def __init__(self, caminho: Path):
        self.tflite = caminho.suffix == ".tflite"
        if self.tflite:
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                try:
                    from tflite_runtime.interpreter import Interpreter
                except ImportError:
                    from tensorflow.lite import Interpreter
            self.itp = Interpreter(model_path=str(caminho))
            self.itp.allocate_tensors()
            self.inp = self.itp.get_input_details()[0]
            self.out = self.itp.get_output_details()[0]
        else:
            self.modelo = self._carregar_keras(caminho)

    @staticmethod
    def _carregar_keras(caminho: Path):
        # Modelos do TM trazem DepthwiseConv2D com o argumento 'groups', que o Keras recente
        # rejeita ("Unrecognized keyword arguments ... groups"). Subclasse descarta o argumento.
        def tentar(keras):
            class DW(keras.layers.DepthwiseConv2D):
                def __init__(self, *a, **kw):
                    kw.pop("groups", None)
                    super().__init__(*a, **kw)

            return keras.models.load_model(str(caminho), compile=False, custom_objects={"DepthwiseConv2D": DW})

        # Ordem: tf_keras (Keras legado) primeiro, pois é o que carrega os modelos do TM em TF >= 2.16
        # (Keras 3 falha: "Layer functional_N expects 1 named input(s) ... received 2 input tensors").
        erros = []
        try:
            import os
            os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
            import tf_keras
            return tentar(tf_keras)
        except Exception as e:  # noqa: BLE001
            erros.append(f"tf_keras: {e}")
        try:
            import tensorflow as tf
            return tentar(tf.keras)
        except Exception as e:  # noqa: BLE001
            erros.append(f"tf.keras: {e}")
        raise RuntimeError("Falha ao carregar o modelo Keras:\n  " + "\n  ".join(erros))

    def prever(self, lote: np.ndarray) -> np.ndarray:
        if not self.tflite:
            return np.asarray(self.modelo.predict(lote, verbose=0))
        res = []
        for x in lote:
            xi = x[None].astype(self.inp["dtype"])
            if self.inp["dtype"] == np.uint8:  # TFLite quantizado: reescala [-1,1] -> [0,255]
                xi = ((x[None] + 1) * 127.5).clip(0, 255).astype(np.uint8)
            self.itp.set_tensor(self.inp["index"], xi)
            self.itp.invoke()
            y = self.itp.get_tensor(self.out["index"])[0].astype(np.float32)
            if self.out["dtype"] == np.uint8:
                esc, zero = self.out["quantization"]
                y = (y - zero) * esc
            res.append(y)
        return np.stack(res)


def preprocessar(bgr: np.ndarray) -> np.ndarray:
    """Recorte quadrado central -> 224x224 -> RGB -> [-1, 1]."""
    h, w = bgr.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    sq = cv2.resize(bgr[y0:y0 + s, x0:x0 + s], (TAM, TAM), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(sq, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0


# ----------------------------------------------------------------------------- métricas
def metricas(y_true: list[int], y_pred: list[int], nomes: list[str]) -> tuple[np.ndarray, str]:
    k = len(nomes)
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    linhas = [f"{'classe':<12}{'prec':>8}{'recall':>8}{'F1':>8}{'n':>7}"]
    for i, n in enumerate(nomes):
        linhas.append(f"{n:<12}{prec[i]:>8.3f}{rec[i]:>8.3f}{f1[i]:>8.3f}{cm[i].sum():>7d}")
    linhas.append(f"\nacurácia: {tp.sum() / max(cm.sum(), 1):.4f}   macro-F1 (classes presentes): {f1[cm.sum(1) > 0].mean():.4f}   N={cm.sum()}")
    return cm, "\n".join(linhas)


def salvar_resultados(saida: Path, prefixo: str, y_true, y_pred, nomes, linhas_csv) -> None:
    saida.mkdir(parents=True, exist_ok=True)
    with open(saida / f"{prefixo}_predicoes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["origem", "real", "predito", "confianca"])
        w.writerows(linhas_csv)
    if not y_true:
        print("Sem classe real informada: matriz de confusão não gerada.")
        return
    cm, txt = metricas(y_true, y_pred, nomes)
    (saida / f"{prefixo}_metricas.txt").write_text(txt + "\n\nmatriz (linhas=real, colunas=predito):\n"
                                                    + np.array2string(cm), encoding="utf-8")
    print("\n" + txt)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(nomes)), nomes, rotation=30)
        ax.set_yticks(range(len(nomes)), nomes)
        for i in range(len(nomes)):
            for j in range(len(nomes)):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xlabel("predito")
        ax.set_ylabel("real")
        ax.set_title("Matriz de confusão")
        fig.tight_layout()
        fig.savefig(saida / f"{prefixo}_matriz_confusao.png", dpi=150)
    except ImportError:
        print("matplotlib ausente: PNG da matriz não gerado (a matriz está no .txt).")
    print(f"Resultados em {saida}/")


# ----------------------------------------------------------------------------- desenho
def anotar(frame: np.ndarray, nomes, probs: np.ndarray, fps: float | None, real: str | None,
           guia: bool = True) -> np.ndarray:
    """Overlay: guia do recorte, banner com rótulo/confiança e barras de probabilidade."""
    out = frame.copy()
    h, w = out.shape[:2]
    if guia:  # área que o modelo realmente enxerga
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        cv2.rectangle(out, (x0, y0), (x0 + s, y0 + s), (255, 255, 255), 1)
    i = int(np.argmax(probs))
    cor = CORES.get(nomes[i].lower(), (255, 255, 255))
    esc = max(0.5, w / 900)
    cv2.rectangle(out, (0, 0), (w, int(52 * esc) + 8), (0, 0, 0), -1)
    txt = f"{nomes[i]}  {probs[i] * 100:.0f}%"
    cv2.putText(out, txt, (10, int(38 * esc)), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * esc, cor, 2, cv2.LINE_AA)
    info = ([f"{fps:.0f} FPS"] if fps else []) + ([f"real: {real}"] if real else [])
    if info:
        cv2.putText(out, "  ".join(info), (w - int(260 * esc), int(36 * esc)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * esc, (255, 255, 255), 1, cv2.LINE_AA)
    bh = int(14 * esc)
    for k, n in enumerate(nomes):
        y = h - (len(nomes) - k) * (bh + 4) - 4
        cv2.rectangle(out, (8, y), (8 + int(probs[k] * w * 0.4), y + bh), CORES.get(n.lower(), (200, 200, 200)), -1)
        cv2.putText(out, f"{n} {probs[k] * 100:.0f}%", (14 + int(w * 0.4), y + bh - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * esc, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def abrir_gravador(caminho: str | None, tamanho: tuple[int, int], fps: float):
    if not caminho:
        return None
    Path(caminho).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"mp4v"), fps, tamanho)
    if not vw.isOpened():
        raise RuntimeError(f"Não consegui abrir o gravador em {caminho}")
    return vw


# ----------------------------------------------------------------------------- modos
def idx_classe(nomes: list[str], classe: str | None) -> int | None:
    if classe is None:
        return None
    baixo = [n.lower() for n in nomes]
    if classe.lower() not in baixo:
        raise SystemExit(f"Classe '{classe}' não existe em labels.txt: {nomes}")
    return baixo.index(classe.lower())


def laco_quadros(a, modelo: Modelo, nomes: list[str], cap: cv2.VideoCapture, ao_vivo: bool) -> None:
    """Webcam ou vídeo: classifica quadro a quadro, suaviza, anota, grava e registra."""
    hist: deque = deque(maxlen=max(1, a.suavizar))
    real = a.classe_real
    y_true, y_pred, linhas = [], [], []
    vw, n, t_ant, fps = None, 0, time.time(), None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if a.espelhar:
            frame = cv2.flip(frame, 1)
        if n % a.passo:
            continue
        hist.append(modelo.prever(preprocessar(frame)[None])[0])
        probs = np.mean(hist, 0)
        agora = time.time()
        fps = 0.9 * fps + 0.1 / max(agora - t_ant, 1e-6) if fps else None
        fps = fps or 1 / max(agora - t_ant, 1e-6)
        t_ant = agora
        pred = int(np.argmax(probs))
        saida = anotar(frame, nomes, probs, fps, real)
        if a.gravar and vw is None:
            vw = abrir_gravador(a.gravar, (saida.shape[1], saida.shape[0]), 30 if ao_vivo else cap.get(cv2.CAP_PROP_FPS) / a.passo or 30)
        if vw is not None:
            vw.write(saida)
        ri = idx_classe(nomes, real)
        if ri is not None:
            y_true.append(ri)
            y_pred.append(pred)
        linhas.append([("webcam" if ao_vivo else "video") + f"#{n}", real or "", nomes[pred], f"{probs[pred]:.3f}"])
        if not a.sem_janela:
            cv2.imshow("Classificador de parafusos  [f/p/a/b = classe real, x = limpar, q = sair]", saida)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k in TECLAS:
                real = TECLAS[k]
            elif k == ord("x"):
                real = None
    cap.release()
    if vw is not None:
        vw.release()
        print(f"Vídeo gravado em {a.gravar}")
    cv2.destroyAllWindows()
    salvar_resultados(Path(a.saida), "webcam" if ao_vivo else "video", y_true, y_pred, nomes, linhas)


def modo_pasta(a, modelo: Modelo, nomes: list[str]) -> None:
    raiz = Path(a.diretorio)
    baixo = [n.lower() for n in nomes]
    itens = []  # (caminho, índice real)
    for sub in sorted(p for p in raiz.iterdir() if p.is_dir() and p.name.lower() in baixo):
        arqs = sorted(list(sub.glob("*.jpg")) + list(sub.glob("*.png")))[: a.max_por_classe]
        itens += [(f, baixo.index(sub.name.lower())) for f in arqs]
    if not itens:
        raise SystemExit(f"Nenhuma imagem em {raiz}/<classe>/ com classes {nomes}")
    imgs = [cv2.imread(str(f)) for f, _ in itens]
    X = np.stack([preprocessar(im) for im in imgs])
    probs = np.concatenate([modelo.prever(X[i:i + 64]) for i in range(0, len(X), 64)])
    pred = probs.argmax(1)
    y_true = [r for _, r in itens]
    linhas = [[str(f), nomes[r], nomes[p], f"{probs[i, p]:.3f}"] for i, ((f, r), p) in enumerate(zip(itens, pred))]
    salvar_resultados(Path(a.saida), raiz.name, y_true, pred.tolist(), nomes, linhas)
    if a.gravar:  # "vídeo" de apresentação das imagens (alternativa sem webcam)
        ordem = np.random.default_rng(0).permutation(len(itens))[: a.n_video]
        vw = abrir_gravador(a.gravar, (448, 448), a.fps_video)
        for i in ordem:
            vw.write(anotar(cv2.resize(imgs[i], (448, 448)), nomes, probs[i], None, nomes[itens[i][1]], guia=False))
        vw.release()
        print(f"Vídeo gravado em {a.gravar}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # opções globais ficam nos subcomandos (parents), então valem DEPOIS de webcam/video/pasta
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--modelo", default="modelo/keras_model.h5", help=".h5 / .keras / .tflite")
    base.add_argument("--labels", default="modelo/labels.txt")
    base.add_argument("--saida", default="resultados")
    base.add_argument("--gravar", help="caminho do .mp4 de saída")
    base.add_argument("--sem-janela", action="store_true")
    sub = ap.add_subparsers(dest="modo", required=True)

    def comum(p):
        p.add_argument("--suavizar", type=int, default=5, help="média das últimas N predições")
        p.add_argument("--classe-real", help="classe real do vídeo inteiro (ou use as teclas na webcam)")
        p.add_argument("--passo", type=int, default=1, help="classifica 1 a cada N quadros")
        p.add_argument("--espelhar", action="store_true")

    w = sub.add_parser("webcam", parents=[base])
    w.add_argument("--camera", type=int, default=0)
    comum(w)
    v = sub.add_parser("video", parents=[base])
    v.add_argument("arquivo")
    comum(v)
    d = sub.add_parser("pasta", parents=[base])
    d.add_argument("diretorio")
    d.add_argument("--max-por-classe", type=int, default=10**9)
    d.add_argument("--n-video", type=int, default=120)
    d.add_argument("--fps-video", type=float, default=4)

    a = ap.parse_args()
    nomes = ler_labels(Path(a.labels))
    modelo = Modelo(Path(a.modelo))
    print(f"Classes: {nomes}")
    if a.modo == "pasta":
        modo_pasta(a, modelo, nomes)
    elif a.modo == "webcam":
        cap = cv2.VideoCapture(a.camera)
        if not cap.isOpened():
            raise SystemExit(f"Webcam {a.camera} indisponível")
        laco_quadros(a, modelo, nomes, cap, ao_vivo=True)
    else:
        cap = cv2.VideoCapture(a.arquivo)
        if not cap.isOpened():
            raise SystemExit(f"Não abri {a.arquivo}")
        laco_quadros(a, modelo, nomes, cap, ao_vivo=False)


if __name__ == "__main__":
    main()
