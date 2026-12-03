#!/usr/bin/env python3
"""Monta dataset_tm/{train,test}/<classe>/ a partir dos frames extraídos (dataset_real/).

Uso:  python montar_dataset.py --src dataset_real --out dataset_tm

Regras anti-vazamento:
  * split TEMPORAL por classe: primeiros (1-test_frac) dos frames -> treino; últimos -> teste,
    com um intervalo (--gap frames) descartado entre os blocos (frames vizinhos são quase iguais).
  * augmentation SÓ no treino, sempre a partir de frames de treino. O teste são frames reais, intactos.
  * background: amostrado de forma espaçada dos blocos de treino/teste de cada vídeo.
Limitação: treino e teste vêm dos mesmos vídeos (mesma mesa/luz). O teste de "luz e distâncias
diferentes" do enunciado exige novas gravações.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

OBJ = ("fenda", "phillips", "allen")
CLASSES = OBJ + ("background",)


def augment(img: np.ndarray, rng) -> np.ndarray:
    """Augmentation fotométrica + geométrica (BGR uint8 -> BGR uint8)."""
    h, w = img.shape[:2]
    # geométrica: rotação (metade dos casos em 360°, o resto leve), zoom, translação, flip
    ang = rng.uniform(-180, 180) if rng.random() < 0.5 else rng.uniform(-25, 25)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.85, 1.3))
    m[:, 2] += rng.uniform(-0.06, 0.06, 2) * w
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.5:
        out = cv2.flip(out, 1)
    # fotométrica: gamma, contraste/brilho, temperatura de cor
    x = out.astype(np.float32) / 255.0
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
    x = x * rng.uniform(0.6, 1.4) + rng.uniform(-0.1, 0.1)
    x = x * (1 + rng.uniform(-0.1, 0.1) * np.array([1, 0, -1], np.float32))
    # câmera: desfoque, motion blur, ruído
    if rng.random() < 0.5:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.8))
    if rng.random() < 0.2:
        ln = int(rng.integers(3, 9))
        k = np.zeros((ln, ln), np.float32)
        k[ln // 2, :] = 1
        rot = cv2.getRotationMatrix2D((ln / 2 - 0.5, ln / 2 - 0.5), rng.uniform(0, 180), 1.0)
        k = cv2.warpAffine(k, rot, (ln, ln))
        x = cv2.filter2D(x, -1, k / max(k.sum(), 1e-6))
    if rng.random() < 0.6:
        x = x + rng.normal(0, rng.uniform(0.005, 0.03), x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def split_block(files: list[Path], test_frac: float, gap: int) -> tuple[list[Path], list[Path]]:
    """Divide uma sequência temporal em (treino, teste) com `gap` frames descartados no meio."""
    cut = int(len(files) * (1 - test_frac))
    return files[: max(cut - gap, 0)], files[cut:]


def spaced(items: list, k: int) -> list:
    """k itens espaçados uniformemente (todos, se houver menos que k)."""
    if len(items) <= k:
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, k).round().astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="dataset_real")
    ap.add_argument("--out", default="dataset_tm")
    ap.add_argument("--n-train", type=int, default=1000, help="amostras de treino por classe")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--gap", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    rng = np.random.default_rng(a.seed)
    rows: list[dict] = []

    def save(img, path: Path, q: int | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q or 95])

    # ---- classes com parafuso: 1 vídeo por classe
    n_test = {}
    for c in OBJ:
        files = sorted((src / c).glob("*.jpg"))
        tr, te = split_block(files, a.test_frac, a.gap)
        n_test[c] = len(te)
        for f in te:  # teste: frames reais, intactos
            save(cv2.imread(str(f)), out / "test" / c / f.name)
            rows.append(dict(file=f"test/{c}/{f.name}", classe=c, split="test", origem="real", base=f.name))
        for f in tr:  # treino: originais
            save(cv2.imread(str(f)), out / "train" / c / f"orig_{f.name}")
            rows.append(dict(file=f"train/{c}/orig_{f.name}", classe=c, split="train", origem="real", base=f.name))
        for i in range(a.n_train - len(tr)):  # treino: augmentados, a partir de frames de treino
            f = tr[int(rng.integers(len(tr)))]
            name = f"aug_{i:04d}.jpg"
            q = int(rng.integers(60, 96))
            save(augment(cv2.imread(str(f)), rng), out / "train" / c / name, q)
            rows.append(dict(file=f"train/{c}/{name}", classe=c, split="train", origem="aug", base=f.name))

    # ---- background: vários grupos (vídeo × deslocamento); split temporal em cada grupo
    groups: dict[str, list[Path]] = {}
    for f in sorted((src / "background").glob("*.jpg")):
        groups.setdefault(f.name.rsplit("_", 1)[0], []).append(f)
    tr_pool, te_pool = [], []
    for g in groups.values():
        tr, te = split_block(g, a.test_frac, a.gap)
        tr_pool += tr
        te_pool += te
    n_te_bg = int(round(np.mean(list(n_test.values()))))
    for split, pool, k in (("train", tr_pool, a.n_train), ("test", te_pool, n_te_bg)):
        for f in spaced(pool, k):
            save(cv2.imread(str(f)), out / split / "background" / f.name)
            rows.append(dict(file=f"{split}/background/{f.name}", classe="background", split=split,
                             origem="real", base=f.name))

    with open(out / "metadata.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["file", "classe", "split", "origem", "base"])
        w.writeheader()
        w.writerows(rows)

    # ---- prévia e resumo
    for split in ("train", "test"):
        lines = []
        for c in CLASSES:
            fs = spaced(sorted((out / split / c).glob("*.jpg")), 8)
            lines.append(np.hstack([cv2.imread(str(f)) for f in fs]))
        cv2.imwrite(str(out / f"preview_{split}.jpg"), np.vstack(lines))
    for split in ("train", "test"):
        print(split, {c: len(list((out / split / c).glob("*.jpg"))) for c in CLASSES})
    base_tr = {r["base"] for r in rows if r["split"] == "train" and r["classe"] in OBJ}
    base_te = {r["base"] for r in rows if r["split"] == "test" and r["classe"] in OBJ}
    print("frames-base em comum treino/teste (deve ser 0):", len(base_tr & base_te))


if __name__ == "__main__":
    main()
