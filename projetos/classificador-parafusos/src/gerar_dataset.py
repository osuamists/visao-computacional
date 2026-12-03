#!/usr/bin/env python3
"""Gerador de dataset sintético: encaixes de parafuso (fenda, phillips, allen) + background.

Saída:  <out>/<split>/<classe>/<classe>_<i>.jpg  e  <out>/<split>/metadata.csv
Uso:    python gerar_dataset.py --out dataset_sintetico --n 1000
        python gerar_dataset.py --out dataset_sintetico --n 200 --split test

Modelo de imagem (por amostra):
  fundo texturizado -> cabeça metálica (calota + Blinn-Phong) -> recesso da classe
  (sombra interna pela direção da luz) -> homografia (inclinação) -> sombra projetada
  -> iluminação global (ganho, gradiente, temperatura de cor, gamma)
  -> câmera (blur de desfoque/movimento, ruído, vinheta, JPEG).

Os parâmetros "nuisance" (luz, distância, ângulo, material...) têm a MESMA distribuição
em todas as classes: o único sinal que separa as classes é a geometria do encaixe.
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("fenda", "phillips", "allen", "background")
SS = 2  # supersampling: renderiza em SS*size e reduz (antialiasing)

# Faixas dos parâmetros. "test" desloca/alarga a distribuição: luz e distâncias
# fora do que o treino viu (radius = raio da cabeça / largura da imagem).
RANGES = {
    "train": dict(radius=(0.18, 0.42), gain=(0.55, 1.25), blur=(0.0, 1.5), tilt=0.12),
    "test": dict(radius=(0.10, 0.48), gain=(0.30, 1.50), blur=(0.0, 2.5), tilt=0.20),
}
ALBEDOS = {  # RGB
    "aco": (0.74, 0.75, 0.78),
    "zincado": (0.62, 0.66, 0.70),
    "oxidado_preto": (0.14, 0.14, 0.15),
    "latao": (0.78, 0.62, 0.28),
}


# ----------------------------------------------------------------------------- utilidades
def smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def smooth_noise(rng, n: int, cells: int) -> np.ndarray:
    """Ruído de baixa frequência em [0,1] (grade aleatória + interpolação cúbica)."""
    return cv2.resize(rng.random((cells, cells), dtype=np.float32), (n, n),
                      interpolation=cv2.INTER_CUBIC)


def fbm(rng, n: int) -> np.ndarray:
    """Soma de 3 oitavas de smooth_noise (~[0,1])."""
    return 0.6 * smooth_noise(rng, n, 3) + 0.3 * smooth_noise(rng, n, 7) + 0.1 * smooth_noise(rng, n, 15)


def shift(img: np.ndarray, tx: float, ty: float) -> np.ndarray:
    """Translação sub-pixel: out(p) = img(p - t)."""
    m = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ----------------------------------------------------------------------------- fundo
def make_background(rng, n: int) -> tuple[np.ndarray, str]:
    """Fundo texturizado (n,n,3) RGB float32 em [0,1]."""
    kind = str(rng.choice(["liso", "madeira", "escuro", "papel"]))
    h = fbm(rng, n)
    if kind == "madeira":
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
        phi = rng.uniform(0, np.pi)
        s = np.sin(2 * np.pi * rng.uniform(6, 20) * (xx * np.cos(phi) + yy * np.sin(phi)) + 6 * h)
        c1 = rng.uniform(0.35, 0.8) * np.array([1.0, 0.75, 0.5]) * rng.uniform(0.85, 1.15, 3)
        c0 = c1 * rng.uniform(0.55, 0.8)
        img = c0 + (c1 - c0) * (0.5 + 0.5 * s)[..., None]
    elif kind == "escuro":
        img = rng.uniform(0.03, 0.2) * (0.7 + 0.6 * h[..., None]) * rng.uniform(0.9, 1.1, 3)
    elif kind == "papel":
        img = rng.uniform(0.75, 0.97) * (0.93 + 0.14 * h[..., None]) * rng.uniform(0.96, 1.04, 3)
    else:
        img = rng.uniform(0.2, 0.9) * (0.85 + 0.3 * h[..., None]) * rng.uniform(0.85, 1.15, 3)
    img = img + rng.normal(0, rng.uniform(0.004, 0.03), (n, n, 3))
    return np.clip(img, 0, 1).astype(np.float32), kind


def draw_distractors(rng, bg: np.ndarray) -> int:
    """Objetos sem encaixe de parafuso (hard negatives p/ classe background). In-place.

    Cenas vazias ocorrem em ~30% dos casos. Retorna o número de objetos desenhados.
    """
    n = bg.shape[0]
    k = 0 if rng.random() < 0.3 else int(rng.integers(1, 4))
    for _ in range(k):
        mask = np.zeros((n, n), np.uint8)
        kind = str(rng.choice(["mao", "barra", "arruela", "linhas"]))
        cx, cy = rng.uniform(0.1, 0.9, 2) * n
        sz = rng.uniform(0.08, 0.4) * n
        ang = rng.uniform(0, 360)
        if kind == "mao":  # blob tom de pele (dedo/mão sem parafuso)
            cv2.ellipse(mask, (int(cx), int(cy)), (int(sz), int(sz * rng.uniform(0.35, 0.9))),
                        ang, 0, 360, 255, -1, cv2.LINE_AA)
            color = rng.uniform(0.45, 0.85) * np.array([1.0, 0.75, 0.65])
        elif kind == "barra":
            box = cv2.boxPoints(((cx, cy), (sz * 2, sz * rng.uniform(0.1, 0.5)), ang))
            cv2.fillPoly(mask, [box.astype(np.int32)], 255, cv2.LINE_AA)
            color = rng.uniform(0.1, 0.9) * rng.uniform(0.8, 1.2, 3)
        elif kind == "arruela":  # anel com furo circular
            r = int(sz * 0.8)
            cv2.circle(mask, (int(cx), int(cy)), r, 255, -1, cv2.LINE_AA)
            cv2.circle(mask, (int(cx), int(cy)), int(r * rng.uniform(0.4, 0.6)), 0, -1, cv2.LINE_AA)
            color = rng.uniform(0.5, 0.8) * np.ones(3)
        else:
            for _ in range(3):
                p1 = (rng.uniform(0, n, 2)).astype(int)
                p2 = (rng.uniform(0, n, 2)).astype(int)
                cv2.line(mask, tuple(p1), tuple(p2), 255, int(rng.integers(2, 8)), cv2.LINE_AA)
            color = rng.uniform(0.05, 0.9) * rng.uniform(0.8, 1.2, 3)
        m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), SS * 0.7)[..., None]
        bg[:] = bg * (1 - m) + (color * (0.85 + 0.3 * smooth_noise(rng, n, 5))[..., None]
                                if color.ndim == 1 else color) * m
    return k


# ----------------------------------------------------------------------------- encaixes
def _poly(mask: np.ndarray, pts: np.ndarray) -> None:
    cv2.fillPoly(mask, [np.round(pts * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)


def _rect(cx, cy, a, b, theta) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    p = np.array([[-a, -b], [a, -b], [a, b], [-a, b]], np.float32)
    return p @ np.array([[c, -s], [s, c]], np.float32).T + (cx, cy)


def recess_mask(cls: str, n: int, cx: float, cy: float, R: float, theta: float, rng) -> np.ndarray:
    """Máscara (n,n) float [0,1] do encaixe, em coordenadas da imagem (antes da homografia)."""
    m = np.zeros((n, n), np.uint8)
    if cls == "fenda":      # barra que atravessa a cabeça
        _poly(m, _rect(cx, cy, R * rng.uniform(0.95, 1.05), R * rng.uniform(0.10, 0.20), theta))
    elif cls == "phillips":  # duas barras perpendiculares + centro arredondado
        a, b = R * rng.uniform(0.50, 0.68), R * rng.uniform(0.09, 0.15)
        _poly(m, _rect(cx, cy, a, b, theta))
        _poly(m, _rect(cx, cy, a, b, theta + np.pi / 2))
        cv2.circle(m, (int(round(cx * 16)), int(round(cy * 16))), int(round(b * 1.5 * 16)),
                   255, -1, cv2.LINE_AA, 4)
    elif cls == "allen":     # hexágono regular
        rho = R * rng.uniform(0.36, 0.55)
        ang = theta + np.arange(6) * np.pi / 3
        _poly(m, np.stack([cx + rho * np.cos(ang), cy + rho * np.sin(ang)], 1))
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), max(0.6, 0.015 * R))


def render_head(rng, n, cx, cy, R, cls, L, lxy, albedo, tilt) -> tuple[np.ndarray, dict]:
    """Renderiza a cabeça do parafuso; retorna RGBA pré-multiplicado (n,n,4) já com homografia."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    dx, dy = (xx - cx) / R, (yy - cy) / R
    r = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((1.0 - r) * R, 0.0, 1.0)

    # normal de calota; |n| = 1 para s*r <= 1
    s = rng.uniform(0.35, 0.9)
    nz = np.sqrt(np.clip(1 - (s * r) ** 2, 0, 1))
    nrm = np.stack([dx * s, dy * s, nz], -1)
    diff = np.clip(nrm @ L, 0, 1)
    hv = L + np.array([0, 0, 1], np.float32)
    hv /= np.linalg.norm(hv)
    ks = rng.uniform(0.15, 0.8) * (0.4 if albedo.mean() < 0.3 else 1.0)
    spec = np.clip(nrm @ hv, 0, 1) ** rng.uniform(8, 60)

    tex = (1 + 0.06 * (smooth_noise(rng, n, 48) - 0.5)) * (1 + 0.03 * np.sin(r * rng.uniform(40, 120)))
    shade = (0.25 + 0.75 * diff) * tex
    shade = shade * (1 - 0.4 * smoothstep(0.84, 0.95, r))  # chanfro da borda
    col = albedo[None, None, :] * shade[..., None] + ks * spec[..., None]

    # recesso com sombra interna: o rebordo do lado da luz sombreia o fundo do poço
    theta = rng.uniform(0, 2 * np.pi)
    m = recess_mask(cls, n, cx, cy, R, theta, rng)
    m *= np.clip((0.99 - r) * R / 2, 0, 1)  # recesso não passa da borda
    d = R * 0.12 * np.tan(np.arccos(L[2])) * rng.uniform(0.7, 1.3)
    sh = m * (1 - shift(m, -lxy[0] * d, -lxy[1] * d))              # parte sombreada
    lit = np.clip(m - sh, 0, 1)                                    # parte iluminada
    wall = m * (1 - shift(m, lxy[0] * d * 0.4, lxy[1] * d * 0.4))  # parede voltada p/ a luz
    pit = albedo[None, None, :] * (0.40 * lit + 0.07 * sh + 0.35 * wall)[..., None]
    col = col * (1 - m[..., None]) + pit

    rgba = np.concatenate([np.clip(col, 0, 1) * alpha[..., None], alpha[..., None]], -1).astype(np.float32)

    # homografia em torno do centro: foreshortening + termo de perspectiva
    psi = rng.uniform(0, np.pi)
    c, s_ = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    f = rng.uniform(1 - 1.2 * tilt, 1.0)
    aff = rot @ np.diag([1.0, f, 1.0]) @ rot.T
    p = np.eye(3)
    p[2, :2] = rng.uniform(-tilt, tilt, 2) / R
    t = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])
    hom = t @ p @ aff @ np.linalg.inv(t)
    rgba = cv2.warpPerspective(rgba, hom, (n, n), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return rgba, dict(angle_deg=round(float(np.degrees(theta) % 360), 1), foreshort=round(float(f), 3))


# ----------------------------------------------------------------------------- cena completa
def synthesize(cls: str, rng, size: int, rg: dict) -> tuple[np.ndarray, dict]:
    n = size * SS
    bg, bg_kind = make_background(rng, n)
    info: dict = dict(bg=bg_kind)

    # luz (compartilhada entre cabeça, sombras e gradiente global)
    th, ph = rng.uniform(0.25, 1.0), rng.uniform(0, 2 * np.pi)
    L = np.array([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)], np.float32)
    lxy = L[:2] / (np.hypot(*L[:2]) + 1e-6)

    r_frac = float(rng.uniform(*rg["radius"]))  # "distância": raio da cabeça / largura
    info["radius"] = round(r_frac, 3)
    if cls == "background":
        info["n_obj"] = draw_distractors(rng, bg)
        img = bg
    else:
        R = r_frac * n
        off = max(0.0, 0.5 - r_frac) * n + 0.03 * n
        cx, cy = n / 2 + rng.uniform(-off, off, 2)
        name = str(rng.choice(list(ALBEDOS)))
        albedo = np.array(ALBEDOS[name], np.float32) * rng.uniform(0.92, 1.08, 3).astype(np.float32)
        head, hinfo = render_head(rng, n, cx, cy, R, cls, L, lxy, albedo, rg["tilt"])
        info.update(hinfo, material=name)
        a = head[..., 3]
        d = R * 0.10
        shadow = cv2.GaussianBlur(shift(a, -lxy[0] * d, -lxy[1] * d), (0, 0), max(1.0, 0.05 * R))
        img = bg * (1 - rng.uniform(0.2, 0.55) * shadow[..., None]) * (1 - a[..., None]) + head[..., :3]

    # iluminação global
    gain = float(rng.uniform(*rg["gain"]))
    k = rng.uniform(0, 0.6)
    yy, xx = (np.mgrid[0:n, 0:n].astype(np.float32) / n - 0.5)
    ramp = 1 + 2 * k * (xx * lxy[0] + yy * lxy[1])
    tint = 1 + rng.uniform(-0.12, 0.12) * np.array([1, 0, -1], np.float32)  # quente <-> frio
    img = np.clip(img * (gain * ramp)[..., None] * tint, 0, 1) ** rng.uniform(0.85, 1.2)
    info.update(gain=round(gain, 3), grad=round(float(k), 3))

    # câmera
    img = cv2.resize(img.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    sigma = float(rng.uniform(*rg["blur"]))
    if sigma > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    if rng.random() < 0.2:  # motion blur
        ln = int(rng.integers(3, 9))
        kern = np.zeros((ln, ln), np.float32)
        kern[ln // 2, :] = 1.0 / ln
        rot = cv2.getRotationMatrix2D((ln / 2 - 0.5, ln / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kern = cv2.warpAffine(kern, rot, (ln, ln))
        img = cv2.filter2D(img, -1, kern / max(kern.sum(), 1e-6))
        info["motion"] = ln
    noise = float(rng.uniform(0.004, 0.02) / np.sqrt(max(gain, 0.3)))
    img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    yy, xx = (np.mgrid[0:size, 0:size].astype(np.float32) / size - 0.5)
    img = img * (1 - rng.uniform(0, 0.5) * (xx * xx + yy * yy))[..., None]
    info.update(blur=round(sigma, 2), noise=round(noise, 4))
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), info


# ----------------------------------------------------------------------------- driver
def _job(args):
    out, split, cls_i, i, size, seed = args
    cls = CLASSES[cls_i]
    rng = np.random.default_rng([seed, 0 if split == "train" else 1, cls_i, i])
    img, info = synthesize(cls, rng, size, RANGES[split])
    q = int(rng.integers(55, 96))
    path = Path(out) / split / cls / f"{cls}_{i:04d}.jpg"
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return dict(file=f"{cls}/{path.name}", classe=cls, split=split, jpeg_q=q, **info)


def montage(out: Path, split: str, cols: int = 8) -> Path:
    """Grade 1 linha por classe (primeiras `cols` imagens) para inspeção rápida."""
    rows = []
    for cls in CLASSES:
        files = sorted((out / split / cls).glob("*.jpg"))[:cols]
        rows.append(np.hstack([cv2.imread(str(f)) for f in files]))
    path = out / split / "preview.jpg"
    cv2.imwrite(str(path), np.vstack(rows))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="dataset_sintetico")
    ap.add_argument("--n", type=int, default=1000, help="amostras por classe")
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--size", type=int, default=224, help="lado da imagem (TM usa 224)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    out = Path(a.out)
    for c in CLASSES:
        (out / a.split / c).mkdir(parents=True, exist_ok=True)
    jobs = [(str(out), a.split, ci, i, a.size, a.seed) for ci in range(len(CLASSES)) for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(_job, jobs, chunksize=25))

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("file", "classe", "split"), k))
    with open(out / a.split / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} imagens em {out / a.split} | preview: {montage(out, a.split)}")


if __name__ == "__main__":
    main()
