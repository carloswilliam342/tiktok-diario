"""Onda de pêndulos ideais. Comprimentos em metros, tempo em segundos."""

from math import sin, cos, pi, asin, sqrt
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from trilha_dinamica import trecho, R

W, H, FPS = 720, 1280, 30
G, A = 9.81, 0.25
CONTAGENS = range(38, 23, -1)
DURACAO = 66
MARCA = "Trilha original dinâmica | 2026-12-16 | Onda de pêndulos"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
AMBAR = (255, 193, 78)
MENTA = (103, 250, 224)
BRANCO = (251, 248, 238)


def comprimento(n):
    # Período de amplitude finita pelo método da média aritmético-geométrica.
    L = G * (60 / n / (2 * pi)) ** 2
    for _ in range(15):
        a, b = 1.0, cos(asin(A / L) / 2)
        for _ in range(6):
            a, b = (a + b) / 2, sqrt(a * b)
        L = G * (60 * a / n / (2 * pi)) ** 2
    return L


LENS = np.array([comprimento(n) for n in CONTAGENS])


@lru_cache(None)
def simular():
    # Resolver theta'' = -g/L sen(theta) com 8 subpassos por quadro.
    h = 1 / (FPS * 8)
    theta = np.arcsin(A / LENS)
    v = np.zeros_like(theta)

    def acc(x):
        return -G * np.sin(x) / LENS

    traj = []
    for k in range(60 * FPS * 8 + 1):
        if k % 8 == 0:
            traj.append(np.stack([LENS * np.sin(theta), LENS * np.cos(theta)]))
        a = acc(theta)
        b = acc(theta + v * h / 2)
        c = acc(theta + v * h / 2 + a * h * h / 4)
        d = acc(theta + v * h + b * h * h / 2)
        theta = theta + h * v + h * h * (a + b + c) / 6
        v = v + h * (a + 2 * b + 2 * c + d) / 6
    traj = np.array(traj)
    assert np.max(abs(traj[-1] - traj[0])) < 1e-6
    return traj


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def janela(t, a, b, d=0.5):
    return ease((t - a) / d) * ease((b - t) / d)


def cor(c, f):
    return tuple(int(min(255, max(0, i * f))) for i in c)


def matiz(i):
    stops = [
        (112, 135, 255),
        (47, 223, 255),
        (85, 255, 192),
        (255, 221, 99),
        (255, 101, 54),
    ]
    return tuple(int(np.interp(i, [0, 3, 7, 11, 14], q)) for q in zip(*stops))


@lru_cache(None)
def fundo():
    y, x = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(128)
    a = np.exp(-((x - 190) ** 2 + (y - 390) ** 2) / 145000)
    b = np.exp(-((x - 600) ** 2 + (y - 935) ** 2) / 110000)
    rgb = (
        np.array([6, 6, 18])
        + a[:, :, None] * [5, 21, 40]
        + b[:, :, None] * [29, 10, 14]
        + rng.normal(0, 1, (H, W, 1))
    )
    im = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for x in range(30, 710, 30):
        for y in range(270, 990, 30):
            d.point((x, y), (51, 62, 79))
    for x in (64, 656):
        for y in range(300, 951, 22):
            d.line((x, y, x + (7 if y % 110 == 80 else 3), y), fill=(67, 77, 93))
    return im


@lru_cache(None)
def esfera(i, r):
    # Reflexos de duas fontes de luz sobre vidro colorido.
    size = r * 6
    y, x = np.mgrid[-size : size + 1, -size : size + 1] / (r * 3)
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    base = np.array(matiz(i), float)
    norm = lambda a, b, w: np.exp(-((x - a) ** 2 + (y - b) ** 2) / w)
    f = (
        0.28
        + 0.33 * z
        + 0.7 * norm(0.12, 0.48, 0.32)
        + 0.48 * norm(-0.45, -0.55, 0.25)
        + 0.45 * (1 - z) ** 3
    )
    spec = (
        240 * norm(-0.34, -0.53, 0.036)
        + 110 * norm(0.45, 0.58, 0.07)
        + 100 * np.exp(-(((z - 0.28) / 0.09) ** 2))
    )
    spec += 170 * np.exp(
        -((x + 0.04) ** 2 / 0.18 + (y + 0.72 - 0.3 * x * x) ** 2 / 0.004)
    )
    rgb = base * f[:, :, None] + spec[:, :, None]
    alpha = np.where(x * x + y * y <= 1, 255, 0)
    body = Image.fromarray(
        np.clip(np.dstack([rgb, alpha]), 0, 255).astype("uint8")
    ).resize((r * 4 + 1,) * 2, Image.Resampling.LANCZOS)
    glow = Image.new("RGBA", body.size, matiz(i) + (0,))
    mask = np.clip(116 * np.exp(-(x * x + y * y) / 1.18), 0, 255).astype("uint8")
    glow.putalpha(Image.fromarray(mask).resize(body.size))
    return glow, body


@lru_cache(None)
def font(sz, kind=""):
    return ImageFont.truetype(FONT + kind + ".ttf", sz)


def label(d, x, y, msg, sz, fill=BRANCO, kind="-Bold", width=624):
    while font(sz, kind).getlength(msg) > width:
        sz -= 1
    d.text(
        (x, y),
        msg,
        font=font(sz, kind),
        fill=fill,
        anchor="mm",
        stroke_width=1,
        stroke_fill=(7, 8, 20),
    )


# O primeiro trecho antecipa a onda. O relógio começa com a soltura.
roteiro = [
    (0, "Eles vão voltar", "a se alinhar?", "15 pêndulos soltos ao mesmo tempo."),
    (3, "Todos partem", "juntos.", "O que acontece em 60 segundos?"),
    (7, "Olhe a onda", "se formando.", "Os fios têm comprimentos diferentes."),
    (
        11,
        "Fio mais curto,",
        "ritmo mais rápido.",
        "A azul faz 38 oscilações por minuto.",
    ),
    (16, "O fio mais longo", "fica para trás.", "A laranja faz 24 no mesmo tempo."),
    (20, "E se eu ligar", "os pontos?", "A linha só ajuda a enxergar o padrão."),
    (24, "Eles não estão", "conectados.", "Cada esfera balança por conta própria."),
    (28, "Aos 30 segundos,", "olhe os lados.", "Quantas fileiras vão aparecer?"),
    (32.5, "Dois grupos", "opostos.", "Os vizinhos estão em fases opostas."),
    (36, "O segredo está", "na contagem.", "De cima para baixo, o ritmo diminui."),
    (
        40,
        "38, 37, 36…",
        "até chegar a 24.",
        "Oscilações por minuto, de cima para baixo.",
    ),
    (44, "Repare nas", "ondas voltando.", "Cada pêndulo mantém seu próprio ritmo."),
    (48, "Por que eles", "vão se alinhar?", "O segredo é escolher o tamanho dos fios."),
    (52, "Em um minuto,", "todos completam", "um número inteiro de idas e voltas."),
    (56, "Olhe a última", "onda sumir.", "Fique de olho no lado direito."),
    (60, "Faltam só", "3 segundos.", "Será que todos chegam juntos?"),
    (61, "Faltam só", "2 segundos.", ""),
    (62, "Falta só", "1 segundo.", ""),
    (63, "Todos juntos", "outra vez.", "Cena pausada aos 60 s • modelo sem atrito"),
]


def quadro(k):
    t = k / FPS
    sim = k - 3 * FPS
    p = sim if sim >= 0 else 5 * FPS + k
    if sim >= 1800:
        p = 1800
    im = fundo().copy()
    d = ImageDraw.Draw(im)
    # Vista oblíqua ortográfica. Os pontos de suspensão têm profundidades distintas.
    escala = 805
    topo = np.arange(15) * 44 + 315
    fy = escala * 0.80
    anc = topo - LENS * fy
    zoom = 1 + 0.04 * janela(t, 0, 3, 1.4)
    ang = 0.28 * janela(t, 10, 19, 3) - 0.26 * janela(t, 37, 46, 3)
    prof = (topo - 630 - (LENS - LENS.mean()) * fy) / 0.6
    cx = 349

    def project(idx):
        x, y = simular()[idx]
        u = escala * x
        return np.stack(
            [
                cx + (cos(ang) * u + sin(ang) * prof) * zoom,
                630 + zoom * (anc + y * fy - 630 - 0.6 * sin(ang) * u),
            ]
        )

    X, Y = project(p)
    # Os fios ficam atrás dos reflexos. O enquadramento corta os suportes.
    for i in range(15):
        u = cx + sin(ang) * prof[i] * zoom
        v = 630 + zoom * (anc[i] - 630)
        x, y = X[i], Y[i]
        h = max(260, v)
        q = (h - v) / (y - v)
        c = matiz(i)
        d.line((u + (x - u) * q, h, x, y), fill=cor(c, 0.35), width=1)
        if v >= 260:
            d.ellipse((u - 3, v - 3, u + 3, v + 3), fill=cor(c, 0.65))
    # Rastros curtos mostram a direção da velocidade.
    pos = [project(max(0, p - j)) for j in range(10, -1, -1)]
    for i in range(15):
        c = matiz(i)
        for j, (a, b) in enumerate(zip(pos, pos[1:])):
            d.line(
                (a[0, i], a[1, i], b[0, i], b[1, i]),
                fill=cor(c, 0.16 + 0.066 * j),
                width=1 + j,
            )
    link = max(
        janela(t, 20.4, 24.4),
        janela(t, 44, 47.8),
        janela(t, 56, 62.95),
        janela(t, 0, 3),
    )
    if link:
        for i in range(14):
            d.line(
                (X[i], Y[i], X[i + 1], Y[i + 1]),
                fill=cor(matiz(i), 0.7 * link),
                width=3,
            )
    if 32.9 <= t < 33.15 or t >= 63:
        for x in [cx - 201, cx + 201] if t < 34 else [cx + 201]:
            d.line((x, 263, x, 955), fill=MENTA, width=2)
    for i in range(15):
        x, y = round(X[i]), round(Y[i])
        r = round((17 + i * 0.24) * zoom)
        gl, ball = esfera(i, r)
        for layer in [gl, ball]:
            im.paste(layer, (x - 2 * r, y - 2 * r), layer)
        if (11 <= t < 16 and i == 0) or (16 <= t < 20 and i == 14) or (63 <= t < 64.2):
            rr = r + 6 + int(4 * sin(t * 6))
            d.ellipse((x - rr, y - rr, x + rr, y + rr), outline=BRANCO, width=2)
        if 36 <= t < 44 and (t - 36) * 6 >= i:
            d.ellipse((x - 14, y - 14, x + 14, y + 14), fill=BRANCO)
            label(d, x, y, str(CONTAGENS[i]), 19, (12, 15, 32))
    a, u, v, w = [s for s in roteiro if t >= s[0]][-1]
    dy = 0 if a == 0 else round(12 * (1 - ease((t - a) * 5)))
    label(d, 344, 130 + dy, u, 54)
    label(d, 344, 202 + dy, v, 62, AMBAR if t < 63 else MENTA)
    if w:
        label(d, 337, 1014, w, 30, width=567)
    if t < 3:
        label(d, 344, 1081, "O N D A   D E   P Ê N D U L O S", 19, MENTA, "Mono-Bold")
    else:
        label(
            d,
            344,
            1082,
            f"SIMULAÇÃO    {min(sim // 30, 60):02d} / 60 s",
            23,
            MENTA,
            "Mono-Bold",
        )
        d.line((132, 1117, 556, 1117), fill=(57, 60, 78), width=3)
        end = 132 + round(424 * p / 1800)
        d.line((132, 1117, end, 1117), fill=MENTA, width=3)
        d.ellipse((end - 5, 1112, end + 5, 1122), fill=BRANCO)
    return im


def musica(destino):
    # Mudanças de clima e acentos nos padrões de 15, 20, 30, 40, 45 e 60 s.
    partes = []
    for i, (estilo, duracao, acentos) in enumerate(
        [(0, 20, [3, 11, 18]), (2, 16, [3, 13]), (1, 15, [4, 7, 12]), (0, 15, [5, 12])]
    ):
        partes.append(trecho(estilo, [20261216, i], duracao, acentos))
    audio = np.concatenate(partes)
    for k, instante in enumerate([60, 61, 62, 63]):
        t = np.arange(R) / R
        hz = 440 * 2 ** ([0, 3, 7, 12][k] / 12)
        audio[instante * R : (instante + 1) * R] += (
            0.24 * np.sin(2 * pi * hz * t) * np.exp(-6 * t) * np.minimum(1, 500 * t)
        )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "f32le",
            "-ar",
            str(R),
            "-ac",
            "1",
            "-i",
            "-",
            "-af",
            "loudnorm=I=-16:TP=-1.8:LRA=8",
            "-ar",
            str(R),
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            str(destino),
        ],
        input=audio.astype("<f4").tobytes(),
        check=True,
    )


def renderizar(destino):
    with tempfile.TemporaryDirectory() as pasta:
        som = Path(pasta) / "trilha.m4a"
        musica(som)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-i",
            str(som),
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-metadata",
            "comment=" + MARCA,
            "-movflags",
            "+faststart",
            str(destino),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for k in range(FPS * DURACAO):
                proc.stdin.write(quadro(k).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Falha ao renderizar os pêndulos.")
