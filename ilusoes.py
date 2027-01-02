"""Experiências de percepção para celular. Desenhos e trilhas procedurais."""

import random
import subprocess
import tempfile
from functools import lru_cache
from itertools import pairwise
from math import ceil, cos, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from trilha_dinamica import R, trecho

W, H, FPS = 720, 1280, 30
GOLD = "#ffcd75"
MINT = "#77f9ed"
WHITE = "#fffaf3"


@lru_cache(None)
def font(sz, style):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVu" + style + ".ttf", sz
    )


def label(im, y, txt, sz, color=WHITE, style="Sans-Bold", x=348, maxw=603, shadow=0):
    draw = ImageDraw.Draw(im)
    while draw.textlength(txt, font=font(sz, style)) > maxw:
        sz -= 1
    draw.text(
        (x, y),
        txt,
        fill=color,
        font=font(sz, style),
        anchor="mm",
        stroke_width=shadow,
        stroke_fill="#1d1630",
    )


def dot(d, x, y, r, c):
    d.ellipse((x - r, y - r, x + r, y + r), fill=c)


def ease(t):
    t = max(0, min(1, t))
    return t * t * (3 - 2 * t)


def glow(im, layer, r=9):
    blur = (
        layer.resize((layer.width // 3, layer.height // 3))
        .filter(ImageFilter.GaussianBlur(r / 3))
        .resize(layer.size)
    )
    im.paste(ImageChops.add(im, ImageChops.add(layer, blur)))


@lru_cache(None)
def sky():
    y, x = np.mgrid[0:H, 0:W]
    g = np.exp(-((x - 346) ** 2 + (y - 600) ** 2) / 124000)
    a = np.stack([3 + g * 5, 5 + g * 25, 19 + g * 29], axis=-1)
    a += np.random.default_rng(9).normal(size=(H, W, 1)) * 1.35
    return Image.fromarray(np.clip(a, 0, 255).astype("uint8"))


@lru_cache(None)
def wings():
    rng = np.random.default_rng(217)
    lines = []

    def curve(pts, clr, width=1):
        z = np.linspace(0, 1, 81)[:, None]
        p, q, r, s = map(np.array, pts)
        path = (
            p * (1 - z) ** 3
            + 3 * q * (1 - z) ** 2 * z
            + 3 * r * (1 - z) * z**2
            + s * z**3
        )
        lines.append((path, clr, width))
        return path

    # Two forewings and two scalloped hindwings, with cells radiating from the thorax.
    for upper in (True, False):
        if upper:
            org = (8, -28)
            edge = curve([(13, -48), (98, -174), (332, -286), (292, -171)], GOLD, 3)
            rim = curve([(292, -171), (284, -24), (218, 42), (42, 12)], GOLD, 2)
            contour = np.vstack((edge, rim))
            fill = "#137376"
        else:
            org = (10, 0)
            edge = curve([(32, 12), (222, -10), (252, 121), (151, 164)], MINT, 2)
            rim = curve([(151, 164), (59, 212), (12, 103), (8, 8)], MINT, 2)
            contour = np.vstack((edge, rim))
            fill = "#3757a2"
        for k in np.linspace(0.05, 0.97, 23):
            p = org + (contour - org) * k
            lines.append((p, fill, 1))
        for k in range(14, 151, 12):
            end = contour[k]
            bend = np.array([14, -28 if upper else 15])
            for sign in [-1, 1]:
                pt = contour[k + sign * 5]
                curve(
                    [
                        org,
                        0.72 * np.array(org) + 0.28 * pt + bend,
                        0.72 * pt + 0.28 * np.array(org) + bend * sign,
                        end,
                    ],
                    ("#45dcdf" if upper else "#7e98fb"),
                    1,
                )
            cx, cy = org + 0.86 * (end - org)
            a = np.linspace(0, 2 * pi, 29)
            for r in [3, 6, 8]:
                lines.append(
                    (
                        np.array([cx + np.cos(a) * r, cy + np.sin(a) * r]).T,
                        GOLD if upper else MINT,
                        1,
                    )
                )
        for k in [0.78, 0.94]:
            lines.append((org + (contour - org) * k, GOLD if upper else MINT, 2))
        for n in range(750):
            p = org + (contour[rng.integers(len(contour))] - org) * rng.random() ** 0.55
            lines.append(
                (
                    np.array([p]),
                    rng.choice([GOLD, MINT, "#fafaff"]),
                    rng.choice([1, 1, 2]),
                )
            )
    curve([(2, -65), (9, -112), (62, -137), (68, -166)], GOLD, 2)
    lines.append((np.array([[68, -166]]), GOLD, 5))
    pts = np.vstack([p for p, c, w in lines])
    return pts.T, [(len(p), str(c), int(w)) for p, c, w in lines]


@lru_cache(None)
def butterfly_frame(k):
    t = k / FPS
    (u, v), parts = wings()
    # Orthographic projection. Both depth interpretations yield identical frames.
    angle = 2 * pi * t / 6 + 0.35
    fold = 0.39 + 0.34 * np.sin(pi * t - 0.004 * v) + 0.08 * u / 310
    x = u * np.cos(fold)
    z = u * np.sin(fold)
    layer = Image.new("RGB", (680, 550))
    d = ImageDraw.Draw(layer)
    for sign in (-1, 1):
        coords = (
            np.column_stack(
                [
                    340 + sign * x * cos(angle) + z * sin(angle),
                    285 + v + 10 * sin(t * pi),
                ]
            )
            .round()
            .astype(int)
            .tolist()
        )
        offset = 0
        for idx, (n, c, w) in enumerate(parts):
            if n == 1:
                px, py = coords[offset]
                if idx % 31 == 0 and cos(0.91 * idx + pi * t) > 0.4:
                    dot(d, px, py, w + 1, c)
                else:
                    d.point((px, py), c)
            else:
                d.line(list(map(tuple, coords[offset : offset + n])), c, width=w)
            offset += n
    y = 285 + 10 * sin(t * pi)
    for j in range(20):
        dot(d, 340, y - 58 + j * 8, 10 - j * 0.34, "#d17f39")
        dot(d, 339, y - 59 + j * 8, 6 - j * 0.23, "#ffdf91")
    dot(d, 340, y - 66, 13, GOLD)
    dot(d, 340, y - 70, 7, WHITE)
    light = Image.new("RGB", layer.size)
    glow(light, layer, 11)
    return light


def butterfly(t):
    im = sky().copy()
    d = ImageDraw.Draw(im)
    rng = random.Random(813)
    for _ in range(240):
        x, y, r, p = (
            rng.random() * W,
            rng.random() * H,
            rng.random() ** 2 * 1.6,
            rng.random() * 6.28,
        )
        a = 0.6 + 0.38 * sin(p + pi * t)
        dot(
            d,
            x + 6 * sin(p + t * pi / 3),
            (y - t * H / 24) % H,
            r,
            tuple(int(q * a) for q in (74, 167, 198)),
        )
    box = (8, 330, 688, 880)
    im.paste(ImageChops.add(im.crop(box), butterfly_frame(round(t * FPS) % 180)), box)
    if t < 6:
        lines = ("Consegue inverter", "o giro da borboleta?", "Tente só com o olhar.")
    elif t < 12:
        lines = ("Olhe para a ponta", "de uma asa.", "Imagine que ela passa na frente.")
    elif t < 18:
        lines = (
            "Na próxima volta,",
            "troque o sentido.",
            "Imagine a mesma ponta passando atrás.",
        )
    else:
        lines = ("O giro mudou", "pra você?", "Sem pistas de profundidade, dá para")
    label(im, 203, lines[0], 49)
    label(im, 262, lines[1], 52, GOLD, "Serif-Bold")
    label(im, 925, lines[2], 32, MINT)
    if t >= 18:
        label(im, 965, "ver o giro nos dois sentidos.", 32, MINT)
    return im


def renderizar(day, destino):
    title, frame, score = EPISODIOS[day.isoformat()]
    duration = sum(d for _, d, _ in score)
    audio = np.concatenate(
        [
            trecho(style, [day.toordinal(), j], length, cues)
            for j, (style, length, cues) in enumerate(score)
        ]
    )
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "audio.f32"
        audio.astype("<f4").tofile(data)
        meta = f"Trilha original dinâmica | {day.isoformat()} | {title} | @cincia.tecnologia"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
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
            "-f",
            "f32le",
            "-ar",
            str(R),
            "-ac",
            "1",
            "-i",
            str(data),
            "-af",
            "loudnorm=I=-16:TP=-2:LRA=8",
            "-ar",
            str(R),
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-metadata",
            "comment=" + meta,
            "-metadata",
            "title=" + title,
            "-movflags",
            "+faststart",
            str(destino),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for k in range(FPS * duration):
                proc.stdin.write(frame(k / FPS).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Falha na renderização")


EPISODIOS = {
    "2026-12-18": (
        "O giro da borboleta | rotação ambígua",
        butterfly,
        [(0, 24, [6, 12, 18])],
    ),
}


@lru_cache(None)
def sunset():
    # A single illustration is held unchanged following adaptation to radial motion.
    rng = random.Random(7219)
    y, x = np.mgrid[:H, :W]

    def gradient(points):
        return np.stack(
            [
                np.interp(y, [j[0] for j in points], [j[1][i] for j in points])
                for i in range(3)
            ],
            axis=2,
        )

    a = gradient(
        [
            (0, (10, 7, 34)),
            (220, (42, 25, 80)),
            (430, (179, 66, 121)),
            (617, (255, 124, 88)),
            (765, (255, 185, 103)),
            (800, (181, 90, 118)),
            (990, (59, 31, 92)),
            (1240, (11, 9, 41)),
        ]
    )
    a += np.exp(-((x - 348) ** 2 + (y - 597) ** 2) / 30000)[:, :, None] * [43, 52, 8]
    a += np.random.default_rng(483).normal(size=(H, W, 1)) * 2
    im = Image.fromarray(a.clip(0, 255).astype("uint8"))
    d = ImageDraw.Draw(im)
    for j in range(93):
        dot(
            d, rng.randrange(W), rng.randrange(292, 455), rng.uniform(0, 1.5), "#ffcaab"
        )
    for j in range(16):
        xx, yy = rng.randrange(W), rng.randrange(362, 682)
        for k in range(12):
            xx += rng.randrange(-28, 27)
            yy += rng.randrange(-3, 5)
            l = rng.randrange(10, 97)
            d.ellipse(
                (xx - l, yy, xx + l, yy + rng.randrange(1, 5)),
                rng.choice(["#f38989", "#ffac86", "#e87989"]),
            )
    for j in range(-135, 136):
        w = (135**2 - j * j) ** 0.5
        d.line(
            (348 - w, 597 + j, 348 + w, 597 + j),
            (255, 249 - int(81 * (j + 135) / 270), 169 - int(94 * (j + 135) / 270)),
        )
    for j in range(9):
        yy = 628 + 11 * j
        w = (135**2 - (yy - 597) ** 2) ** 0.5
        d.rectangle((348 - w, yy, 348 + w, yy + 2 + j * 0.52), "#ff8561")

    def mountain(controls, color, ground, trees):
        z = np.arange(W)
        h = np.interp(z, *zip(*controls))
        for scale, amp in [(53, 17), (23, 11), (9, 5), (4, 3), (1, 2)]:
            xs = np.arange(0, W + scale, scale)
            h += np.interp(z, xs, [rng.uniform(-amp, amp) for _ in xs])
        d.polygon([(0, ground)] + list(enumerate(h.tolist())) + [(W, ground)], color)
        if trees:
            for i in range(0, W, 3):
                height = rng.uniform(7, trees)
                d.polygon(
                    [(i - 4, h[i] + 6), (i, h[i] - height), (i + 4, h[i] + 6)], color
                )

    mountain(
        [
            (0, 520),
            (120, 552),
            (210, 659),
            (252, 625),
            (350, 718),
            (488, 586),
            (562, 613),
            (714, 510),
        ],
        "#bb536d",
        759,
        0,
    )
    mountain(
        [
            (0, 463),
            (72, 511),
            (192, 665),
            (270, 706),
            (346, 747),
            (440, 720),
            (563, 648),
            (719, 549),
        ],
        "#773766",
        764,
        0,
    )
    mountain(
        [
            (0, 591),
            (108, 649),
            (177, 723),
            (260, 739),
            (355, 780),
            (525, 743),
            (615, 678),
            (719, 631),
        ],
        "#47234e",
        781,
        20,
    )
    lake = (
        im.crop((0, 439, W, 781))
        .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        .resize((W, 467))
    )
    lake = Image.blend(lake, im.crop((0, 781, W, 1248)), 0.38)
    for i in range(467):
        row = lake.crop((0, i, W, i + 1))
        dx = int(rng.gauss(0, 3 + i / 27))
        im.paste(row, (dx, i + 781))
    for j in range(1050):
        yy = rng.uniform(783, 1160)
        xx = rng.randrange(W)
        width = rng.uniform(1, 10 + (yy - 782) * 0.12)
        c = rng.choice(["#da6281", "#F59186", "#713965", "#4f2964"])
        if abs(xx - 348) < rng.uniform(5, 30 + (yy - 781) * 0.36):
            c = rng.choice(["#ffaa6a", "#ffd586", "#ff895e"])
        d.line((xx - width, yy, xx + width, yy), c, rng.randint(1, 3))
    for j in range(8):
        xx, yy = rng.randint(209, 486), rng.randint(364, 507)
        r = rng.randrange(7, 20)
        d.line(
            [
                (xx - r, yy - r * 0.27),
                (xx - r * 0.4, yy - r * 0.28),
                (xx, yy),
                (xx + r * 0.3, yy - r * 0.4),
                (xx + r, yy - r * 0.6),
            ],
            "#311932",
            3,
        )
    # Sailboat and its reflection.
    ink = "#1f1234"
    d.polygon([(268, 865), (389, 865), (370, 882), (290, 882)], ink)
    d.line((331, 748, 331, 868), ink, 4)
    d.polygon([(326, 757), (278, 854), (326, 850)], ink)
    d.polygon([(338, 773), (384, 858), (338, 850)], "#fff0aa")
    d.polygon([(332, 748), (355, 755), (332, 759)], "#ff5342")
    for j in range(30):
        xx = rng.randrange(306, 365)
        yy = 884 + j * 3
        d.line((xx - 22, yy, xx + 15, yy), ink, 2)
    mountain(
        [(0, 874), (133, 1008), (350, 1205), (551, 1039), (719, 946)],
        "#140e2a",
        1280,
        25,
    )
    for side in [0, 1]:
        for i in range(33):
            xx = rng.randrange(181)
            yy = 960 + xx * 1.07
            h = rng.uniform(65, 420) * (1 - xx / 240)
            if side:
                xx = 720 - xx
            for j in range(40):
                top = yy - h + j * h / 40
                size = h * (0.01 + 0.15 * j / 40) * rng.uniform(0.4, 1)
                d.polygon(
                    [
                        (xx - size, top + h * 0.1),
                        (xx, top - 9),
                        (xx + size, top + h * 0.1),
                        (xx, top + h * 0.08),
                    ],
                    "#0c0b20",
                )
    return im


@lru_cache(None)
def tunnel_map():
    y, x = np.mgrid[:H, :W].astype("float32")
    x -= 348
    y -= 597
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    # Continuous radial drift at 1.5 cycles/s, with a low-contrast peripheral fade.
    phase = 4 * theta + 42 * np.log(1 + r / 146) + 0.64 * np.sin(12 * theta)
    mask = np.minimum(1, np.maximum(0.08, np.minimum((y + 327) / 128, (302 - y) / 134)))
    mask = (mask * np.minimum(1, r / 34) * 15).astype("uint16")
    return ((phase * (256 / (2 * pi))).astype("int32") % 256 + mask * 256).astype(
        "uint16"
    )


@lru_cache(None)
def palette(k):
    p = (np.arange(256) + k * 256 / 20) % 256
    colors = [
        (34, 15, 72),
        (105, 55, 167),
        (249, 103, 143),
        (255, 185, 86),
        (255, 233, 155),
        (159, 241, 215),
        (18, 147, 196),
        (43, 35, 115),
        (34, 15, 72),
    ]
    cols = np.stack(
        [np.interp(p, np.linspace(0, 256, 9), c) for c in zip(*colors)], axis=1
    )
    return (
        (
            np.array([12, 7, 36])
            + (cols[None, :, :] - [12, 7, 36]) * np.linspace(0, 1, 16)[:, None, None]
        )
        .reshape(-1, 3)
        .astype("uint8")
    )


def spiral(t):
    if t < 20:
        im = Image.fromarray(palette(round(t * FPS) % 20)[tunnel_map()])
        label(im, 187, "Fixe o olhar no ponto.", 52)
        label(im, 252, "Depois, observe a paisagem.", 33, "#ffd398")
        d = ImageDraw.Draw(im)
        dot(d, 348, 597, 36, "#180c31")
        d.arc((319, 568, 377, 626), -90, 270 - 360 * t / 20, fill="#ffd578", width=4)
        dot(d, 348, 597, 8, WHITE)
        label(im, 945, str(ceil(20 - t)) + " s", 46, "#ffce86", "SansMono-Bold")
        label(im, 1006, "Pode piscar normalmente.", 27)
    else:
        im = sunset().copy()
        if t < 23:
            d = ImageDraw.Draw(im)
            dot(d, 348, 597, 8, "#361435")
        elif t < 27:
            label(im, 173, "O sol se mexeu?", 56, "#ffda95", "Serif-Bold")
            label(im, 248, "A paisagem está parada.", 35)
        else:
            label(im, 148, "Pós-efeito de movimento", 43, "#ffda95")
            label(im, 206, "A visão se adapta ao movimento.", 31)
            label(im, 254, "O cenário pode parecer se expandir.", 31)
    return im


EPISODIOS["2026-12-19"] = (
    "O sol se mexeu? | espiral e paisagem estática",
    spiral,
    [(2, 32, [20, 27])],
)


def marker(im, n, txt, fg, bg):
    label(im, 130, f"0{n} / 03   {txt}", 25, fg, "SansMono-Bold")
    d = ImageDraw.Draw(im)
    for i in range(3):
        x = 288 + 42 * i
        d.rounded_rectangle((x, 160, x + 36, 166), 3, fill=fg if i < n else bg)


def vanish(t):
    base = "#040719"
    im = Image.new("RGB", (W, H), base)
    d = ImageDraw.Draw(im)
    yellow = "#ffdf3c"
    # A moving mask. The targets are always drawn last, including during the reveal.
    theta = min(15, t) * 0.91
    cs, sn = cos(theta), sin(theta)
    fade = 1 - 0.88 * ease((t - 15) * 1.7)
    ink = tuple(round(a + (b - a) * fade) for a, b in [(4, 40), (7, 100), (25, 244)])
    for i in range(-12, 13):
        for j in range(-12, 13):
            px = 348 + 43 * (i * cs - j * sn)
            py = 590 + 43 * (i * sn + j * cs)
            if px < -12 or px > 732 or py < 292 or py > 872:
                continue
            for dx, dy in [(cs, sn), (-sn, cs)]:
                d.line((px - 10 * dx, py - 10 * dy, px + 10 * dx, py + 10 * dy), ink, 4)
    for x, y in [(171, 450), (525, 450), (348, 791)]:
        dot(d, x, y, 19, base)
        dot(d, x, y, 12, yellow)
        if t >= 15:
            r = 25 + 12 * ease(t - 15)
            d.ellipse((x - r, y - r, x + r, y + r), outline=yellow, width=2)
    dot(d, 348, 590, 30, base)
    dot(d, 348, 590, 11 + 2 * cos(t * 2 * pi), "#ff456c")
    marker(im, 1, "SUMIÇO", yellow, "#42386c")
    if t < 15:
        label(im, 227, "Olhe só para o ponto vermelho.", 47)
        label(im, 942, "Algum ponto amarelo sumiu?", 43, yellow)
        d.rectangle((148, 1004, 548, 1009), "#272e61")
        d.rectangle((148, 1004, 148 + 400 * t / 15, 1009), "#ff456c")
    elif t < 18:
        label(im, 227, "Olhe para os pontos amarelos.", 46)
        label(im, 945, "Os três ficaram aqui o tempo todo.", 34, yellow)
    else:
        label(im, 227, "Cegueira induzida por movimento", 35)
        label(im, 932, "O fundo em movimento pode", 34, yellow)
        label(im, 980, "fazer pontos fixos sumirem da vista.", 32)
    return im


@lru_cache(None)
def arcade():
    im = Image.new("RGB", (W, H), "#f7dbbd")
    d = ImageDraw.Draw(im)
    for i in range(0, W, 13):
        for j in range(0, H, 13):
            dot(d, i, j, 1, "#eabd9c")
    # Bold racing stripes around the test field.
    for y in [345, 846]:
        d.rectangle((0, y, 720, y + 32), "#331649")
        for x in range(-40, 730, 44):
            d.polygon(
                [(x, y), (x + 24, y), (x + 6, y + 32), (x - 18, y + 32)], "#fb613c"
            )
    return im


def race(t):
    im = arcade().copy()
    dark = "#271038"
    red = "#c12d19"
    marker(im, 2, "CORRIDA", dark, "#d09c82")
    d = ImageDraw.Draw(im)
    # Both edges see the same local contrast, four stripe widths apart.
    f = ease((t - 6.8) * 2) - ease((t - 12.4) * 2)
    for i in range(30):
        g = int((26 if i % 2 else 231) * (1 - f) + 134 * f)
        d.rectangle((i * 24, 378, i * 24 + 23, 845), (g, g, g))
    x = 54 + round(564 * (1 - abs(t % 6 - 3) / 3))
    for y, ink in [(518, "#151597"), (704, "#ffff19")]:
        d.rectangle((x, y - 23, x + 95, y + 23), ink)
    if 7.4 <= t < 15:
        d.line((x + 48, 543, x + 48, 680), red, 5)
    if t < 7:
        label(im, 229, "Quem passa na frente?", 49, dark)
        label(im, 943, "Olhe entre os dois blocos.", 41, red)
    elif t < 10:
        label(im, 229, "Empate!", 65, dark, "Serif-Bold")
        label(im, 943, "Eles andam lado a lado.", 41, red)
    elif t < 13:
        label(im, 229, "Olhe para a linha.", 53, dark)
        label(im, 943, "Vou trazer as listras de volta.", 36, red)
    else:
        label(im, 229, "Parecem dar passos?", 49, dark)
        label(im, 932, "O contraste com as listras muda", 33, red)
        label(im, 981, "a velocidade que você percebe.", 32, dark)
    return im


@lru_cache(None)
def jewel(gold):
    size = 96
    y, x = np.mgrid[-size:size, -size:size] / 4
    r = np.hypot(x, y)
    rgb = np.zeros((size * 2, size * 2, 4))
    rgb[:, :, :3] = np.array([255, 134, 2] if gold else [5, 196, 188])
    rgb[:, :, :3] *= (0.86 + 0.23 * np.cos(r / 18 * pi) - 0.012 * y)[:, :, None]
    rgb[:, :, :3] += np.exp(-((x + 5) ** 2 + (y + 6) ** 2) / 25)[:, :, None] * [
        220,
        207,
        181,
    ]
    rgb[:, :, :3] += np.exp(-((r - 16) ** 2) / 4)[:, :, None] * [91, 116, 124]
    rgb[:, :, 3] = 255 * (r < 18.5)
    return Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).resize(
        (48, 48), Image.Resampling.LANCZOS
    )


def wheel(t):
    im = sky().copy()
    marker(im, 3, "ÓRBITA", MINT, "#353258")
    layer = Image.new("RGB", (W, 655))
    d = ImageDraw.Draw(layer)
    cx, cy, r = 348, 327, 277
    for q in range(180):
        a = q * pi / 90
        dx, dy = cos(a), sin(a)
        extra = 16 if q % 15 == 0 else 7 if q % 3 == 0 else 4
        d.line(
            (
                cx + (r + 8) * dx,
                cy + (r + 8) * dy,
                cx + (r + 8 + extra) * dx,
                cy + (r + 8 + extra) * dy,
            ),
            "#258483",
            2,
        )
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline="#52c4b9", width=2)
    points = []
    for k in range(16):
        a = k * pi / 16
        # Tusi couple. Every point oscillates on a fixed diameter.
        dist = r * cos(2 * pi * t / 4 - a)
        dx, dy = cos(a), sin(a)
        px, py = cx + dist * dx, cy + dist * dy
        points.append((round(px), round(py)))
        if 8 <= t < 19 and (k == 0 or (t >= 14 and t >= 14 + k * 0.14)):
            d.line(
                (cx - r * dx, cy - r * dy, cx + r * dx, cy + r * dy),
                "#f99826" if k == 0 else "#187674",
                4 if k == 0 else 2,
            )
        dot(d, px, py, 17, "#f48509" if k == 0 and t >= 4 else "#28c3c8")
    box = (0, 278, 720, 933)
    light = im.crop(box)
    glow(light, layer, 15)
    im.paste(light, box)
    for k, (px, py) in reversed(list(enumerate(points))):
        ball = jewel(k == 0 and t >= 4)
        im.paste(ball, (px - 24, py + 278 - 24), ball)
    if t < 4:
        a, b = "Vê um círculo girando?", "Escolha uma bolinha e siga com os olhos."
    elif t < 8:
        a, b = "Agora siga a laranja.", "Que caminho ela faz?"
    elif t < 11:
        a, b = "Uma linha reta!", "Ela só vai e volta."
    elif t < 14:
        a, b = "E as outras 15?", "Tente acompanhar uma turquesa."
    elif t < 19:
        a, b = "Todas em linha reta.", "Cada uma percorre seu próprio diâmetro."
    else:
        a, b = "Olhe para o conjunto.", "Seu cérebro agrupa os movimentos."
    label(im, 232, a, 48)
    label(im, 975, b, 34, GOLD if 4 <= t < 14 else MINT)
    if t >= 19:
        label(im, 1022, "Viu o círculo voltar?", 32)
    return im


def compilation(t):
    if t < 22:
        return vanish(t)
    if t < 40:
        return race(t - 22)
    return wheel(t - 40)


EPISODIOS["2026-12-20"] = (
    "Três ilusões | pontos que somem, corrida e movimento de Tusi",
    compilation,
    [(0, 22, [15, 18]), (1, 18, [7, 13]), (2, 24, [4, 8, 14, 19])],
)


# Perspective and target cells for the checker-shadow demonstration.
SHADOW_TILES = ((5, 2), (3, 3))
TARGET_GRAY = 114


def shadow_xy(col, row):
    return (161 + 65 * col - 14 * row, 432 + 7 * col + 49 * row)


@lru_cache(None)
def shadow_board():
    """Original rendering of Adelson's checker-shadow illusion."""
    y, x = np.mgrid[:H, :W]
    falloff = np.exp(-((x - 353) ** 2 + (y - 610) ** 2) / 286000)
    canvas = np.array([22, 16, 27]) + falloff[..., None] * [45, 25, 25]
    canvas += np.random.default_rng(37).normal(0, 0.55, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(canvas, 0, 255)))
    d = ImageDraw.Draw(im)
    corners = [shadow_xy(c, r) for c, r in ((0, 0), (7, 0), (7, 7), (0, 7))]
    for i, j, color in ((1, 2, "#4f302e"), (2, 3, "#925439")):
        a, b = corners[i], corners[j]
        d.polygon([a, b, (b[0], b[1] + 18), (a[0], a[1] + 18)], color)

    # Invert the affine projection to evaluate the board and its penumbra.
    col = (49 * (x - 161) + 14 * (y - 432)) / 3283
    row = (-7 * (x - 161) + 65 * (y - 432)) / 3283
    board = (col >= 0) & (col < 7) & (row >= 0) & (row < 7)
    is_light = (np.floor(col) + np.floor(row)) % 2 == 0
    dist = np.abs((col - 1.28) - 1.04 * (row - 1.36))
    penumbra = np.clip((1.46 - dist) / 0.33, 0, 1)
    penumbra *= np.clip((col + row - 2.1) / 0.65, 0, 1)
    lit = np.where(is_light, 215, TARGET_GRAY)
    shade = np.where(is_light, TARGET_GRAY, 50)
    gray = np.rint(lit + (shade - lit) * penumbra).astype(np.uint8)
    arr = np.array(im)
    arr[board] = gray[board, None]
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)

    # Copper cylinder. Its shadow runs diagonally along the checkerboard.
    cx, cy = shadow_xy(1.28, 1.36)
    top, radius = cy - 114, 49
    for dx in range(-radius, radius + 1):
        curve = max(0, 1 - (dx / radius) ** 2) ** 0.5
        shine = np.exp(-(((dx + 22) / 18) ** 2))
        ink = tuple(
            round(a + b * shine + c * curve)
            for a, b, c in ((88, 116, 38), (37, 83, 23), (30, 53, 14))
        )
        d.line((cx + dx, top + 23 * curve, cx + dx, cy + 23 * curve), ink, 2)
    d.ellipse(
        (cx - radius, top - 23, cx + radius, top + 23),
        fill="#ffc58a",
        outline="#ffe3b6",
        width=2,
    )
    d.ellipse((cx - 35, top - 15, cx + 35, top + 15), outline="#d69564", width=2)
    d.line((cx - 42, cy - 2, cx - 42, top + 15), "#e89864", 2)
    return im


def checker_shadow(t):
    im = shadow_board().copy()
    d = ImageDraw.Draw(im)
    paper, copper, muted = "#fff1df", "#ffc081", "#dcc3b9"
    label(im, 143, "TESTE DE PERCEPÇÃO", 23, copper, "SansMono-Bold")
    if t < 11:
        label(im, 223, "Qual quadrado", 54, paper, "Serif-Bold")
        label(im, 289, "é mais escuro?", 54, copper, "Serif-Bold")
        label(im, 910, "Compare A e B.", 38, paper)
        label(im, 964, "Revelação em " + str(ceil(11 - t)) + " s", 26, muted)
    elif t < 18:
        label(im, 227, "O mesmo cinza.", 55, copper, "Serif-Bold")
        label(im, 295, "Acompanhe a faixa.", 34, paper)
        label(im, 922, "A faixa liga os dois tons", 34, paper)
        label(im, 966, "sem mudar de cor.", 34, paper)
    else:
        label(im, 223, "A sombra muda", 50, paper, "Serif-Bold")
        label(im, 288, "o que você percebe.", 49, copper, "Serif-Bold")
        label(im, 913, "Sua visão compensa a sombra", 32, paper)
        label(im, 955, "e faz B parecer mais claro.", 32, paper)
        label(im, 1024, "ILUSÃO DA SOMBRA DE ADELSON", 22, muted, "SansMono-Bold")
    if 11 <= t < 18:
        d.line(
            [
                shadow_xy(5.5, 2.72),
                shadow_xy(5.5 - 2 * ease(t - 11), 2.72 + ease(t - 11)),
            ],
            fill=(TARGET_GRAY,) * 3,
            width=33,
        )
    for letter, (col, row) in zip("AB", SHADOW_TILES):
        px, py = shadow_xy(col + 0.5, row + 0.28)
        d.ellipse(
            (px - 15, py - 15, px + 15, py + 15),
            fill="#281c21",
            outline=copper,
            width=2,
        )
        d.text(
            (px, py - 1), letter, anchor="mm", font=font(18, "Sans-Bold"), fill=paper
        )
    return im


EPISODIOS["2026-12-21"] = (
    "Qual quadrado é mais escuro? | ilusão da sombra de Adelson",
    checker_shadow,
    [(2, 26, [11, 18])],
)


@lru_cache(None)
def aperture_background():
    """An instrument panel around the aperture, with a static dotted grid."""
    y, x = np.mgrid[:H, :W]
    light = np.exp(-((x - 347) ** 2 + (y - 602) ** 2) / 233000)
    rgb = np.array([12, 23, 37]) + light[..., None] * [15, 33, 43]
    rgb += np.random.default_rng(122).normal(0, 0.6, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    d = ImageDraw.Draw(im)
    for px in range(32, W, 24):
        for py in range(353, 889, 24):
            dot(d, px, py, 0.75, "#40596a")
    return im


def barber_aperture(t):
    """Move the same diagonal texture rightward behind differently shaped windows."""
    im = aperture_background().copy()
    d = ImageDraw.Draw(im)
    center_x, center_y = 348, 598
    first_change = ease((t - 7) / 0.85)
    second_change = ease((t - 14) / 0.85)
    width = round(124 + 400 * first_change)
    height = round(458 - 332 * first_change + 154 * second_change)
    x0, y0 = center_x - width // 2, center_y - height // 2
    x1, y1 = x0 + width, y0 + height
    d.rounded_rectangle((x0 - 18, y0 - 12, x1 + 18, y1 + 21), 17, fill="#0d1b2a")
    d.rounded_rectangle(
        (x0 - 12, y0 - 12, x1 + 12, y1 + 12),
        14,
        fill="#122637",
        outline="#72b6cd",
        width=2,
    )

    # Texture coordinates do not depend on the aperture. The fractional
    # phase of every point stays constant as it moves horizontally at speed.
    speed, period = 88, 78
    y, x = np.ogrid[y0:y1, x0:x1]
    phase = (x + 0.92 * (y - center_y) - speed * t) % period
    stripe = np.clip((period / 2 - phase) / 2 + 0.5, 0, 1)
    stripe *= np.clip(phase / 2 + 0.5, 0, 1)
    low = np.array([48, 62, 118])
    high = np.array([143, 225, 207])
    tex = low + stripe[..., None] * (high - low)
    im.paste(Image.fromarray(tex.astype(np.uint8)), (x0, y0))

    # A tracer anchored to the moving texture reveals the actual direction.
    if t >= 15:
        tracer_x = 48 + ((speed * t + 11) % (8 * period))
        if x0 + 13 <= tracer_x < x1 - 13:
            dot(d, tracer_x, center_y, 13, "#183344")
            dot(d, tracer_x, center_y, 9, "#ffbf71")
        d.line((center_x - 37, 786, center_x + 35, 786), "#ffbf71", width=4)
        d.line(
            [(center_x + 23, 774), (center_x + 37, 786), (center_x + 23, 798)],
            "#ffbf71",
            width=4,
        )

    soft, bright, accent = "#b2cadd", "#eef8fa", "#9cebd7"
    if t < 7:
        title = ("Pra onde vão", "as listras?")
        footer = ("Siga uma listra com o olhar.", "Escolha a direção que você vê.")
    elif t < 14:
        title = ("E agora?", "Mudou a direção?")
        footer = ("Siga as listras de novo.", "Repare na forma da janela.")
    elif t < 22:
        title = ("Siga a", "bolinha laranja.")
        footer = ("Ela vai para a direita.", "As listras também.")
    else:
        title = ("A borda muda", "o movimento que você vê.")
        footer = ("O desenho desliza para a direita", "em todas as janelas.")
    label(im, 206, title[0], 56, bright)
    label(im, 270, title[1], 52, accent)
    label(im, 918, footer[0], 34, bright)
    label(im, 965, footer[1], 29, soft)
    if t >= 22:
        label(im, 1046, "ILUSÃO DO POSTE DE BARBEIRO", 22, accent, "SansMono-Bold")
    progress_y = 1032 if t < 22 else 1091
    d.rectangle((145, progress_y, 551, progress_y + 5), fill="#2e5063")
    progress = round(406 * t / 29)
    if progress:
        d.rectangle((145, progress_y, 145 + progress, progress_y + 5), fill=accent)
    return im


EPISODIOS["2026-12-22"] = (
    "Pra onde vão as listras? | ilusão do poste de barbeiro",
    barber_aperture,
    [(1, 29, [7, 14, 22])],
)


CONTOUR_BG = "#f6ead4"
CONTOUR_INK = "#202945"
CONTOUR_ACCENT = "#9a402f"
CONTOUR_VERTICES = ((348, 428), (166, 743), (530, 743))
CONTOUR_RADIUS = 84


@lru_cache(None)
def contour_backdrop():
    im = Image.new("RGB", (W, H), "#e9d9bf")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((52, 341, 644, 865), 25, fill="#cfb99e")
    d.rounded_rectangle((52, 333, 644, 854), 25, fill=CONTOUR_BG)
    d.line((189, 170, 507, 170), "#ad8765", 1)
    d.line((189, 1035, 507, 1035), "#ad8765", 1)
    return im


@lru_cache(maxsize=96)
def contour_cutout(angle):
    """Draw an inducer at double resolution to smooth the rotating edge."""
    radius = CONTOUR_RADIUS * 2
    side = 2 * radius + 8
    box = (4, 4, side - 5, side - 5)
    im = Image.new("RGB", (side, side), CONTOUR_BG)
    d = ImageDraw.Draw(im)
    d.pieslice(box, start=angle + 30, end=angle + 330, fill=CONTOUR_INK)
    return im.resize((side // 2, side // 2), Image.Resampling.LANCZOS)


def illusory_triangle(t):
    im = contour_backdrop().copy()
    offset = 97 * (ease((t - 6) / 2) - ease((t - 11) / 2))
    for (x, y), direction in zip(CONTOUR_VERTICES, (90, -30, 210)):
        inducer = contour_cutout(round(direction + offset))
        im.paste(inducer, (x - inducer.width // 2, y - inducer.height // 2))

    if t < 6:
        title = ("Vê um triângulo", "entre os recortes?")
        detail = ("Siga uma borda com o olhar.", "Repare no espaço entre os círculos.")
    elif t < 11:
        title = ("E agora?", "As bordas sumiram?")
        detail = (
            "Continue olhando para o centro.",
            "Veja o que acontece quando giram.",
        )
    elif t < 16:
        title = ("O triângulo", "voltou?")
        detail = (
            "Tente seguir a borda de novo.",
            "Observe o trecho entre dois círculos.",
        )
    elif t < 21:
        title = ("Aqui está a borda", "que você imaginou.")
        detail = ("Agora eu desenho o contorno.", "Compare com o que você viu antes.")
        d = ImageDraw.Draw(im)
        vertices = (*CONTOUR_VERTICES, CONTOUR_VERTICES[0])
        for i, (start, end) in enumerate(pairwise(vertices)):
            fraction = ease((t - 16 - 0.45 * i) / 0.85)
            if fraction:
                tip = tuple(a + (b - a) * fraction for a, b in zip(start, end))
                d.line([start, tip], fill=CONTOUR_ACCENT, width=5)
    else:
        title = ("Seu cérebro", "completa as bordas.")
        detail = ("Os recortes sugerem a forma.", "O contorno é uma ilusão.")

    label(im, 131, "PERCEPÇÃO VISUAL", 23, CONTOUR_ACCENT, "SansMono-Bold")
    label(im, 219, title[0], 53, CONTOUR_INK, "Serif-Bold")
    label(im, 279, title[1], 51, CONTOUR_INK, "Serif-Bold")
    label(im, 919, detail[0], 33, CONTOUR_INK)
    label(im, 963, detail[1], 27, CONTOUR_ACCENT)
    if t >= 21:
        label(im, 1080, "TRIÂNGULO DE KANIZSA", 22, CONTOUR_INK, "SansMono-Bold")
    return im


EPISODIOS["2026-12-23"] = (
    "Vê um triângulo entre os recortes? | contornos ilusórios de Kanizsa",
    illusory_triangle,
    [(2, 27, [6, 11, 16, 21])],
)


# Edições de reserva: arte e implementação próprias, guiadas pelo formato
# interativo de vídeos recentes sobre percepção e movimentos ambíguos.
def reserve_card(bg, panel, accent, title, sub, t, duration):
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((39, 331, 656, 875), 24, fill=panel)
    d.line((64, 319, 630, 319), accent, 3)
    label(im, 195, title[0], 61)
    label(im, 266, title[1], 62, accent)
    label(im, 926, sub[0], 35)
    label(im, 977, sub[1], 29, accent)
    d.rectangle((104, 1046, 592, 1051), fill="#3b4655")
    length = int(488 * min(1, t / duration))
    if length > 0:
        d.rectangle((104, 1046, 104 + length, 1051), fill=accent)
    return im


def reserve_vase(t):
    # A fronte é uma única silhueta simétrica própria. O interior é o vaso;
    # o exterior são dois perfis. Nenhuma imagem externa.
    bg, paper, ink, accent = "#171d31", "#f6e6c0", "#202a47", "#f4b85d"
    if t < 6:
        title, sub = (
            ("Vaso ou", "dois rostos?"),
            ("O que você viu primeiro?", "Tente enxergar a outra figura."),
        )
    elif t < 12:
        title, sub = (
            ("Foque agora", "nas bordas."),
            ("Repare no nariz e na boca.", "Você consegue alternar?"),
        )
    elif t < 18:
        title, sub = (
            ("Os dois estão", "no mesmo desenho."),
            ("A linha separa rosto e vaso.", "A figura e o fundo se alternam."),
        )
    else:
        title, sub = (
            ("Qual apareceu", "primeiro para você?"),
            ("VASO DE RUBIN", "Seu cérebro decide o que é figura."),
        )
    im = reserve_card(bg, paper, accent, title, sub, t, 22)
    d = ImageDraw.Draw(im)
    # Perfil voltado ao centro: testa, nariz, boca, queixo, pescoço.
    left = [
        (227, 358),
        (225, 398),
        (242, 438),
        (245, 465),
        (266, 483),
        (294, 507),
        (266, 522),
        (257, 537),
        (270, 550),
        (258, 565),
        (271, 581),
        (259, 609),
        (242, 633),
        (221, 663),
        (220, 701),
        (253, 745),
        (296, 801),
        (296, 838),
    ]
    right = [(696 - x, y) for x, y in reversed(left)]
    points = left + right
    d.polygon(points, fill=ink)
    if 12 <= t < 18:
        d.line(left, fill="#b76525", width=5, joint="curve")
        d.line([(696 - x, y) for x, y in left], fill="#b76525", width=5, joint="curve")
    if 6 <= t < 12:
        for x, y in [(278, 510), (418, 510)]:
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#b76525")
    return im


def reserve_cube(t):
    # Projeção ortográfica sem oclusão: arestas idênticas, profundidade ambígua.
    bg, panel, accent = "#101f32", "#142f44", "#72f0d1"
    if t < 6:
        title, sub = (
            ("Qual lado está", "mais perto?"),
            ("Olhe para o cubo girando.", "Tente inverter sua profundidade."),
        )
    elif t < 12:
        title, sub = (
            ("Faça o cubo", "inverter sozinho."),
            ("Mude a atenção para outro vértice.", "Não precisa piscar sem parar."),
        )
    elif t < 18:
        title, sub = (
            ("O destaque muda", "sua percepção."),
            ("Agora uma face ganha uma pista.", "Antes, ambas eram possíveis."),
        )
    else:
        title, sub = (
            ("Seu cérebro", "escolhe a frente."),
            ("A projeção não indica a profundidade.", "CUBO AMBÍGUO"),
        )
    im = reserve_card(bg, panel, accent, title, sub, t, 22)
    d = ImageDraw.Draw(im)
    angle = t * 0.62 + 0.58
    points = []
    for zi in (-1, 1):
        for yi in (-1, 1):
            for xi in (-1, 1):
                x = xi * cos(angle) + zi * sin(angle)
                z = -xi * sin(angle) + zi * cos(angle)
                y = yi * cos(0.42) - z * sin(0.42)
                points.append((348 + x * 150, 600 + y * 150))
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if (i ^ j) in (1, 2, 4)]
    if 12 <= t < 18:
        face = [0, 1, 3, 2] if t < 15 else [4, 5, 7, 6]
        d.polygon([points[i] for i in face], fill="#265f72")
    for i, j in edges:
        d.line((points[i], points[j]), fill="#89e1e2", width=5)
    for x, y in points:
        dot(d, x, y, 6, "#ecfeff")
    if 6 <= t < 12:
        x, y = points[0] if t < 9 else points[7]
        dot(d, x, y, 10, "#ffc878")
    return im


def reserve_quartet(t):
    # Dois pares diagonais alternam em baixa frequência, sem flash de tela.
    # A separação espacial favorece um dos dois movimentos aparentes.
    bg, panel, accent = "#28192d", "#36263b", "#ffbb84"
    if t < 6:
        title, sub = (
            ("Sobe e desce", "ou vai de lado?"),
            ("Acompanhe os pontos.", "Qual movimento seu cérebro vê?"),
        )
    elif t < 12:
        title, sub = (
            ("E se eu mudar", "a distância?"),
            ("Observe a direção de novo.", "Tente ver o outro movimento."),
        )
    elif t < 18:
        title, sub = (
            ("Nunca houve", "trajeto desenhado."),
            ("Só dois pares em posições fixas.", "Seu cérebro cria a ligação."),
        )
    else:
        title, sub = (
            ("Viu a mudança", "de direção?"),
            ("MOVIMENTO APARENTE", "Volte e compare as duas distâncias."),
        )
    im = reserve_card(bg, panel, accent, title, sub, t, 22)
    d = ImageDraw.Draw(im)
    change = ease((t - 6) / 1.7)
    dx = 188 - 109 * change
    dy = 79 + 109 * change
    pts = [
        (348 - dx, 601 - dy),
        (348 + dx, 601 - dy),
        (348 - dx, 601 + dy),
        (348 + dx, 601 + dy),
    ]
    phase = int(t / 0.50) % 2
    active = (0, 3) if phase == 0 else (1, 2)
    for i, (x, y) in enumerate(pts):
        d.ellipse(
            (x - 32, y - 32, x + 32, y + 32),
            fill="#ffd49c" if i in active else "#46374a",
        )
        if t >= 12:
            d.ellipse((x - 37, y - 37, x + 37, y + 37), outline="#b88c99", width=2)
    if 12 <= t < 18:
        label(im, 848, "Apenas posições alternadas", 25, "#f7ba9a")
    return im


EPISODIOS.update(
    {
        "2026-12-25": (
            "Qual lado está mais perto? | cubo ambíguo",
            reserve_cube,
            [(1, 22, [6, 12, 18])],
        ),
        "2026-12-26": (
            "Vaso ou dois rostos? | figura e fundo",
            reserve_vase,
            [(2, 22, [6, 12, 18])],
        ),
        "2026-12-27": (
            "Sobe e desce ou vai de lado? | movimento aparente",
            reserve_quartet,
            [(0, 22, [6, 12, 18])],
        ),
    }
)


CAST_FLOOR_Y = 470
CAST_CENTER = (348, 563)
CAST_RADIUS = 91


@lru_cache(None)
def cast_shadow_scene():
    """A fixed perspective grid gives the shadow a visible floor plane."""
    y, x = np.mgrid[:H, :W]
    halo = np.exp(-((x - 342) ** 2 + (y - 585) ** 2) / 185000)
    colors = np.array([32, 19, 36]) + halo[..., None] * [52, 26, 31]
    floor = np.clip((y - CAST_FLOOR_Y) / 390, 0, 1)
    floor_colors = np.array([106, 58, 72]) + floor[..., None] * [85, 56, 34]
    colors = np.where((y >= CAST_FLOOR_Y)[..., None], floor_colors, colors)
    # Fade the plane into the dark footer so the effect and text stay separate.
    fade = np.clip((y - 835) / 160, 0, 1)
    colors = colors + fade[..., None] * (np.array([32, 19, 36]) - colors)
    colors += np.random.default_rng(302).normal(0, 0.6, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(colors, 0, 255)))
    guide = Image.new("RGBA", im.size)
    d = ImageDraw.Draw(guide)
    for target_x in range(-1300, 2000, 175):
        d.line(((348, CAST_FLOOR_Y), (target_x, 914)), fill="#fbd6ad32", width=2)
    for py in (477, 492, 516, 550, 601, 675, 777, 913):
        d.line((0, py, W, py), fill="#fbd6ad34", width=2)
    return Image.alpha_composite(im.convert("RGBA"), guide).convert("RGB")


@lru_cache(None)
def cast_sphere():
    """Shade a sphere in screen coordinates with a fixed upper-left light."""
    radius = CAST_RADIUS
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1] / radius
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    light = np.clip(-0.48 * x - 0.51 * y + 0.71 * z, 0, 1)
    shine = np.exp(-((x + 0.34) ** 2 + (y + 0.41) ** 2) / 0.045)
    rgb = (
        np.array([12, 43, 53])
        + light[..., None] * [53, 160, 134]
        + shine[..., None] * [155, 55, 61]
    )
    alpha = np.clip((1 - np.hypot(x, y)) * radius, 0, 1) * 255
    return Image.fromarray(np.uint8(np.dstack((np.clip(rgb, 0, 255), alpha))))


def moving_cast_shadow(t):
    im = cast_shadow_scene().copy()
    cx, cy = CAST_CENTER
    # Move the oval while the sphere's position and lighting remain fixed.
    lift = (1 - cos(2 * pi * t / 4.7 + 0.36)) / 2
    shadow_center_x, shadow_center_y = 353 + lift * 66, 659 + lift * 144
    shadow_width, shadow_height = 80 + 18 * lift, 18 + 9 * lift
    shadow_box = (int(shadow_center_x - 126), int(shadow_center_y - 53))
    shadow_mask = Image.new("L", (253, 107))
    mask_draw = ImageDraw.Draw(shadow_mask)
    mask_draw.ellipse(
        (
            126 - shadow_width,
            53 - shadow_height,
            126 + shadow_width,
            53 + shadow_height,
        ),
        fill=151 - round(42 * lift),
    )
    im.paste(
        "#281427",
        shadow_box,
        shadow_mask.filter(ImageFilter.GaussianBlur(5 + 7 * lift)),
    )
    ball = cast_sphere()
    im.paste(ball, (cx - CAST_RADIUS, cy - CAST_RADIUS), ball)

    cream, amber, mint = "#fff3db", "#ffc88d", "#a1f5d8"
    d = ImageDraw.Draw(im)
    if t < 9:
        title = ("A bola sobe", "ou fica parada?")
        footer = ("Siga a bola com o olhar.", "Repare no que acontece com a altura.")
    elif t < 17:
        title = ("Compare o centro", "com a marca.")
        footer = (
            "A bola fica na mesma altura da tela.",
            "Agora acompanhe só a sombra.",
        )
        for x0 in [62, 505]:
            for x in range(x0, x0 + 117, 15):
                d.line((x, cy, x + 8, cy), fill=mint, width=2)
        dot(d, cx, cy, 7, "#102d39")
        dot(d, cx, cy, 4, mint)
        d.text((627, cy), "•", font=font(25, "Sans-Bold"), fill=mint, anchor="mm")
    else:
        title = ("A sombra sugere", "outra altura.")
        footer = (
            "Seu cérebro usa a distância da sombra",
            "para estimar a altura da bola.",
        )
    label(im, 204, title[0], 56, cream, "Serif-Bold")
    label(im, 270, title[1], 54, amber, "Serif-Bold")
    label(im, 932, footer[0], 35, cream)
    label(im, 979, footer[1], 28, amber)
    if t >= 17:
        label(im, 1055, "MOVIMENTO APARENTE EM PROFUNDIDADE", 21, mint, "SansMono-Bold")
    return im


EPISODIOS["2026-12-28"] = (
    "A bola sobe ou fica parada? | movimento em profundidade pela sombra",
    moving_cast_shadow,
    [(2, 24, [9, 17])],
)


MUNKER_FISH = "#d5b581"
MUNKER_BOX = (59, 419, 637, 771)


@lru_cache(None)
def fish_tank_backdrop():
    y, x = np.mgrid[:H, :W]
    glow_amount = np.exp(-((x - 347) ** 2 + (y - 587) ** 2) / 220000)
    rgb = np.array([10, 16, 30]) + glow_amount[..., None] * [20, 39, 57]
    rgb += np.random.default_rng(442).normal(0, 0.65, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    d = ImageDraw.Draw(im)
    for px in range(19, W, 22):
        for py in range(25, H, 22):
            if not (61 < px < 637 and 120 < py < 1100):
                dot(d, px, py, 0.6, "#3c5771")
    d.rounded_rectangle(
        (45, 403, 650, 789), 21, fill="#0e172c", outline="#68b8be", width=2
    )
    return im


@lru_cache(None)
def separated_fish(swap=False, neutral=False):
    """Use one fill for both silhouettes and vary the stripes drawn on top."""
    x0, y0, x1, y1 = MUNKER_BOX
    panel = Image.new("RGB", (x1 - x0, y1 - y0), "#212941")
    draw = ImageDraw.Draw(panel)
    colors = ("#ee78e1", "#4de3de")
    stripe_height = 8
    if not neutral:
        for y in range(0, panel.height, stripe_height):
            ink = colors[(y // stripe_height) % 2]
            draw.rectangle((0, y, panel.width - 1, y + stripe_height - 1), fill=ink)
    for j, left in enumerate((29, 320)):
        cy = 178
        draw.polygon(
            [(left + 57, cy), (left, cy - 57), (left + 10, cy), (left, cy + 57)],
            fill=MUNKER_FISH,
        )
        draw.polygon(
            [(left + 91, cy - 45), (left + 137, cy - 95), (left + 155, cy - 41)],
            fill=MUNKER_FISH,
        )
        draw.ellipse((left + 29, cy - 67, left + 224, cy + 67), fill=MUNKER_FISH)
        if not neutral:
            # Foreground strips alternate between the two identical fish.
            phase = (j + int(swap)) % 2
            for y in range(phase * stripe_height, panel.height, 2 * stripe_height):
                draw.rectangle(
                    (left, y, left + 224, y + stripe_height - 1), fill=colors[phase]
                )
        dot(draw, left + 181, cy - 9, 7, "#212941")
        dot(draw, left + 183, cy - 11, 2, "#fff2e3")
    return panel


def munker_fish(t):
    im = fish_tank_backdrop().copy()
    d = ImageDraw.Draw(im)
    if t < 9:
        panel = separated_fish()
    elif t < 14:
        panel = Image.blend(separated_fish(), separated_fish(neutral=True), ease(t - 9))
    else:
        panel = Image.blend(
            separated_fish(neutral=True), separated_fish(swap=True), ease(t - 14)
        )
    im.paste(panel, MUNKER_BOX[:2])

    ink, soft, accent = "#f3faf9", "#c7d7e3", "#80e6dc"
    for idx, x in enumerate((204, 495)):
        d.rounded_rectangle(
            (x - 23, 806, x + 23, 846), 7, fill="#212941", outline="#6881a0"
        )
        label(im, 827, "AB"[idx], 25, ink, "SansMono-Bold", x=x)
    if t < 9:
        title = ("Os peixes têm", "a mesma cor?")
        footer = ("Compare o corpo de A e B.", "Depois, veja o que muda.")
    elif t < 14:
        title = ("Agora olhe", "sem as faixas.")
        footer = ("Os dois têm o mesmo tom.", "Observe quando as faixas voltarem.")
    elif t < 20:
        title = ("A cor parece", "ter trocado de lado?")
        footer = ("Compare os peixes de novo.", "Só as faixas mudaram de lugar.")
    else:
        title = ("As faixas mudam", "a cor que você vê.")
        footer = ("As cores ao redor influenciam", "como você vê cada peixe.")
    label(im, 213, title[0], 57, ink)
    label(im, 280, title[1], 52, accent)
    label(im, 923, footer[0], 35, ink)
    label(im, 970, footer[1], 29, soft)
    if t >= 20:
        label(im, 1051, "ILUSÃO DE MUNKER", 22, accent, "SansMono-Bold")
    return im


EPISODIOS["2026-12-29"] = (
    "Os peixes têm a mesma cor? | ilusão de Munker",
    munker_fish,
    [(0, 25, [9, 14, 20])],
)


AMES_FAR = (-1.64, 6.2)
AMES_NEAR = (0.96, 3.0)
AMES_FOCAL = 600


def ames_position(progress):
    """Move at constant physical height along the slanted back wall."""
    far_x, far_depth = AMES_FAR
    near_x, near_depth = AMES_NEAR
    world_x = far_x + (near_x - far_x) * progress
    depth = far_depth + (near_depth - far_depth) * progress
    projected_x = 348 + AMES_FOCAL * world_x / depth
    projected_height = AMES_FOCAL * 1.08 / depth
    return projected_x, projected_height


@lru_cache(None)
def ames_scenery():
    im = Image.new("RGB", (W, H), "#efe7d7")
    d = ImageDraw.Draw(im)
    dots = "#d8cbb4"
    for x in range(19, W, 25):
        for y in range(24, H, 25):
            if not (45 < x < 650 and 110 < y < 1110):
                dot(d, x, y, 0.9, dots)
    d.rounded_rectangle((38, 357, 661, 869), 29, fill="#c0ae95")
    d.rounded_rectangle((38, 346, 661, 853), 29, fill="#3a394b")
    # This rectangle is the camera projection of the slanted back wall.
    d.polygon([(61, 369), (638, 369), (574, 450), (120, 450)], fill="#d0e6da")
    d.polygon([(61, 369), (120, 450), (120, 743), (61, 831)], fill="#55796e")
    d.polygon([(638, 369), (574, 450), (574, 743), (638, 831)], fill="#9cb39c")
    d.polygon([(61, 831), (120, 743), (574, 743), (638, 831)], fill="#dfb78f")
    d.rectangle((120, 450, 574, 743), fill="#a6cebf")
    for i in range(1, 8):
        d.line((120 + 454 * i / 8, 744, 61 + 577 * i / 8, 830), "#b18766", 2)
    for r in (0.23, 0.55):
        y = 744 + 87 * r
        d.line((120 - 59 * r, y, 574 + 64 * r, y), "#b18766", 2)
    d.line((120, 737, 574, 737), "#56796e", 4)
    for x in (202, 494):
        d.rounded_rectangle((x - 54, 477, x + 54, 584), 10, fill="#547b75")
        d.rounded_rectangle((x - 47, 484, x + 47, 577), 6, fill="#264e54")
        d.ellipse((x - 20, 503, x + 18, 541), fill="#f3ca80")
        d.polygon(
            [
                (x - 45, 567),
                (x - 18, 536),
                (x + 7, 557),
                (x + 20, 547),
                (x + 45, 567),
                (x + 45, 575),
                (x - 45, 575),
            ],
            "#80aba3",
        )
    return im


@lru_cache(None)
def ames_astronaut(step):
    """A small original sprite reused at different projected distances."""
    im = Image.new("RGBA", (180, 244))
    d = ImageDraw.Draw(im)
    suit, dark, edge = "#faf2dd", "#254f59", "#7d8375"
    d.rounded_rectangle((25, 105, 65, 179), 10, fill="#ce694c", outline=dark, width=4)
    for x, direction in [(67, -1), (113, 1)]:
        dy = direction * step
        d.line((x, 166, x + 4 * direction, 222 + dy), fill=edge, width=27)
        d.rounded_rectangle((x - 16, 215 + dy, x + 21, 238 + dy), 6, fill=dark)
    d.rounded_rectangle((48, 98, 135, 180), 24, fill=suit, outline=edge, width=4)
    d.line((117, 119, 146, 159 - step), fill=edge, width=20)
    dot(d, 145, 160 - step, 9, "#f6e5be")
    d.rounded_rectangle((72, 128, 112, 148), 5, fill="#c95742")
    d.ellipse((46, 12, 140, 111), fill=suit, outline=edge, width=5)
    d.rounded_rectangle((64, 35, 131, 84), 16, fill=dark)
    d.line((73, 58, 92, 44, 111, 44), fill="#a2dfcb", width=5)
    d.line((80, 71, 104, 56), fill="#55928c", width=3)
    return im


def ames_overhead(im, progress):
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((38, 346, 661, 853), 29, fill="#20424c")
    label(im, 390, "VISTA DE CIMA", 23, "#f9db9c", "SansMono-Bold")
    far, near, cam = (139, 466), (563, 627), (348, 794)
    d.polygon([far, near, (607, 750), (85, 750)], fill="#487779")
    d.line((cam, far), fill="#a4c8b3", width=2)
    d.line((cam, near), fill="#a4c8b3", width=2)
    d.line((far, near), fill="#f6d093", width=7)
    label(im, 443, "MAIS LONGE", 22, "#fef4e1", x=146)
    label(im, 585, "MAIS PERTO", 22, "#fef4e1", x=547)
    x = far[0] + (near[0] - far[0]) * progress
    y = far[1] + (near[1] - far[1]) * progress
    dot(d, x, y, 13, "#f47a63")
    d.polygon([(337, 795), (359, 795), (348, 777)], "#f6d093")
    label(im, 822, "CÂMERA", 19, "#f9db9c", "SansMono-Bold")


def ames_room(t):
    im = ames_scenery().copy()
    phase = 2 * pi * (t + 1.45) / 13.0
    progress = (1 - cos(phase)) / 2
    if 15 <= t < 22:
        ames_overhead(im, progress)
    else:
        x, height = ames_position(progress)
        feet = 748
        d = ImageDraw.Draw(im)
        radius = height * 0.22
        d.ellipse((x - radius, feet - 8, x + radius, feet + 8), fill="#a88068")
        sprite = ames_astronaut(round(4 * sin(2 * pi * t / 0.72)))
        if sin(phase) < 0:
            sprite = sprite.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        size = (round(height * sprite.width / sprite.height), round(height))
        resized = sprite.resize(size, Image.Resampling.LANCZOS)
        im.paste(resized, (round(x - size[0] / 2), feet - size[1]), resized)

    ink, accent = "#293c42", "#9b4036"
    if t < 7:
        title = ("Em que lado ela", "parece maior?")
        detail = ("Acompanhe a astronauta.", "Observe o tamanho durante a caminhada.")
    elif t < 15:
        title = ("E no caminho", "de volta?")
        detail = (
            "Compare o tamanho nas duas pontas.",
            "Repare também no formato da sala.",
        )
    elif t < 22:
        title = ("O segredo está", "na sala.")
        detail = (
            "Um canto fica mais perto da câmera.",
            "De frente, a sala parece retangular.",
        )
    else:
        title = ("Mesma altura.", "Distâncias diferentes.")
        detail = ("Agora reveja a caminhada.", "SALA DE AMES • SIMULAÇÃO")
    label(im, 211, title[0], 54, ink, "Serif-Bold")
    label(im, 278, title[1], 54, accent, "Serif-Bold")
    label(im, 927, detail[0], 36, ink)
    label(im, 980, detail[1], 29, accent)
    return im


EPISODIOS["2026-12-30"] = (
    "Em que lado ela parece maior? | perspectiva da sala de Ames",
    ames_room,
    [(1, 28, [7, 15, 22])],
)


# Busca visual. A posição do alvo permanece fixa até a confirmação de cada rodada.
BOT_ROUNDS = (
    (0, 3.2, 4.8, 3, 5, "Ache o robô", "de um olho só!", "Um olho só"),
    (4.8, 8.8, 10.4, 4, 9, "Qual olha", "para a esquerda?", "Olhar para a esquerda"),
    (10.4, 16, 18, 5, 8, "Qual pisca", "um olho só?", "Quantos você acertou?"),
)
BOT_COLORS = (
    ("#141039", "#4430a5", "#56ffda", "#6c99ff", "#eefaff"),
    ("#180b2c", "#882f69", "#ffdf54", "#ff8749", "#fff4c7"),
    ("#041630", "#036273", "#ffacdd", "#5089ca", "#b8fff6"),
)


@lru_cache(None)
def bot_space(level):
    from PIL import ImageColor

    bg, light, pop, _, _ = BOT_COLORS[level]
    y, x = np.mgrid[0:H, 0:W]
    f = np.exp(-((x - 345) ** 2 / 134000 + (y - 605) ** 2 / 176000))
    lo, hi = (np.array(ImageColor.getrgb(c)) for c in (bg, light))
    a = lo + f[..., None] * (hi - lo)
    rng = np.random.default_rng(300 + level)
    im = Image.fromarray(np.uint8(np.clip(a + rng.normal(0, 1.3, (H, W, 1)), 0, 255)))
    d = ImageDraw.Draw(im, "RGBA")
    for _ in range(360):
        sx, sy = rng.integers(0, W), rng.integers(0, H)
        if 40 < sx < 650 and 85 < sy < 1050:
            continue
        r = float(rng.uniform(0.3, 2))
        dot(d, sx, sy, r, (212, 240, 255, int(rng.integers(30, 160))))
    for sx, sy, sz in [
        (51, 311, 9),
        (641, 167, 12),
        (610, 1026, 8),
        (108, 1074, 6),
        (683, 674, 9),
        (88, 106, 5),
    ]:
        d.polygon(
            [
                (sx, sy - sz * 2),
                (sx + 2, sy - 2),
                (sx + sz, sy),
                (sx + 2, sy + 2),
                (sx, sy + sz * 2),
                (sx - 2, sy + 2),
                (sx - sz, sy),
                (sx - 2, sy - 2),
            ],
            fill=pop,
        )
    # Planetary horizon and a thin rim of reflected light below the controls.
    for r in range(22, 0, -1):
        d.ellipse(
            (-425 - r, 1102 - r, 1390 + r, 2540 + r),
            fill=(*ImageColor.getrgb(light), 18),
        )
    d.ellipse((-425, 1102, 1390, 2540), fill=light, outline=pop, width=3)
    for q in range(8):
        d.arc(
            (-425, 1102 + q * 18, 1390, 2540),
            180,
            357,
            fill=(255, 255, 255, 24),
            width=3,
        )
    return im


@lru_cache(None)
def bot_shell(level):
    from PIL import ImageColor

    _, _, pop, edge, top = BOT_COLORS[level]
    im = Image.new("RGBA", (320, 292))
    d = ImageDraw.Draw(im)

    def box(x, y, w, h, r, c):
        d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=c)

    dark = "#111331"
    box(151, 27, 18, 52, 8, dark)
    box(155, 27, 7, 45, 3, edge)
    dot(d, 160, 25, 20, dark)
    dot(d, 160, 25, 15, pop)
    dot(d, 155, 19, 6, "#fffce9")
    for x in [6, 264]:
        box(x, 119, 49, 95, 23, dark)
        box(x + 6, 126, 37, 77, 17, edge)
        box(x + 10, 131, 28, 45, 14, top)
        box(x + 14, 136, 17, 12, 6, "#ffffff")
    box(31, 61, 258, 213, 78, dark)
    box(38, 68, 244, 195, 72, edge)
    c1, c2 = np.array(ImageColor.getrgb(top)), np.array(ImageColor.getrgb(edge))
    for k in range(41):
        c = tuple(np.uint8(c2 + (c1 - c2) * (k / 40) ** 0.58))
        box(38 + k // 3, 68, 244 - 2 * (k // 3), 189 - k, 72 - k // 2, c)
    d.arc((53, 75, 201, 185), 199, 270, fill="white", width=7)
    box(50, 99, 220, 137, 56, top)
    box(50, 95, 220, 132, 56, edge)
    box(53, 99, 214, 123, 52, dark)
    box(62, 107, 196, 103, 43, "#202046")
    box(66, 122, 188, 87, 38, "#10142c")
    d.arc((142, 164, 178, 190), 10, 170, fill=top, width=5)
    for x in (94, 226):
        box(x - 11, 184, 22, 7, 3, "#fb7796")
    return im


@lru_cache(maxsize=180)
def bot_face(level, odd, phase, size):
    im = bot_shell(level).copy()
    d = ImageDraw.Draw(im)
    color = BOT_COLORS[level][2]
    for j, x in enumerate([160] if level == 0 and odd else [113, 207]):
        if level == 1:
            dot(d, x, 148, 30, "#fdfaec")
            px = x + (-15 if odd else 15)
            dot(d, px, 148, 15, "#0e1226")
            dot(d, px - 4, 142, 4, "#ffffff")
        else:
            h = 29 if level == 2 and odd and j == 1 else 29 - phase * 3
            w = 28 if level == 0 and odd else 19
            d.rounded_rectangle((x - w, 148 - h, x + w, 148 + h), min(w, h), fill=color)
            if h > 12:
                dot(d, x - 6, 148 - h + 9, 6, "white")
    return im.resize((size, round(size * 292 / 320)), Image.Resampling.LANCZOS)


def bot_board(level, local):
    _, _, _, n, target, *_ = BOT_ROUNDS[level]
    for i in range(n * n):
        row, col = divmod(i, n)
        pitch = 585 / n
        x = round(341 + (col - (n - 1) / 2) * pitch)
        y = round(
            614
            + (row - (n - 1) / 2) * pitch * 0.94
            + 4 * sin(2 * pi * local / 1.6 + row * 0.8 + col * 0.6)
        )
        # Both eyes blink together except for the single target in round three.
        if level == 2:
            lag = (row * 2 + col * 3) % 5 * 0.13
            dist = abs((local - lag) % 1.6 - 0.65)
            phase = round(8 * ease((0.33 - dist) / 0.18))
        else:
            phase = 0
        yield i, x, y, phase, round(pitch * 0.94), i == target


def robot_quiz(t):
    level = next(i for i, r in enumerate(BOT_ROUNDS) if t < r[2])
    start, reveal, _, n, target, a, b, answer = BOT_ROUNDS[level]
    im = bot_space(level).copy()
    _, _, pop, _, _ = BOT_COLORS[level]
    d = ImageDraw.Draw(im)
    show = t >= reveal
    u = ease((t - reveal - 0.54) / 0.32)
    for _, x, y, phase, w, odd in bot_board(level, min(t, reveal) - start):
        if show:
            phase = 8 if level == 2 else 0
            if odd:
                x = round(x * (1 - u) + 341 * u)
                y = round(y * (1 - u) + 604 * u)
                w = round(w * (1 - u) + 369 * u)
                if u == 0:
                    r = w // 2 + 3
                    d.rounded_rectangle(
                        (x - r, y - r, x + r, y + r), 20, outline=pop, width=5
                    )
                if u == 1:
                    for k in range(16):
                        angle = 2 * pi * k / 16
                        r = 185 + 15 * sin(4 * t + k)
                        cx = 341 + r * cos(angle)
                        cy = 604 + r * sin(angle)
                        d.line(
                            (cx, cy, cx + 20 * cos(angle), cy + 20 * sin(angle)),
                            fill=pop,
                            width=5,
                        )
            elif u > 0:
                continue
        sprite = bot_face(level, odd, phase, w)
        if show and not odd:
            sprite = sprite.copy()
            sprite.putalpha(sprite.getchannel("A").point(lambda p: p * 0.33))
        im.paste(sprite, (x - w // 2, y - sprite.height // 2), sprite)
    for k in range(3):
        x = 246 + 70 * k
        d.rounded_rectangle(
            (x, 119, x + 53, 128), 4, fill=pop if k <= level else "#655984"
        )
    label(im, 211, a if not show else "Era este!", 61, x=341)
    label(
        im,
        282,
        b if not show else f"{target // n + 1}ª linha, {target % n + 1}ª coluna",
        54 if not show else 39,
        pop,
        x=341,
        maxw=591,
    )
    if not show:
        d.rounded_rectangle((87, 940, 595, 957), 8, fill="#080f2a")
        remaining = (reveal - t) / (reveal - start)
        d.rounded_rectangle(
            (87, 940, 87 + max(2, round(508 * remaining)), 957), 8, fill=pop
        )
        label(
            im,
            1009,
            f"FASE {level + 1}/3   •   {(reveal - t):.1f} s".replace(".", ","),
            32,
            x=341,
            style="SansMono-Bold",
        )
    else:
        label(im, 959, answer, 40, pop, x=341)
        if level == 2:
            label(im, 1018, "0, 1, 2 ou 3?", 37, x=341)
    return im


EPISODIOS["2026-12-31"] = (
    "Ache o robô diferente | busca visual em três rodadas",
    robot_quiz,
    [(1, 18, [3.2, 4.8, 8.8, 10.4, 16])],
)


# Duas fontes iluminam a parede por trás da câmera. A cor da sombra
# depende de qual fonte é bloqueada pelo disco, entre as lâmpadas e a parede.
LIGHT_WINDOW = (54, 353, 642, 743)
LIGHT_AMBER = "#ffbc63"
LIGHT_BLUE = "#70caff"


@lru_cache(maxsize=1)
def shadow_light_set():
    im = Image.new("RGB", (W, H), "#151723")
    d = ImageDraw.Draw(im)
    for x in range(28, W, 20):
        for y in range(25, H, 20):
            dot(d, x, y, 0.8, "#343648")
    d.rounded_rectangle((36, 325, 661, 769), 36, fill="#090c17")
    d.rounded_rectangle(
        (38, 319, 658, 762), 34, fill="#303149", outline="#6c6c87", width=2
    )
    d.rounded_rectangle((47, 345, 649, 751), 23, fill="#121322")
    d.rounded_rectangle(
        (55, 779, 642, 957), 20, fill="#1a1b2e", outline="#45465e", width=2
    )
    for x in (73, 623):
        dot(d, x, 336, 3, "#9ea2ba")
    return im


@lru_cache(maxsize=1)
def light_field():
    x0, y0, x1, y1 = LIGHT_WINDOW
    width, height = x1 - x0, y1 - y0
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    vignette = 0.96 - 0.26 * (((x - 294) / 294) ** 2 + ((y - 193) / 205) ** 2)
    grain = np.random.default_rng(111).normal(0, 0.004, x.shape)
    clip = Image.new("L", (width, height))
    ImageDraw.Draw(clip).rounded_rectangle((0, 0, width - 1, height - 1), 17, fill=255)
    return x, y, np.clip(vignette + grain, 0.42, 0.98), clip


@lru_cache(maxsize=100)
def two_shadow_wall(shift, amber_power):
    x, y, paper, _ = light_field()
    # Negative space in each beam. The left lamp projects its shadow to the right.
    blocked = []
    for center in (375 + shift, 213 + shift):
        distance = np.hypot((x - center) / 126, (y - 208) / 124)
        blocked.append(np.clip((1.035 - distance) / 0.085, 0, 1))
    amber_beam = (1 - blocked[0]) * (amber_power / 100)
    blue_beam = 1 - blocked[1]
    energy = np.array([0.008, 0.009, 0.015]) + paper[:, :, None] * (
        amber_beam[:, :, None] * np.array([0.91, 0.48, 0.015])
        + blue_beam[:, :, None] * np.array([0.02, 0.44, 0.94])
    )
    # Light adds in linear RGB. Encode the result for an sRGB display.
    pixels = np.round((1.055 * np.clip(energy, 0, 1) ** (1 / 2.4) - 0.055) * 255)
    return Image.fromarray(np.uint8(np.clip(pixels, 0, 255)))


def light_switch(im, x, color, name, active=True):
    d = ImageDraw.Draw(im)
    panel, border = ("#343248", color) if active else ("#242437", "#5a5b75")
    d.rounded_rectangle(
        (x - 122, 826, x + 122, 922), 13, fill=panel, outline=border, width=2
    )
    position = x - 89
    d.rounded_rectangle((position - 13, 844, position + 13, 902), 13, fill="#131420")
    dot(d, position, 859 if active else 886, 9, border)
    label(im, 858, name, 27, color if active else "#bac0d2", x=x + 15)
    label(
        im,
        891,
        "LIGADA" if active else "DESLIGADA",
        16,
        "#f0eef7",
        "SansMono-Bold",
        x=x + 15,
    )


def light_path(im, both_blocked):
    d = ImageDraw.Draw(im)
    d.line([(145, 801), (553, 801)], fill="#8189a8", width=4)
    if both_blocked:
        d.line([(518, 919), (369, 861)], fill=LIGHT_BLUE, width=5)
        for y in range(823, 858, 10):
            x = 348 - (860 - y) * 1.83
            d.line([(x, y), (x - 6, y - 3)], fill="#535c74", width=3)
    else:
        d.line([(518, 919), (454, 801)], fill=LIGHT_BLUE, width=5)
        d.polygon([(450, 801), (450, 819), (466, 808)], fill=LIGHT_BLUE)
    origin = (179, 919)
    stop = (330, 860)
    d.line([origin, stop], fill=LIGHT_AMBER, width=5)
    for y in range(823, 858, 10):
        x = 348 + (860 - y) * 1.83
        d.line([(x, y), (x + 6, y - 3)], fill="#655d6b", width=3)
    d.rounded_rectangle(
        (317, 847, 379, 873), 13, fill="#eae6f3", outline="#121322", width=3
    )
    dot(d, *origin, 14, LIGHT_AMBER)
    dot(d, 518, 919, 14, LIGHT_BLUE)
    label(im, 943, "VISTA DE CIMA", 15, "#bfbed0", "SansMono-Bold")


def colored_shadows(t):
    im = shadow_light_set().copy()
    d = ImageDraw.Draw(im)
    # One slow transition per switch, with no periodic screen flashing.
    amber_power = round(100 * (1 - ease((t - 5.6) / 0.62) + ease((t - 9.25) / 0.62)))
    shift = round(15 * sin(1.23 * min(t, 5.6)) * (1 - ease((t - 4.4) / 1.2)))
    im.paste(two_shadow_wall(shift, amber_power), LIGHT_WINDOW[:2], light_field()[3])

    if t < 5.6:
        first, second = "Na sombra azul,", "qual luz foi bloqueada?"
        detail, last = "Laranja ou azul?", "Escolha antes de apagar uma luz."
    elif t < 9.25:
        first, second = "Apague a laranja.", "Repare na parede."
        detail, last = "A parede fica azul.", "A luz azul continua ligada."
    elif t < 13.7:
        first, second = "Agora veja", "o caminho da luz."
        detail, last = "O disco bloqueia a laranja.", "Só a azul chega a essa parte."
    else:
        first, second = "E na região escura", "entre as duas?"
        detail, last = "Ali o disco bloqueia as duas.", "A região escurece."
    title_color = "#f4f4fc"
    label(im, 179, first, 53, title_color)
    label(im, 247, second, 55, LIGHT_BLUE)
    label(im, 1002, detail, 34, title_color)
    label(im, 1053, last, 27, "#c0c5da")
    label(im, 1129, "SIMULAÇÃO DE ÓPTICA", 17, "#a6acc8", "SansMono-Bold")
    if 9.25 <= t:
        light_path(im, both_blocked=t >= 13.7)
    else:
        light_switch(im, 207, LIGHT_AMBER, "LARANJA", amber_power > 50)
        light_switch(im, 490, LIGHT_BLUE, "AZUL")

    # The pointer lands inside the blue-only region, then in the overlap.
    target_x = (430 + shift) if t < 13.7 else 348
    if t < 5.6 or 9.87 <= t:
        target_bottom = 610 if t >= 13.7 else 649
        d.line([(target_x, 707), (target_x, target_bottom)], fill="#192637", width=5)
        d.polygon(
            [
                (target_x, target_bottom - 11),
                (target_x - 10, target_bottom + 5),
                (target_x + 10, target_bottom + 5),
            ],
            fill="#192637",
        )
        if t >= 13.7:
            dot(d, target_x, 557, 9, "#e8edf8")
    d.rounded_rectangle((72, 307, 625, 313), 3, fill="#36384c")
    if t > 0.08:
        d.rounded_rectangle(
            (72, 307, 72 + round(553 * t / 18), 313), 3, fill=LIGHT_BLUE
        )
    return im


EPISODIOS["2027-01-01"] = (
    "Qual luz foi bloqueada? | sombras coloridas por mistura aditiva",
    colored_shadows,
    [(1, 18, [5.6, 9.25, 13.7])],
)


# Oito pás iguais criam uma simetria de 45°. A câmera de 10 fps captura
# um avanço de 39° por quadro, visualmente equivalente a um recuo de 6°.
TURBINE_RATE = 390
TURBINE_ACCENT = "#fbda79"
TURBINE_TRACE = "#9affca"


@lru_cache(maxsize=1)
def turbine_console():
    y, x = np.mgrid[:H, :W]
    light = np.exp(-((x - 340) ** 2 / 148000 + (y - 620) ** 2 / 240000))
    rgb = np.array([12, 22, 23]) + light[:, :, None] * [15, 41, 38]
    noise = np.random.default_rng(27).normal(0, 0.7, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(rgb + noise, 0, 255)))
    d = ImageDraw.Draw(im)
    for y0 in range(317, 925, 30):
        for x0 in (48, 66, 630, 648):
            dot(d, x0, y0, 1.4, "#3f6861")
    for x0, direction in ((48, 1), (648, -1)):
        for y0 in (313, 920):
            h = 17 if y0 == 313 else -17
            d.line([(x0, y0 + h), (x0, y0), (x0 + direction * 26, y0)], "#64867a", 2)
    d.rounded_rectangle(
        (54, 950, 642, 1068), 16, fill="#132827", outline="#476e64", width=2
    )
    return im


@lru_cache(maxsize=8)
def turbine_housing(radius):
    side = 2 * radius + 5
    center = radius + 2
    im = Image.new("RGBA", (side, side))
    d = ImageDraw.Draw(im)
    colors = (
        (1.0, "#0a1a18"),
        (0.97, "#90ada0"),
        (0.95, "#536f63"),
        (0.93, "#354e47"),
        (0.86, "#638374"),
        (0.83, "#111c20"),
    )
    for proportion, color in colors:
        dot(d, center, center, radius * proportion, color)
    for index in range(32):
        theta = 2 * pi * index / 32
        ux, uy = cos(theta), sin(theta)
        d.line(
            [
                (center + radius * 0.884 * ux, center + radius * 0.884 * uy),
                (center + radius * 0.917 * ux, center + radius * 0.917 * uy),
            ],
            "#a0b4a1" if index % 4 == 0 else "#648579",
            max(1, radius // 92),
        )
    for direction in range(0, 360, 90):
        direction *= pi / 180
        x = center + 0.95 * radius * cos(direction)
        y = center + 0.95 * radius * sin(direction)
        dot(d, x, y, radius * 0.026, "#122925")
        d.line((x - radius * 0.011, y, x + radius * 0.011, y), "#ccd8bf", 1)
    return im


def turbine_angle(t, capture_rate):
    sample = int(t * capture_rate + 1e-7) / capture_rate
    return TURBINE_RATE * sample


def draw_turbine(im, x, y, radius, angle, mark=False):
    shell = turbine_housing(radius)
    im.paste(shell, (x - shell.width // 2, y - shell.height // 2), shell)
    d = ImageDraw.Draw(im)
    # As pás têm curvatura e os mesmos detalhes, de modo que a simetria
    # permanece exata até aparecer o marcador que identifica uma delas.
    for index in range(8):
        base = (angle + index * 45 - 90) * pi / 180

        def point(distance, sweep, base=base):
            theta = base + sweep * pi / 180
            return x + radius * distance * cos(theta), y + radius * distance * sin(
                theta
            )

        blade = [
            (0.12, -11),
            (0.36, -11),
            (0.66, -18),
            (0.79, -20),
            (0.81, -7),
            (0.73, 1),
            (0.46, 8),
            (0.21, 11),
        ]
        d.polygon([point(*p) for p in blade], fill="#c99243")
        d.polygon(
            [point(*p) for p in blade[:5]] + [point(0.43, -3), point(0.2, 3)],
            fill="#e5b15f",
        )
        d.line(
            [point(0.22, -9), point(0.56, -14), point(0.77, -17)],
            "#ffe4ab",
            max(1, radius // 85),
        )
        d.line([point(0.46, 8), point(0.72, 1)], "#89552b", max(1, radius // 70))
        px, py = point(0.71, -10)
        dot(d, px, py, max(2, radius * 0.018), "#8b5a2f")
        if mark and index == 0:
            dot(d, px, py, radius * 0.065, "#195747")
            dot(d, px, py, radius * 0.044, TURBINE_TRACE)
            dot(d, px, py, radius * 0.017, "#ffffff")
    for factor, fill in (
        (0.194, "#161b1d"),
        (0.17, "#7a8f7d"),
        (0.135, "#536e64"),
        (0.11, "#394f48"),
    ):
        dot(d, x, y, factor * radius, fill)
    d.arc(
        (
            x - radius * 0.135,
            y - radius * 0.135,
            x + radius * 0.135,
            y + radius * 0.135,
        ),
        195,
        342,
        fill="#adbaaa",
        width=max(1, radius // 92),
    )


def camera_aliasing(t):
    im = turbine_console().copy()
    d = ImageDraw.Draw(im)
    mint = TURBINE_TRACE
    if t < 5.8:
        title = ("Pra que lado gira", "esta turbina?")
        detail = ("Horário ou anti-horário?", "Escolha pelo que você vê.")
        draw_turbine(im, 348, 617, 251, turbine_angle(t, 10))
        label(im, 907, "CÂMERA • 10 QUADROS/S", 24, "#b2d1c4", "SansMono-Bold")
    elif t < 11.4:
        title = ("Siga o ponto", "na ponta da pá.")
        detail = (
            "Ele avança no sentido horário.",
            "Veja os quadros em câmera lenta.",
        )
        # O segmento alterna lentamente pares de quadros consecutivos.
        phase = t - 5.8
        frame = int(phase / 0.7)
        draw_turbine(im, 348, 617, 251, 39 * frame, mark=True)
        label(im, 907, "AVANÇO REAL • 39° POR QUADRO", 23, "#b2d1c4", "SansMono-Bold")
    else:
        title = ("Mesma turbina,", "duas gravações.")
        detail = ("Com poucos quadros,", "uma pá parece ser a anterior.")
        draw_turbine(im, 192, 616, 138, turbine_angle(t, 30))
        draw_turbine(im, 504, 616, 138, turbine_angle(t, 10))
        label(im, 811, "30 QUADROS/S", 24, "#e4f0e1", "SansMono-Bold", x=192)
        label(im, 811, "10 QUADROS/S", 24, "#e4f0e1", "SansMono-Bold", x=504)
        label(im, 858, "Giro real ↻", 27, mint, x=192)
        label(im, 858, "Parece voltar ↺", 25, TURBINE_ACCENT, x=504)
    label(im, 173, title[0], 55, "#f4faf0")
    label(im, 242, title[1], 58, TURBINE_ACCENT)
    label(im, 985, detail[0], 32, "#f4faf0")
    label(im, 1032, detail[1], 27, "#c6e2d2")
    label(im, 1124, "SIMULAÇÃO • EFEITO ESTROBOSCÓPICO", 18, "#a7c6b5", "SansMono-Bold")
    d.rounded_rectangle((77, 293, 617, 299), 3, fill="#3d5d58")
    length = round(540 * t / 18)
    if length > 6:
        d.rounded_rectangle((77, 293, 77 + length, 299), 3, fill=mint)
    return im


EPISODIOS["2027-01-02"] = (
    "Pra que lado gira esta turbina? | o efeito roda de carroça",
    camera_aliasing,
    [(0, 18, [5.8, 11.4])],
)


# Modelo de duas partículas deslizando sem atrito. O raio da cicloide é 1 m
# e ambos os trajetos têm a mesma origem e o mesmo destino (π, 2), com y para baixo.
SLIDE_GRAVITY = 9.81
SLIDE_STRAIGHT_END = (pi * pi + 4) ** 0.5 / SLIDE_GRAVITY**0.5
SLIDE_CURVED_END = pi / SLIDE_GRAVITY**0.5
SLIDE_SCALE = 119


def slide_position(seconds, curved):
    if curved:
        theta = min(pi, (SLIDE_GRAVITY**0.5) * seconds)
        return theta - sin(theta), 1 - cos(theta)
    fraction = min(1, (seconds / SLIDE_STRAIGHT_END) ** 2)
    return pi * fraction, 2 * fraction


def slide_screen(x, y, track_y):
    return 150 + SLIDE_SCALE * x, track_y + SLIDE_SCALE * y


@lru_cache(maxsize=1)
def two_slides_scene():
    y, x = np.mgrid[:H, :W]
    glow = np.exp(-((x - 348) ** 2 + (y - 618) ** 2) / 180000)
    values = np.array([231, 219, 201]) + glow[..., None] * [22, 25, 31]
    values += np.random.default_rng(313).normal(0, 0.8, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(values, 0, 255)))
    d = ImageDraw.Draw(im)
    for row, (top, color) in enumerate(((322, "#9d432e"), (617, "#584aba"))):
        d.rounded_rectangle((50, top + 6, 645, top + 290), 22, fill="#cfc3ad")
        d.rounded_rectangle(
            (48, top, 647, top + 284), 21, fill="#fffaf0", outline="#c4b894", width=2
        )
        track_y = top + 24
        start = slide_screen(0, 0, track_y)
        arrived = slide_screen(pi, 2, track_y)
        for j in range(5):
            yy = round(track_y + j * SLIDE_SCALE / 2)
            d.line((103, yy, 593, yy), fill="#e8ddc7", width=2)
        for j in range(6):
            xx = round(150 + j * pi * SLIDE_SCALE / 5)
            d.line(
                (xx, track_y, xx, track_y + 2 * SLIDE_SCALE), fill="#efe4cf", width=2
            )
        points = []
        for i in range(121):
            q = pi * i / 120
            dx, dy = (q - sin(q), 1 - cos(q)) if row else (q, 2 * i / 120)
            points.append(slide_screen(dx, dy, track_y))
        d.line(points, fill="#e1d8c7", width=18, joint="curve")
        d.line(points, fill=color, width=6, joint="curve")
        d.ellipse(
            (start[0] - 20, start[1] - 18, start[0] + 20, start[1] + 20),
            outline=color,
            width=2,
        )
        for flag_row in range(4):
            for col in range(2):
                fy = arrived[1] - 22 + flag_row * 11
                fx = arrived[0] + 3 + col * 11
                d.rectangle(
                    (fx, fy, fx + 10, fy + 10),
                    fill="#2c2734" if (flag_row + col) % 2 else "#fffaf2",
                )
        label(
            im, top + 46, "CURVA" if row else "RETA", 26, color, "SansMono-Bold", x=536
        )
    return im


@lru_cache(maxsize=2)
def slide_marbles(curved):
    r = 20
    y, x = np.mgrid[-r : r + 1, -r : r + 1] / r
    alpha = np.clip((1 - np.hypot(x, y)) * r, 0, 1)
    z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
    shade = np.clip(-0.46 * x - 0.51 * y + 0.81 * z, 0, 1)
    shine = np.exp(-((x + 0.32) ** 2 + (y + 0.38) ** 2) / 0.15)
    base, brightness = (
        ([42, 27, 103], [95, 112, 138]) if curved else ([101, 32, 13], [155, 102, 55])
    )
    rgb = (
        np.array(base) + shade[..., None] * brightness + shine[..., None] * [58, 53, 44]
    )
    return Image.fromarray(np.uint8(np.dstack([np.clip(rgb, 0, 255), alpha * 255])))


def slide_race(t):
    im = two_slides_scene().copy()
    d = ImageDraw.Draw(im)
    ink, violet = "#2b273f", "#5746a7"
    if t < 7.8:
        seconds = max(0, (t - 0.45) / 4.5)
    elif t < 14.2:
        seconds = max(0, (t - 8) / 4.8)
    else:
        seconds = SLIDE_STRAIGHT_END

    for row, (top, curved, end) in enumerate(
        ((322, False, SLIDE_STRAIGHT_END), (617, True, SLIDE_CURVED_END))
    ):
        x, y = slide_screen(*slide_position(seconds, curved), top + 24)
        ball = slide_marbles(curved)
        ix, iy = round(x), round(y)
        d.ellipse((ix - 19, iy + 12, ix + 20, iy + 22), fill="#dfd2bd")
        im.paste(ball, (ix - 20, iy - 20), ball)
        timer = min(end, seconds)
        stamp = f"{timer:.2f}".replace(".", ",") + " s"
        active_ink = "#9d432e" if not row else violet
        if seconds >= end and curved:
            d.rounded_rectangle((458, top + 69, 614, top + 110), 11, fill="#ded4ff")
        label(im, top + 91, stamp, 24, active_ink, "SansMono-Bold", x=536)

    if t < 0.45 + 4.5 * SLIDE_CURVED_END:
        title = ("Qual bolinha", "chega primeiro?")
        detail = ("Reta ou curva?", "As duas partem juntas, da mesma altura.")
    elif t < 7.8:
        title = ("A curva chegou", "primeiro!")
        detail = ("Olhe os dois tempos.", "O cronômetro para na chegada.")
    elif t < 14.2:
        title = ("Agora repare", "no começo.")
        detail = (
            "A curva começa mais íngreme.",
            "A bolinha ganha velocidade mais cedo.",
        )
    else:
        title = ("A curva é mais longa.", "Chega antes.")
        detail = ("É a curva de descida mais rápida.", "O nome dela é cicloide.")

    label(im, 171, title[0], 55, ink)
    label(im, 243, title[1], 63, violet)
    label(im, 967, detail[0], 36, ink)
    label(im, 1021, detail[1], 28, "#514161")
    label(im, 1104, "SIMULAÇÃO • SEM ATRITO", 18, "#594c5b", "SansMono-Bold")
    return im


EPISODIOS["2027-01-03"] = (
    "Qual bolinha chega primeiro? | braquistócrona e cicloide",
    slide_race,
    [(1, 18, [4.97, 7.8, 14.2])],
)


REFRACTION_CENTER = 347
REFRACTION_WATER = 574
REFRACTION_INK = "#172d40"


def paint_arrow(d, cx, cy, color):
    points = ((-74, -14), (28, -14), (28, -31), (76, 0), (28, 31), (28, 14), (-74, 14))
    d.polygon([(cx + x, cy + y) for x, y in points], fill=color)


@lru_cache(maxsize=1)
def arrow_experiment_scene():
    y, x = np.mgrid[:H, :W]
    aura = np.exp(-((x - 190) ** 2 + (y - 575) ** 2) / 330000)
    values = np.array([22, 38, 52]) + aura[..., None] * np.array([46, 59, 64])
    table = y >= 803
    shade = np.clip((y - 803) / 430, 0, 1)
    wood = np.array([181, 125, 75]) + shade[..., None] * np.array([-98, -72, -38])
    values = np.where(table[..., None], wood, values)
    values += np.random.default_rng(329).normal(0, 0.8, (H, W, 1))
    im = Image.fromarray(np.uint8(np.clip(values, 0, 255)))
    d = ImageDraw.Draw(im)
    for pane in ((-35, 304, 180, 806), (541, 305, 751, 806)):
        d.rounded_rectangle(pane, 22, outline="#526b78", width=3)
    d.line((0, 803, 720, 803), fill="#f1c68b", width=3)

    shadow = Image.new("RGBA", im.size)
    sd = ImageDraw.Draw(shadow)
    sd.ellipse((142, 781, 595, 870), fill=(12, 18, 30, 160))
    sd.rounded_rectangle((166, 345, 534, 822), 14, fill=(4, 10, 19, 175))
    im = Image.alpha_composite(
        im.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(19))
    ).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((168, 345, 526, 798), 13, fill="#cfb796")
    d.rounded_rectangle(
        (168, 337, 523, 791), 13, fill="#fff2d4", outline="#fef9ef", width=2
    )
    for py in range(373, 780, 21):
        d.line((185, py, 506, py), fill="#f2e2c2", width=1)
    d.line((198, 357, 198, 769), fill="#e8c198", width=2)
    for cy in (461, 666):
        paint_arrow(d, REFRACTION_CENTER, cy, "#c45136")
    return im


@lru_cache(maxsize=1)
def glass_mesh():
    width, height = 328, 512
    y, x = np.mgrid[:height, :width]
    silhouette = Image.new("L", (width, height))
    d = ImageDraw.Draw(silhouette)
    d.rounded_rectangle((0, 25, width - 1, height - 1), 54, fill=255)
    d.ellipse((0, 0, width - 1, 59), 255)
    return y, x, np.asarray(silhouette) / 255


def refraction_glass(im, center, t):
    y, x, alpha = glass_mesh()
    left, top = round(center) - 164, 336
    px = left + x
    py = top + y
    mid = x - 164
    side = np.clip(np.abs(mid) / 164, 0, 1)
    # An upright cylinder converges rays sideways. This is an illustrative
    # image-plane mapping for a card placed beyond that horizontal focus.
    waterline = REFRACTION_WATER - top + 2 * sin(1.7 * t)
    water = np.clip((y - waterline) / 3, 0, 1)
    mapped = center + mid * (0.98 - 2.17 * water + 0.20 * water * side**2)
    sx = np.round(mapped).astype(int).clip(0, W - 1)
    ix = px.clip(0, W - 1)
    base = np.asarray(im, dtype=float)[py, ix]
    bent = np.asarray(im, dtype=float)[py, sx]
    refracted = np.where(alpha[..., None] > 0, bent, base)
    tinted = refracted * (
        1 - water[..., None] * np.array([0.19, 0.055, 0.035])
    ) + water[..., None] * [0, 6, 13]
    specular = (
        0.25 * np.exp(-(((mid + 137) / 10) ** 2))
        + 0.19 * np.exp(-(((mid - 138) / 13) ** 2))
        + 0.065 * np.exp(-(((mid + 108) / 17) ** 2))
    )
    tinted = tinted * (1 - specular[..., None]) + specular[..., None] * [193, 238, 247]
    rgb = tinted * alpha[..., None] + base * (1 - alpha[..., None])
    glass = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    gd = ImageDraw.Draw(glass, "RGBA")
    gd.arc((1, 0, 326, 61), 0, 360, fill=(225, 249, 250, 211), width=3)
    gd.arc((7, 7, 320, 60), 6, 172, fill=(219, 249, 245, 92), width=2)
    gy = round(waterline)
    gd.ellipse((8, gy - 14, 320, gy + 14), outline=(158, 237, 247, 149), width=2)
    gd.arc((13, gy - 12, 315, gy + 12), 4, 175, fill=(237, 253, 250, 181), width=3)
    for ax in (4, 323):
        gd.line((ax, 45, ax, 452), fill=(207, 243, 248, 110), width=2)
    gd.arc((3, 438, 325, 506), 0, 180, fill=(213, 247, 248, 162), width=4)
    gd.arc((10, 445, 319, 489), 0, 172, fill=(171, 221, 224, 159), width=3)
    gd.arc((10, 464, 318, 500), 12, 163, fill=(239, 244, 226, 93), width=2)
    im.paste(glass, (left, top))


def draw_refracted_rays(im):
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        (45, 339, 652, 854), 22, fill="#142b3c", outline="#42677c", width=2
    )
    label(im, 386, "VISTO DE CIMA", 22, "#bfdae0", "SansMono-Bold")
    label(im, 482, "PAPEL", 23, "#ffe7ba", "SansMono-Bold", x=110)
    label(im, 482, "COPO", 23, "#afe9fa", "SansMono-Bold", x=285)
    label(im, 482, "IMAGEM", 23, "#ffe7ba", "SansMono-Bold", x=563)
    d.ellipse((214, 536, 354, 706), fill="#1a475a", outline="#8bcbd8", width=3)
    d.line((90, 621, 606, 621), fill="#526d79", width=2)
    red = "#ffa34f"
    green = "#83eacf"
    # Ray paths bend at the cylinder and cross on the image side.
    d.line([(109, 572), (223, 577), (340, 596), (562, 676)], fill=red, width=5)
    d.line([(109, 676), (223, 665), (340, 646), (562, 572)], fill=green, width=5)
    for x in (109, 562):
        d.line((x, 563, x, 686), fill="#dce5d1", width=2)
    for x, y, color in (
        (109, 572, red),
        (109, 676, green),
        (562, 676, red),
        (562, 572, green),
    ):
        dot(d, x, y, 9, color)
    label(im, 779, "OS RAIOS SE CRUZAM", 27, "#badbdb", "SansMono-Bold")


def reversing_arrow(t):
    im = arrow_experiment_scene().copy()
    if 8.5 <= t < 14:
        draw_refracted_rays(im)
    else:
        shift = 560 * (ease((t - 4.6) / 1.65) - ease((t - 14) / 1.6))
        if REFRACTION_CENTER + shift - 164 < W:
            refraction_glass(im, REFRACTION_CENTER + shift, t)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle(
        (51, 906, 646, 1042), 23, fill="#12293a", outline="#b29271", width=2
    )
    if t < 4.6:
        title = ("A seta atrás do copo", "virou de verdade?")
        footer = ("Compare com a seta de cima.", "Que lado a de baixo aponta?")
    elif t < 8.5:
        title = ("Afaste o copo.", "Olhe o papel.")
        footer = ("As duas apontam pra direita.", "As setas no papel ficaram paradas.")
    elif t < 14:
        title = ("A luz muda", "de caminho.")
        footer = (
            "A água e o copo desviam a luz.",
            "À distância certa, a imagem inverte.",
        )
    else:
        title = ("Olhe de novo", "através da água.")
        footer = ("A inversão é de lado.", "O copo funciona como lente cilíndrica.")
    label(im, 175, title[0], 53, "#fff7e6")
    label(im, 246, title[1], 57, "#ffd09d")
    label(im, 947, footer[0], 32, "#fff7e6")
    label(im, 996, footer[1], 26, "#cce6ea")
    label(im, 1098, "SIMULAÇÃO DE REFRAÇÃO", 18, "#b8bcb9", "SansMono-Bold")
    return im


EPISODIOS["2027-01-04"] = (
    "A seta atrás do copo virou? | refração em lente cilíndrica",
    reversing_arrow,
    [(2, 18, [4.6, 8.5, 14])],
)
