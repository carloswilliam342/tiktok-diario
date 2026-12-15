"""Gera trilhas originais com um acento em cada revelação. Requer numpy e ffmpeg."""

import numpy as np
import subprocess
from math import pi

R = 44100


def trecho(estilo, edicao, duracao, revelacoes):
    rng = np.random.default_rng(edicao)
    bpm, base, escala, seq = [
        (120, 50, [0, 2, 3, 7, 10, 12, 15], [0, 3, -2, 0]),
        (150, 53, [0, 2, 4, 7, 9, 12, 16], [0, -5, -3, -5]),
        (105, 48, [0, 3, 5, 7, 10, 12, 14], [0, 5, 3, 7]),
    ][estilo]
    base += int(rng.integers(-2, 3))
    beat = 60 / bpm
    y = np.zeros(round(duracao * R))

    def hit(start, secs, key, s, amp):
        i = round(start * R)
        if i < 0 or i >= len(y):
            return
        t = np.arange(min(round(secs * R), len(y) - i)) / R
        p = 2 * pi * 440 * 2 ** ((key - 69) / 12) * t

        def noise():
            return rng.normal(size=len(t))

        if s == "bell":
            a = (
                np.sin(p + 1.45 * np.sin(2 * p) * np.exp(-10 * t))
                + 0.18 * np.sin(3 * p)
            ) * np.exp(-5 * t)
        if s == "mallet":
            a = (np.sin(p) + 0.26 * np.sin(2 * p) + 0.16 * np.sin(4 * p)) * np.exp(
                -9 * t
            )
        if s == "pad":
            a = (
                (np.sin(p) + np.sin(1.004 * p))
                * 0.5
                * (1 - np.exp(-6 * t))
                * np.exp(-1.1 * t)
            )
        if s == "bass":
            a = (np.sin(p) + 0.18 * np.sin(2 * p)) * np.exp(-4 * t)
        if s == "kick":
            a = np.sin(2 * pi * 53 * t + 13 * (1 - np.exp(-41 * t))) * np.exp(-15 * t)
        if s == "hat":
            a = np.diff(noise(), prepend=0) * np.exp(-52 * t)
        if s == "snare":
            a = (noise() + 0.45 * np.sin(p)) * np.exp(-26 * t)
        if s == "rise":
            a = np.sin(p * (1 + t)) * t**2 * 3
        y[i : i + len(t)] += (
            amp * a * np.minimum(1, t * 800) * np.minimum(1, (secs - t) * 50)
        )

    motif = rng.choice(escala, 8)
    for j in range(int(duracao / beat) + 1):
        t = j * beat
        root = base + seq[(j // 4) % 4]
        if j % 4 == 0:
            for k in [0, 4 if estilo == 1 else 3, 7, 14]:
                hit(t, beat * 4, root + k + 12, "pad", 0.105)
        if j % 2 == 0 or estilo == 1:
            hit(t, 0.33, 0, "kick", 0.48)
        if j % 2:
            hit(t, 0.16, 55, "snare", 0.11)
        hit(t + beat * 0.5, 0.15, 0, "hat", 0.05)
        hit(t + 0.03, beat * 0.88, root - 12, "bass", 0.34)
        if estilo == 1:
            hit(t + 0.75 * beat, 0.17, root, "bass", 0.23)
        if estilo == 2 and j % 4 == 3:
            continue
        for k in range([1, 2, 1][estilo]):
            note = base + 12 + motif[(j + k * 3) % 8]
            hit(
                t + beat * (k * 0.5 + 0.125),
                0.65,
                note,
                "mallet" if estilo == 1 else "bell",
                0.22,
            )
    time = np.arange(len(y)) / R
    for r in revelacoes:
        y *= np.interp(
            time, [r - 0.6, r - 0.16, r - 0.02, r + 0.32], [1, 0.07, 0.07, 1]
        )
        hit(r - 0.57, 0.43, 65, "rise", 0.19)
        for k, n in enumerate([0, 7, 12]):
            hit(r + 0.074 * k, 0.83, base + 24 + n, "bell", 0.245)
        hit(r, 0.34, 0, "kick", 0.48)
    y *= np.clip((duracao - time) * 3, 0, 1)
    return np.tanh(y * 1.85) * 0.82


ESTILOS = ("Ilusão", "Atenção", "Mistério")


def gerar_trilha(data, blocos, duracao_bloco, destino):
    """Compõe na ordem dos jogos e normaliza o conjunto antes de codificar em AAC."""
    partes = []
    for estilo, instante in blocos:
        indice = ESTILOS.index(estilo)
        if not 0.6 <= instante < duracao_bloco - 1:
            raise ValueError("Resposta fora do tempo do desafio")
        semente = [data.toordinal(), indice]
        partes.append(trecho(indice, semente, duracao_bloco, [instante]))
    audio = np.concatenate(partes).astype("<f4")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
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
        input=audio.tobytes(),
        check=True,
    )
    ordem = " / ".join(estilo for estilo, _ in blocos)
    return f"Trilha original dinâmica | {data.isoformat()} | {ordem}"
