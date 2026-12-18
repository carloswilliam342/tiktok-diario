"""Produz uma edição reproduzível de três desafios para a data informada."""
import argparse
import datetime as dt
import math
import random
import subprocess
import tempfile
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trilha_dinamica import gerar_trilha

INICIO_DINAMICA = dt.date(2026, 12, 16)
FPS = 30
DURATION = 63
W, H = 720, 1280
BG, PAPER = "#102337", "#f2efdF"
TEAL, ORANGE = "#7ce0c6", "#ff7959"
BLUE, DARK = "#285975", "#163145"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
INICIO_TRILHAS = dt.date(2026, 12, 10)
TRILHAS = (
    ("Monkeys Spinning Monkeys", "monkeys-spinning-monkeys.m4a"),
    ("Fluffing a Duck", "fluffing-a-duck.m4a"),
)

@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(FONT + ("-Bold" if bold else "") + ".ttf", size)

def text(draw, xy, message, size, color, bold=False, anchor="la"):
    draw.text(xy, message, fill=color, font=font(size, bold), anchor=anchor)

def circle(draw, x, y, r, color):
    draw.ellipse((x-r, y-r, x+r, y+r), fill=color)

def puzzle_grid(rng):
    gap = rng.choice([0, 90, 180, 270])
    exception = rng.randrange(16)
    alt = (gap + rng.choice([90, -90])) % 360
    def draw(d, t):
        for j in range(16):
            x, y = 177 + (j%4)*108, 480 + (j//4)*84
            a = alt if j == exception else gap
            d.arc((x-23,y-23,x+23,y+23), a+25, a+335, fill=BLUE, width=10)
            if j == exception and t >= 9:
                r = 33 + int(2*math.sin(t*4))
                d.ellipse((x-r,y-r,x+r,y+r), outline="#bb441f", width=3)
    return ("Qual abertura", "mudou de lado?"), draw, [
        (0,"Compare as quatro fileiras.","Só uma abertura aponta para outro lado."),
        (5,"Já encontrou?","Olhe para a borda de cada anel."),
        (9,"Aqui está a diferente.",f"Linha {exception//4+1}, coluna {exception%4+1}."),
        (15,"O que entregou a resposta?","A direção do corte quebra o padrão.")], "Atenção"

def puzzle_memory(rng):
    cells = list(range(6)); rng.shuffle(cells)
    target, distractor = cells[:2]
    def draw(d,t):
        for j in range(6):
            x,y=175+(j%3)*162,502+(j//3)*150
            d.rounded_rectangle((x-60,y-57,x+60,y+57),18,fill="#d9dfdb")
            if t < 4.5 or t >= 11:
                if j == target: circle(d,x,y,28,"#ae492c")
                elif j == distractor:d.polygon([(x,y-28),(x-28,y+24),(x+28,y+24)],fill=BLUE)
            else:text(d,(x,y),str(j+1),38,DARK,True,"mm")
            if j == target and t >= 11:
                d.rounded_rectangle((x-60,y-57,x+60,y+57),18,outline=BLUE,width=5)
    return ("Guarde o lugar", "do círculo."), draw, [
        (0,"Memorize a posição.","O círculo vai sumir em instantes."),
        (4.5,"Em qual casa ele estava?","Escolha um número de 1 a 6."),
        (11,f"Era a casa {target+1}.","Veja a posição que reapareceu."),
        (16,"Um jeito de memorizar","Guarde a linha e depois a coluna.")], "Mistério"

def puzzle_lines(rng):
    top = rng.randrange(2)
    delta = rng.choice([12,16,20,24])
    lengths = [256,256]; lengths[top]+=delta
    def draw(d,t):
        for j,y in enumerate([525,665]):
            x=193; end=x+lengths[j]; sign=1 if j==top else -1
            color=BLUE if t<10 else "#a6b6b6"
            for px,side in [(x,-1),(end,1)]:
                for dy in [-1,1]:
                    d.line((px,y,px+side*sign*34,y+dy*34),fill=color,width=5)
            d.line((x,y,end,y),fill=DARK,width=8)
            text(d,(108,y),"AB"[j],28,DARK,True,"mm")
        if t>=10:
            f=min(1,(t-10)/1.3)
            for j,y in enumerate([525,665]):
                x=193+lengths[j]
                d.line((x,y,x,y+(605-y)*f),fill="#bb441f",width=3)
            if f>=1:d.line((193+256,605,193+256+delta,605),fill="#bb441f",width=4)
    return ("Qual traço é", "mais comprido?"), draw, [
        (0,"Compare A com B.","Conte só o trecho horizontal."),
        (5,"A ou B?","As pontas inclinadas podem enganar."),
        (10,f"O traço {'AB'[top]} é maior.",f"As guias mostram a diferença de {delta} pixels."),
        (16,"Confira o início das linhas.","Os dois traços começam no mesmo ponto.")], "Ilusão"

def soundtrack(path,rng):
    rate=24000
    audio=np.zeros(rate*DURATION)
    def note(t,hz,gain,nsec):
        a=round(t*rate); n=min(round(rate*nsec),len(audio)-a)
        x=np.arange(n)/rate
        env=np.minimum(1,x/.009)*np.exp(-x/(nsec/5))*np.minimum(1,(nsec-x)/.018)
        audio[a:a+n]+=gain*env*(np.sin(2*np.pi*hz*x)+.15*np.sin(4*np.pi*hz*x))
    root=rng.choice([110,123.47,130.81,146.83])
    for beat in range(DURATION*2):
        note(beat/2,root*[1,1.25,1.5,1.125][(beat//4)%4],.16 if beat%2==0 else .07,.32)
    for start in [0,21,42]:
        for j in range(3):note(start+.14*j,root*[2,2.5,3][j],.12,.44)
    audio[-rate:]*=np.linspace(1,0,rate)
    with wave.open(str(path),"wb") as wav:
        wav.setparams((1,2,rate,0,"NONE",""))
        wav.writeframes((audio*32767).astype("<i2").tobytes())

def render(day,path):
    if day >= dt.date(2026, 12, 18):
        from ilusoes import EPISODIOS, renderizar
        if day.isoformat() not in EPISODIOS:
            raise SystemExit(f"A edição interativa de {day.isoformat()} ainda precisa ser produzida.")
        return renderizar(day, path)
    if day == dt.date(2026, 12, 16):
        from pendulos import renderizar
        return renderizar(path)
    rng=random.Random("laboratorio-visual-v1/"+day.isoformat())
    games=[puzzle_grid(rng),puzzle_memory(rng),puzzle_lines(rng)]
    rng.shuffle(games)
    with tempfile.TemporaryDirectory() as tmp:
        credito = None
        if day >= INICIO_DINAMICA:
            audio_path = Path(tmp) / "trilha.m4a"
            # A terceira etapa de cada jogo revela a resposta.
            blocos = [(estilo, passos[2][0]) for _, _, passos, estilo in games]
            comentario = gerar_trilha(day, blocos, DURATION / len(games), audio_path)
            audio_args = ["-c:a", "copy", "-metadata", "comment=" + comentario]
        elif day >= INICIO_TRILHAS:
            titulo, arquivo = TRILHAS[(day - INICIO_TRILHAS).days % len(TRILHAS)]
            audio_path = Path(__file__).resolve().parent / "trilhas" / arquivo
            credito = f"{titulo} — Kevin MacLeod"
            audio_args = ["-c:a", "copy", "-metadata", "comment=" + credito +
                          " (incompetech.com). Trecho editado. https://creativecommons.org/licenses/by/4.0/"]
        else:
            audio_path = Path(tmp) / "audio.wav"
            soundtrack(audio_path, rng)
            audio_args = ["-c:a", "aac", "-b:a", "96k"]
        cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}","-r",str(FPS),"-i","-","-i",str(audio_path),"-c:v","libx264","-threads","3","-preset","veryfast","-crf","19","-pix_fmt","yuv420p",*audio_args,"-movflags","+faststart",str(path)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for frame in range(FPS*DURATION):
                t=frame/FPS; index=int(t//21); local=t%21
                title, paint, steps, _=games[index]
                im=Image.new("RGB",(W,H),BG); d=ImageDraw.Draw(im)
                text(d,(55,119),"LABORATÓRIO VISUAL",22,TEAL,True)
                text(d,(55,205),title[0],54,PAPER,True)
                text(d,(55,272),title[1],54,PAPER,True)
                for j in range(3):
                    x=55+184*j
                    d.rounded_rectangle((x,355,x+171,362),3,fill="#33485a")
                    f=1 if j<index else (local/21 if j==index else 0)
                    if f > .02:
                        d.rectangle((x, 355, x + round(171 * f), 362), fill=TEAL)
                d.rounded_rectangle((54,401,625,803),23,fill=PAPER)
                paint(d,local)
                step=max(j for j,s in enumerate(steps) if s[0]<=local)
                _,lead,sub=steps[step]
                text(d,(55,850),f"DESAFIO {index+1} DE 3",20,TEAL,True)
                text(d,(55,899),lead,31,PAPER,True)
                text(d,(55,957),sub,25,PAPER)
                if index==2 and local>=17:text(d,(55,1030),"Quantas você acertou?",25,ORANGE,True)
                if credito and t >= DURATION - 5:
                    text(d, (55, 1067), credito, 19, PAPER)
                    text(d, (55, 1095), "Trecho editado · incompetech.com · CC BY 4.0", 17, TEAL)
                proc.stdin.write(im.tobytes())
            proc.stdin.close()
            if proc.wait():raise RuntimeError("FFmpeg não conseguiu gerar o MP4.")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=dt.date.fromisoformat)
    parser.add_argument("saida",type=Path)
    args=parser.parse_args()
    render(args.data,args.saida)
