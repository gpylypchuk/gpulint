"""Video 3D para el pitch (público no técnico) + PNG de portada, a partir de export_3d/ (ver experiments/sim3d_ect.py).

Paneles: "Programa correcto" (fp32 honesto, semilla 0) y "Programa con un número mal copiado" (bug ε0, semilla 0).
Superficie: contorno u = 0.5 de los cuadros uint8 64³ (cada 50 u.t., 0..3000). Contador: % de celdas con u > 0.5.
Salida: figures/3d/kernelcop_3d.mp4 (1920×1080, 24 fps, 25 s) y figures/3d/portada_programa_correcto.png
(estado final 192³ del programa correcto).
Uso (WSL): python experiments/video_3d.py [--solo-portada] [--preview]
"""
import math
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "export_3d"
OUT = ROOT / "figures" / "3d"
pv.OFF_SCREEN = True

W, H, FPS = 1920, 1080, 24
BLUE, ORANGE = "#257de0", "#f47230"
GREEN, RED, DARK, GRAY = (30, 140, 60), (205, 40, 40), (30, 30, 35), (120, 120, 120)
PANEL_W, PANEL_H = 900, 600
PANEL_X = (40, 980)
PANEL_Y = 95
STRIP_Y = 870  # franja de subtítulos: [STRIP_Y, H)

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_fonts = {}


def font(size, bold=False):
    k = (size, bold)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(FONT_B if bold else FONT, size)
    return _fonts[k]


def wrap(draw, text, f, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= max_w:
            cur = t
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return lines


def text_center(draw, cx, y, text, f, fill, max_w=None, spacing=1.25):
    lines = wrap(draw, text, f, max_w) if max_w else [text]
    lh = f.size * spacing
    for i, line in enumerate(lines):
        draw.text((cx - draw.textlength(line, font=f) / 2, y + i * lh), line, font=f, fill=fill)
    return len(lines) * lh


# ----------------------------------------------------------------------------- guion (segundos)
T_TITLE, T_PANELS, T_TEST, T_RUN, T_RUN_B, T_END, T_TOTAL = 0, 4, 8, 11, 14.5, 20, 25
SUBS = [
    (T_PANELS, T_TEST, "Dos versiones del mismo programa. A la derecha, un solo número está mal copiado."),
    (T_TEST, T_RUN, "La prueba que se usa hoy compara un solo instante… y dice que son iguales."),
    (T_RUN, T_RUN_B, "Pero si dejamos correr la simulación…"),
    (T_RUN_B, T_END, "…con el error, la actividad eléctrica se apaga."),
    (T_END, T_TOTAL, "KernelCop corre la simulación completa y detecta la diferencia."),
]
DEG_PER_S = 7.0  # giro de cámara durante la animación (lento)


def data_index(t, n):
    """Cuadro de datos para el instante t del video (cada cuadro de datos se repite ~3.5 cuadros de video)."""
    if t < T_RUN:
        return 0
    k = (t - T_RUN) / (T_END - T_RUN)
    return min(n - 1, int(k * n))


def azimuth(t):
    return DEG_PER_S * max(0.0, t - T_RUN)


# ----------------------------------------------------------------------------- render 3D
class Panel:
    def __init__(self, frames, color, size=(PANEL_W, PANEL_H)):
        self.frames, self.color = frames, color
        self.n = frames.shape[0]
        self.pl = pv.Plotter(off_screen=True, window_size=size, lighting="light_kit")
        self.pl.set_background("white")
        shape = frames.shape[1:]
        self.grid = pv.ImageData(dimensions=shape)
        self.pl.add_mesh(self.grid.outline(), color="#9a9a9a", line_width=1.5)
        self.center = np.array(self.grid.center)
        self.radius = 3.5 * max(shape)
        self.actor, self.cur = None, None
        self.activity = [(f > 127).mean() for f in frames]  # u8 ≥ 128 ⇔ u > 0.5

    def set_data(self, i):
        if i == self.cur:
            return
        self.cur = i
        if self.actor is not None:
            self.pl.remove_actor(self.actor); self.actor = None
        g = self.grid.copy()
        g.point_data["u"] = (self.frames[i].astype(np.float32) / 255.0).ravel(order="F")
        surf = g.contour([0.5], scalars="u")
        if surf.n_points:
            self.actor = self.pl.add_mesh(surf, color=self.color, smooth_shading=True, ambient=0.25,
                                          diffuse=0.75, specular=0.35, specular_power=20)

    def render(self, az_deg):
        a = math.radians(45 + az_deg)
        el = math.radians(28)
        pos = self.center + self.radius * np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
        self.pl.camera_position = [tuple(pos), tuple(self.center), (0, 0, 1)]
        self.pl.camera.view_angle = 30
        self.pl.render()  # sin esto, si la escena no cambió, screenshot devuelve la imagen anterior
        return Image.fromarray(self.pl.screenshot(return_img=True))


# ----------------------------------------------------------------------------- composición
def compose(t, left, right):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    if t < T_PANELS:  # cartel inicial
        a = min(1.0, t / 0.6)
        c = tuple(int(255 - a * (255 - x)) for x in DARK)
        c2 = tuple(int(255 - a * (255 - x)) for x in (70, 70, 80))
        h1 = text_center(d, W / 2, 370, "Simulamos la actividad eléctrica de un corazón en 3D", font(66, True), c, 1700)
        text_center(d, W / 2, 370 + h1 + 30, "Cada superficie de color es una onda eléctrica recorriendo el tejido.",
                    font(42), c2, 1700)
    else:
        i_l, i_r = data_index(t, left.n), data_index(t, right.n)
        left.set_data(i_l); right.set_data(i_r)
        az = azimuth(t)
        for x0, panel, title, idx in ((PANEL_X[0], left, "Programa correcto", i_l),
                                      (PANEL_X[1], right, "Programa con un número mal copiado", i_r)):
            text_center(d, x0 + PANEL_W / 2, 28, title, font(42, True), DARK)
            img.paste(panel.render(az), (x0, PANEL_Y))
            pct = 100 * panel.activity[idx]
            text_center(d, x0 + PANEL_W / 2, PANEL_Y + PANEL_H + 5, f"Actividad eléctrica: {pct:.0f} %",
                        font(46, True), DARK)
        # etiquetas bajo los paneles
        y_lab = PANEL_Y + PANEL_H + 72
        if T_TEST <= t < T_RUN:
            for x0 in PANEL_X:
                text_center(d, x0 + PANEL_W / 2, y_lab, "Prueba estándar: ✓ iguales", font(44), GRAY)
        if t >= T_END:
            text_center(d, PANEL_X[0] + PANEL_W / 2, y_lab, "KernelCop: ✓ correcto", font(46, True), GREEN)
            text_center(d, PANEL_X[1] + PANEL_W / 2, y_lab, "KernelCop: ✗ detectó el error", font(46, True), RED)
        # franja de subtítulos
        d.line([(60, STRIP_Y), (W - 60, STRIP_Y)], fill=(225, 225, 225), width=2)
        for a, b, s in SUBS:
            if a <= t < b:
                f = font(52, True) if a == T_END else font(50)
                lines = len(wrap(d, s, f, 1760))
                y = STRIP_Y + (H - 40 - STRIP_Y - lines * f.size * 1.25) / 2
                text_center(d, W / 2, y, s, f, DARK, 1760)
    d.text((W - 20 - d.textlength("Simulación exploratoria (modelo Aliev–Panfilov, grilla 192³)", font=font(18)), H - 30),
           "Simulación exploratoria (modelo Aliev–Panfilov, grilla 192³)", font=font(18), fill=(150, 150, 150))
    return img


def video(preview=False):
    L = np.load(DATA / "fp32_honesto.npz")["u"]
    R = np.load(DATA / "bug_eps0.npz")["u"]
    left, right = Panel(L, BLUE), Panel(R, ORANGE)
    n = int(T_TOTAL * FPS)
    if preview:
        for t in (2.0, 6.0, 9.5, 12.0, 16.0, 19.9, 23.0):
            compose(t, left, right).save(OUT / f"_preview_{t:04.1f}.png")
        return
    path = OUT / "kernelcop_3d.mp4"
    w = imageio_ffmpeg.write_frames(str(path), (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                                    output_params=["-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p",
                                                   "-movflags", "+faststart"])
    w.send(None)
    for k in range(n):
        w.send(np.asarray(compose(k / FPS, left, right)).tobytes())
        if k % 48 == 0:
            print(f"cuadro {k}/{n}", flush=True)
    w.close()
    print(path, path.stat().st_size / 2**20, "MiB", n / FPS, "s")


def portada():
    u = np.load(DATA / "fp32_honesto_final.npz")["u"]
    p = Panel(u[None] if u.dtype == np.uint8 else (np.clip(u, 0, 1) * 255).round().astype(np.uint8)[None],
              BLUE, size=(3000, 3000))
    p.radius = 3.6 * u.shape[0]
    p.set_data(0)
    p.render(0).save(OUT / "portada_programa_correcto.png")
    print("portada lista")


def gif_bucle(n=90, fps=15, size=720):
    """Estado final 192³ del programa correcto girando 360° (bucle perfecto): figures/3d/bucle_corazon_3d.gif y .mp4."""
    u = np.load(DATA / "fp32_honesto_final.npz")["u"]
    p = Panel((np.clip(u, 0, 1) * 255).round().astype(np.uint8)[None], BLUE, size=(2 * size, 2 * size))
    p.radius = 3.6 * u.shape[0]
    p.set_data(0)
    frames = [p.render(360.0 * k / n - 0.0).resize((size, size), Image.LANCZOS) for k in range(n)]
    pal = frames[0].quantize(colors=128, method=Image.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path = OUT / "bucle_corazon_3d.gif"
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    mp4 = OUT / "bucle_corazon_3d.mp4"
    w = imageio_ffmpeg.write_frames(str(mp4), (size, size), fps=fps, codec="libx264", quality=None, macro_block_size=1,
                                    output_params=["-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    w.send(None)
    for f in frames:
        w.send(np.asarray(f.convert("RGB")).tobytes())
    w.close()
    print(path, path.stat().st_size / 2**20, "MiB;", mp4, mp4.stat().st_size / 2**20, "MiB;", n / fps, "s")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--gif" in sys.argv:
        gif_bucle()
    elif "--solo-portada" in sys.argv:
        portada()
    elif "--preview" in sys.argv:
        video(preview=True)
    else:
        video(); portada()
