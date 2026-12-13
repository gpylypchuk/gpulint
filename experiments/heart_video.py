"""Video de la demo del corazón (público no técnico) + portada, a partir de heart_demo/ (experiments/heart_demo.py).

Paneles sincronizados: "Programa correcto" (fp32 honesto) y "Programa con un número mal copiado" (bug ε0).
Superficie del corazón semitransparente en gris rosado; voltaje en la superficie: reposo pálido -> rojo -> amarillo.
Salida: figures/heart/corazon_demo.mp4 (1920×1080, 24 fps) y figures/heart/portada_arritmia.png.
Uso (WSL): python experiments/heart_video.py [--preview] [--solo-portada]
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw
import imageio_ffmpeg

from video_3d import font, wrap, text_center

pv.OFF_SCREEN = True
DATA = ROOT / "heart_demo"
OUT = ROOT / "figures" / "heart"
W, H, FPS = 1920, 1080, 24
DARK = (30, 30, 35)
PANEL_W, PANEL_H = 920, 680
PANEL_X = (30, 970)
PANEL_Y = 80
STRIP_Y = 880
CMAP = LinearSegmentedColormap.from_list(
    "voltaje", [(0.0, "#e9d7d7"), (0.25, "#e9b3a8"), (0.5, "#d4161c"), (0.75, "#f2641e"), (1.0, "#ffd84a")])
NOTA = ("Ventrículos idealizados, modelo Aliev–Panfilov. Demo visual; los veredictos cuantitativos de KernelCop "
        "son los del modelo 2D.")

# guion: (inicio_video_s, fin_video_s, t_sim_inicio, t_sim_fin)
SEGS = [(0.0, 4.0, 0.0, 0.0),        # corazones en reposo
        (4.0, 13.0, 0.0, 236.0),     # dos latidos normales
        (13.0, 18.0, 236.0, 330.0),  # latido prematuro
        (18.0, 23.0, 330.0, 560.0),
        (23.0, 35.0, 560.0, 1600.0),
        (35.0, 40.0, 1600.0, 1600.0)]
SUBS = [(0.0, 4.0, "Simulamos la actividad eléctrica de los ventrículos del corazón"),
        (4.0, 13.0, "Latidos normales: la onda nace en la punta y recorre el corazón"),
        (13.0, 18.0, "Un latido prematuro dispara una arritmia"),
        (18.0, 23.0, "La prueba que se usa hoy compara un solo instante y dice que los dos programas son iguales"),
        (23.0, 35.0, "Pero con el tiempo, el programa con el error se comporta distinto"),
        (35.0, 40.0, "KernelCop corre la simulación completa y detecta la diferencia")]
T_TOTAL = 40.0
DEG_PER_S = 6.0


def t_sim(s):
    for a, b, ta, tb in SEGS:
        if a <= s < b or (s >= b and (a, b, ta, tb) == SEGS[-1]):
            return ta + (tb - ta) * min(1.0, (s - a) / (b - a))
    return SEGS[-1][3]


class HeartPanel:
    def __init__(self, geo, run, size=(PANEL_W, PANEL_H)):
        faces = geo["faces"]
        self.mesh = pv.PolyData(geo["verts"].astype(np.float32), faces).smooth_taubin(n_iter=40, pass_band=0.05)
        self.surf_u, self.t, self.frac = run["surf_u"], run["t"], run["frac"]
        self.pl = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
        self.pl.set_background("white")
        self.pl.enable_depth_peeling(number_of_peels=6)
        self.mesh.point_data["u"] = self.surf_u[0].astype(np.float32) / 255
        self.actor = self.pl.add_mesh(self.mesh, scalars="u", cmap=CMAP, clim=(0, 1), show_scalar_bar=False,
                                      opacity=[0.45, 0.75, 1.0, 1.0, 1.0], smooth_shading=True, ambient=0.3,
                                      diffuse=0.75, specular=0.25, specular_power=15)
        b = self.mesh.bounds
        self.center = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        self.radius = 2.25 * max(b[1] - b[0], b[3] - b[2], b[5] - b[4])

    def index(self, ts):
        return int(min(len(self.t) - 1, round(ts / (self.t[1] - self.t[0]))))

    def render(self, ts, az_deg):
        i = self.index(ts)
        self.mesh.point_data["u"][:] = self.surf_u[i].astype(np.float32) / 255
        self.mesh.point_data.Modified() if hasattr(self.mesh.point_data, "Modified") else None
        self.mesh.Modified()
        a = math.radians(-60 + az_deg); el = math.radians(18)
        pos = self.center + self.radius * np.array([math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el)])
        self.pl.camera_position = [tuple(pos), tuple(self.center), (0, 0, 1)]
        self.pl.camera.view_angle = 30
        self.pl.render()
        return Image.fromarray(self.pl.screenshot(return_img=True)), float(self.frac[i])


def compose(s, left, right):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    ts, az = t_sim(s), DEG_PER_S * s
    for x0, panel, title in ((PANEL_X[0], left, "Programa correcto"),
                             (PANEL_X[1], right, "Programa con un número mal copiado")):
        text_center(d, x0 + PANEL_W / 2, 18, title, font(42, True), DARK)
        im, fr = panel.render(ts, az)
        img.paste(im, (x0, PANEL_Y))
        text_center(d, x0 + PANEL_W / 2, PANEL_Y + PANEL_H + 8, f"Actividad eléctrica: {100 * fr:.0f} %",
                    font(46, True), DARK)
    d.line([(60, STRIP_Y), (W - 60, STRIP_Y)], fill=(225, 225, 225), width=2)
    for a, b, sub in SUBS:
        if a <= s < b:
            f = font(50, True) if b == T_TOTAL else font(48)
            n = len(wrap(d, sub, f, 1760))
            y = STRIP_Y + (H - 40 - STRIP_Y - n * f.size * 1.25) / 2
            text_center(d, W / 2, y, sub, f, DARK, 1760)
    f = font(17)
    d.text((W - 20 - d.textlength(NOTA, font=f), H - 28), NOTA, font=f, fill=(150, 150, 150))
    return img


def load():
    geo = np.load(DATA / "geometria.npz")
    return geo, np.load(DATA / "correcto.npz"), np.load(DATA / "bug_eps0.npz")


def video(preview=False):
    geo, rc, rb = load()
    left, right = HeartPanel(geo, rc), HeartPanel(geo, rb)
    OUT.mkdir(parents=True, exist_ok=True)
    if preview:
        for s in (2.0, 7.0, 10.0, 15.0, 20.0, 30.0, 37.0):
            compose(s, left, right).save(OUT / f"_preview_{s:04.1f}.png")
        return
    path = OUT / "corazon_demo.mp4"
    w = imageio_ffmpeg.write_frames(str(path), (W, H), fps=FPS, codec="libx264", quality=None, macro_block_size=1,
                                    output_params=["-crf", "20", "-preset", "slow", "-movflags", "+faststart"])
    w.send(None)
    n = int(T_TOTAL * FPS)
    for k in range(n):
        w.send(np.asarray(compose(k / FPS, left, right)).tobytes())
        if k % 96 == 0:
            print(f"cuadro {k}/{n}", flush=True)
    w.close()
    print(path, path.stat().st_size / 2**20, "MiB", n / FPS, "s")


def portada(t_snap=700.0):
    geo = np.load(DATA / "geometria.npz")
    u = np.load(DATA / "correcto_u_t700.npy").astype(np.float32).reshape(-1)
    su = (np.clip(u[geo["surf_idx"]], 0, 1) * 255).round().astype(np.uint8)
    fake = dict(surf_u=su[None], t=np.array([0.0, 1.0]), frac=np.array([0.0]))
    p = HeartPanel(geo, fake, size=(3000, 3000))
    p.radius *= 1.1
    im, _ = p.render(0.0, 35.0)
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / "portada_arritmia.png")
    print("portada lista")


if __name__ == "__main__":
    if "--solo-portada" in sys.argv:
        portada()
    elif "--preview" in sys.argv:
        video(preview=True)
    else:
        video(); portada()
