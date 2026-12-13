"""python -m gpulint check <candidato> | search  [--dominio cardiaco|mc]

Ejemplos:
  python -m gpulint check todo-fp16
  python -m gpulint check bug:eps0 --velocidad
  python -m gpulint check camino-fp16 --dominio mc
  python -m gpulint search
  python -m gpulint search --dominio mc
Usa la GPU: correr de a un trabajo por vez (por ejemplo, con flock /tmp/gpu.lock).
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m gpulint", description="GPULint: control antidoping de kernels de simulación",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, hlp in (("check", "corre el ECT sobre un candidato y muestra el veredicto por invariante"),
                      ("search", "prueba las configuraciones de precisión (dt×1) y devuelve la más rápida que pasa")):
        s = sub.add_parser(name, help=hlp)
        if name == "check":
            s.add_argument("candidato", help="cardíaco: fp32, torch, u-fp16, v-fp16, todo-fp16, dt2, bug:eps0 o "
                                             "un nombre de config (u16-v32-c32-dt1...), ai:k01..ai:k10 y ai16:k01..ai16:k04 (kernels escritos por IA). mc: fp32, camino-fp16, "
                                             "acumulador-fp16, todo-fp16, bug:ito")
            s.add_argument("--velocidad", action="store_true", help="medir también el speedup (rápido, 3 rondas)")
        s.add_argument("--dominio", choices=("cardiaco", "mc", "md"), default="cardiaco",
                       help="md: fluido de Lennard-Jones (candidatos fp32, fp64, fp16, bug:eps; sin search)")
        s.add_argument("--a", type=float, default=0.10, help="régimen cardíaco (0.10 ruptura, 0.15 estable)")
        s.add_argument("--ruido", type=float, default=1e-3, help="ruido inicial en u del ensamble cardíaco")
        s.add_argument("--corridas", type=int, default=5, help="corridas del candidato (regla: falla si ≥ 2)")
    args = ap.parse_args(argv)
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # rutas results/ relativas al repo
    if args.dominio == "md":
        from . import md
        if args.cmd != "check":
            raise SystemExit("--dominio md solo tiene check")
        r = md.check(args.candidato, args.corridas)
    elif args.dominio == "mc":
        from . import mc
        r = mc.check(args.candidato, args.corridas, args.velocidad) if args.cmd == "check" else mc.search(args.corridas)
    else:
        from . import cardiac
        r = (cardiac.check(args.candidato, args.a, args.ruido, args.corridas, args.velocidad) if args.cmd == "check"
             else cardiac.search(args.a, args.ruido, args.corridas))
    if args.cmd == "check":
        return 0 if (r["gpulint"] and r["arbiter"]) else 1
    return 0 if r else 1


if __name__ == "__main__":
    sys.exit(main())
