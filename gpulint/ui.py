"""Salida de terminal con colores ANSI (se desactivan si no es TTY o si NO_COLOR está definido)."""
import os
import sys

_ON = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code):
    return lambda s: f"\033[{code}m{s}\033[0m" if _ON else str(s)


bold, dim, green, red, yellow, cyan = _c("1"), _c("2"), _c("32"), _c("31"), _c("33"), _c("36")


def ok(passed: bool, yes="PASA", no="FALLA"):
    return green(bold("✓ " + yes)) if passed else red(bold("✗ " + no))


def mark(passed: bool):
    return green("✓") if passed else red("✗")


def header(s):
    print("\n" + bold(cyan(s)))
    print(dim("─" * len(s)))


def table(rows, headers):
    import re
    strip = lambda s: re.sub(r"\033\[[0-9;]*m", "", str(s))
    w = [max(len(strip(h)), *(len(strip(r[i])) for r in rows)) for i, h in enumerate(headers)]
    fmt = lambda cells: "  ".join(str(c) + " " * (w[i] - len(strip(c))) for i, c in enumerate(cells))
    print(bold(fmt(headers)))
    for r in rows:
        print(fmt(r))
