"""Draw the logo: three degrading band heads (sharp edge on the red side, rotational
tail towards the violet), as in an N2 second positive sequence.

    python tools/make_logo.py        -> docs/logo.svg, docs/logo-wide.svg,
                                        diatomspec/data/icon.png, tools/icon.ico
"""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def spectrum(x):
    y = np.zeros_like(x)
    for head, h, tail in ((0.86, 1.00, 0.10), (0.58, 0.62, 0.085), (0.33, 0.34, 0.07)):
        d = x - head
        band = np.where(d < 0, np.exp(d / tail) * (1 - np.exp(d / 0.012)), 0.0)
        y += h * band / 0.85
    return y


def path(x0, y0, w, h, n=320):
    x = np.linspace(0, 1, n)
    y = spectrum(x)
    pts = [f"{x0 + w * a:.2f},{y0 - h * b:.2f}" for a, b in zip(x, y)]
    return "M" + " L".join(pts)


def icon_svg(size=256, stroke=7):
    s = size / 256
    line = path(30 * s, 196 * s, 196 * s, 140 * s)
    fill = line + f" L{226 * s:.2f},{196 * s:.2f} L{30 * s:.2f},{196 * s:.2f} Z"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0" stop-color="#6cb2ff"/>
      <stop offset="1" stop-color="#ff8a7a"/>
    </linearGradient>
    <linearGradient id="f" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#6cb2ff" stop-opacity="0.35"/>
      <stop offset="1" stop-color="#6cb2ff" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <rect x="{8 * s}" y="{8 * s}" width="{240 * s}" height="{240 * s}" rx="{44 * s}" fill="#1e1f22" stroke="#3a3c42" stroke-width="{3 * s}"/>
  <line x1="{30 * s}" y1="{196 * s}" x2="{226 * s}" y2="{196 * s}" stroke="#55585f" stroke-width="{3 * s}" stroke-linecap="round"/>
  <path d="{fill}" fill="url(#f)"/>
  <path d="{line}" fill="none" stroke="url(#g)" stroke-width="{stroke * s}" stroke-linejoin="round" stroke-linecap="round"/>
</svg>
'''


def wide_svg():
    inner = icon_svg(256).split("\n", 1)[1].rsplit("</svg>", 1)[0]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="760" height="200" viewBox="0 0 760 200">
  <g transform="translate(0,0) scale(0.78125)">
{inner}  </g>
  <text x="225" y="118" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif" font-size="76" font-weight="600" fill="#6cb2ff">diatom<tspan fill="#ff8a7a">spec</tspan></text>
  <text x="229" y="160" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif" font-size="24" fill="#85888f">diatomic molecular spectra</text>
</svg>
'''


def main():
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "logo.svg").write_text(icon_svg(), encoding="utf-8")
    (ROOT / "docs" / "logo-wide.svg").write_text(wide_svg(), encoding="utf-8")
    from PySide6 import QtCore, QtGui, QtSvg
    app = QtGui.QGuiApplication.instance() or QtGui.QGuiApplication([])
    def render(n):
        # small icons need a thicker line to stay visible
        renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(
            icon_svg(stroke=7 if n >= 48 else 12 if n >= 32 else 16).encode()))
        img = QtGui.QImage(n, n, QtGui.QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        renderer.render(p)
        p.end()
        return img
    render(256).save(str(ROOT / "diatomspec" / "data" / "icon.png"))
    # .ico with several sizes, written by hand (PNG-compressed entries)
    entries = []
    for n in (16, 24, 32, 48, 64, 128, 256):
        buf = QtCore.QBuffer()
        buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        render(n).save(buf, "PNG")
        entries.append((n, bytes(buf.data())))
    import struct
    head = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    table, data = b"", b""
    for n, png in entries:
        table += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    (ROOT / "tools" / "icon.ico").write_bytes(head + table + data)
    del app  # noqa


if __name__ == "__main__":
    main()
