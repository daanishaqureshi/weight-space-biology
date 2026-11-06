# Shared kit for the weight paper's descriptive figures. Figures are drawn by hand in inch coordinates at exact print width, in Times.
# Fails a build on: type under 7 pt (acl-style floor measured from neurips_2025.sty, where \scriptsize is 7 pt and \footnotesize 9 pt), text outside the figure, two labels overlapping, a missing glyph.
import json, os, re, statistics as st, warnings, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Circle, Rectangle, Polygon
from matplotlib.path import Path
warnings.filterwarnings("error", message=".*Glyph.*missing.*")
warnings.filterwarnings("error", message=".*findfont.*")

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FIG = f"{H}/figures"; X = f"{os.path.dirname(H)}/experiments"  # paper/ holds the draft, experiments/ the results
WIDTH = 5.5
FLOOR = 7.0
INK = "#1F2933"; SUB = "#55606B"; RULE = "#C4CBD2"; TINT = "#F3F5F7"; PALE = "#E4E8EC"
BLUE = "#2B5FAE"; BLUET = "#E4ECF7"; BLUEM = "#94AED6"
AMB = "#C97A12"; AMBT = "#FBEFD9"
MARK = "#2E7D6B"  # marker lists, in every figure (roast 11-04: amber is the label constant only)
HOLLOW = "#7D8791"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman", "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "font.size": 8, "pdf.fonttype": 42, "text.color": INK})

class Fig:
    def __init__(s, name, h, w=WIDTH):
        s.name = name; s.w = w; s.h = h; s.f = plt.figure(figsize=(w, h)); s.a = s.f.add_axes([0, 0, 1, 1]); s.a.set_xlim(0, w); s.a.set_ylim(0, h); s.a.axis("off"); s.a.set_clip_on(False); s.vals = []
    def t(s, x, y, txt, size=7.5, c=INK, ha="left", va="center", bold=False, ital=False, ls=1.12, z=6):
        return s.a.text(x, y, txt, fontsize=size, color=c, ha=ha, va=va, fontweight="bold" if bold else "normal", style="italic" if ital else "normal", linespacing=ls, zorder=z)
    def panel(s, x, y, l): return s.t(x, y, l, size=9, bold=True, va="top")
    def card(s, x, y, w, h, fc=TINT, ec="none", lw=.5, r=.035, ls="-", z=1):
        # no web-card look: nearly square corners, a hairline in place of a grey fill
        r = .006
        if fc == TINT and ec == "none" and h > .2: fc, ec = "white", RULE
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=z); s.a.add_patch(p); return p
    def rect(s, x, y, w, h, fc=INK, ec="none", lw=0, z=3, a=None):
        p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, alpha=a); s.a.add_patch(p); return p
    def line(s, x, y, c=RULE, lw=.6, ls="-", z=2, cap="butt"):
        return s.a.plot(x, y, color=c, lw=lw, ls=ls, zorder=z, solid_capstyle=cap)[0]
    def dot(s, x, y, c=INK, r=.033, ec=None, lw=.8, z=5, hollow=False):
        p = Circle((x, y), r, fc="white" if hollow else c, ec=(ec or c), lw=lw if (hollow or ec) else 0, zorder=z); s.a.add_patch(p); return p
    def arrow(s, a, b, c=INK, lw=.8, ms=7, rad=None, ls="-", z=4):
        kw = {"connectionstyle": f"arc3,rad={rad}"} if rad else {}
        p = FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=z, linestyle=ls, **kw); s.a.add_patch(p); return p
    def curve(s, a, b, c=RULE, lw=.7, bend=.5, ls="-", z=2):
        dx = (b[0] - a[0]) * bend; p = PathPatch(Path([a, (a[0] + dx, a[1]), (b[0] - dx, b[1]), b], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]), fc="none", ec=c, lw=lw, linestyle=ls, zorder=z); s.a.add_patch(p); return p
    def poly(s, pts, fc=INK, ec="none", lw=0, z=4):
        p = Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z); s.a.add_patch(p); return p
    def axis(s, x0, x1, y, ticks, fmt=None, size=7, tick=.03, c=INK, label=None, ly=.2):
        s.line([x0, x1], [y, y], c=c, lw=.5)
        return s
    def save(s, allow_overlap=()):
        f = s.f; f.canvas.draw(); rr = f.canvas.get_renderer(); ts = [t for t in f.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()]; boxes = []
        inv = s.a.transData.inverted()
        for t in ts:
            assert t.get_fontsize() >= FLOOR, (s.name, "type under the floor", t.get_text(), t.get_fontsize())
            assert t.get_fontname() == "Times New Roman", (s.name, t.get_text(), t.get_fontname())
            b = t.get_window_extent(rr); (x0, y0), (x1, y1) = inv.transform((b.x0, b.y0)), inv.transform((b.x1, b.y1)); boxes.append((x0, y0, x1, y1, t.get_text()))
            assert x0 >= -.004 and y0 >= -.004 and x1 <= s.w + .004 and y1 <= s.h + .004, (s.name, "text outside the figure", t.get_text(), round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3))
        bad = []
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                p, q = boxes[i], boxes[j]; ov = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
                if ov[0] > .012 and ov[1] > .018 and (p[4], q[4]) not in allow_overlap and (q[4], p[4]) not in allow_overlap: bad.append((p[4][:40], q[4][:40], round(ov[0], 3), round(ov[1], 3)))
        assert not bad, (s.name, "labels overlap", bad)
        os.makedirs(FIG, exist_ok=True); f.savefig(f"{FIG}/{s.name}.pdf"); plt.close(f)

M_ = {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(f"{H}/numbers.tex").read())}
def macro(k): return M_[k].replace("\\ensuremath{-}", "\u2212").replace("\\%", "%").replace("{,}", ",")
def same(k, v):
    # the figure's value, read from the result file, must equal the paper's macro
    assert macro(k) == v, (k, macro(k), v); return v
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); e = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** .5; return max(0, (c - e) / d), min(1, (c + e) / d)
f3 = lambda x: f"{x:.3f}"
mn = lambda s: s.replace("-", "\u2212")
J = lambda p: json.load(open(p))
L = lambda p: [json.loads(l) for l in open(p)]
