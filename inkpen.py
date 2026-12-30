"""Pen-and-ink drawing library. The model writes calls to these tools.
Page is 100 wide x 133 tall, origin top left, y down. Points are (x, y).
Draw back to front: paper(poly) blanks an area so nearer things hide farther ones."""
import math
import numpy as np, skia
from shapely.geometry import Polygon, LineString
from shapely import affinity

W, H, S = 100, 133, 12

class Page:
    def __init__(self, seed=0, tone=(244, 240, 230), dry=False):
        self.seconds = 0.; self.dry = dry; self.slow = 0.
        self.r = np.random.default_rng(seed)
        self.surf = skia.Surface(W * S, H * S)
        self.c = self.surf.getCanvas()
        self.tone = skia.Color(*tone)
        self.c.clear(self.tone)
        self.strokes = 0

    # ---- low level
    def _ink(self, pts, w):
        """One pen stroke with varying width: pools at the start, thins at the lift."""
        p = np.asarray(pts, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        L = d[-1]
        if L < .05: return
        self.seconds += .16 + L / 45 + self.slow
        if self.dry: self.strokes += 1; return
        n = max(4, int(L / .25))
        t = np.linspace(0, L, n)
        x, y = np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])
        u = t / L
        ph = self.r.uniform(0, 6.28, 2)
        ww = w * (1 + .18 * np.sin(t * .9 + ph[0]) + .1 * np.sin(t * 2.7 + ph[1]))
        ww *= .8 * (1 + .15 * np.exp(-u * L / .5))
        ww *= np.clip((1 - u) * L / 1.0, .45, 1)
        a = np.arctan2(np.gradient(y), np.gradient(x))
        nx, ny = -np.sin(a) * ww / 2, np.cos(a) * ww / 2
        path = skia.Path()
        P = [(x[i] + nx[i], y[i] + ny[i]) for i in range(n)] + [(x[i] - nx[i], y[i] - ny[i]) for i in range(n)][::-1]
        path.addPoly([skia.Point(a * S, b * S) for a, b in P], True)
        paint = skia.Paint(AntiAlias=True, Color=skia.Color(22, 20, 24))
        self.c.drawPath(path, paint)
        for i in (0, -1): self.c.drawCircle(x[i] * S, y[i] * S, ww[i] / 2 * S, paint)
        self.strokes += 1

    def _wobble(self, a, b, amt):
        a, b = np.array(a, float), np.array(b, float)
        L = np.hypot(*(b - a))
        n = max(3, int(L / 1.6) + 2)
        t = np.linspace(0, 1, n)
        q = a + (b - a) * t[:, None]
        if L < 1e-6: return q
        nrm = np.array([-(b - a)[1], (b - a)[0]]) / L
        ph = self.r.uniform(0, 6.28, 3); f = self.r.uniform(.12, .3) * L
        slow = np.sin(t * f * 2 + ph[0]) + .6 * np.sin(t * f * 5 + ph[1])
        fine = np.convolve(self.r.normal(0, 1, n + 2), np.ones(3) / 3, 'valid')
        q = q + nrm * ((slow * .8 + fine * .7) * amt * min(1, L / 5))[:, None]
        return q

    # ---- hand-drawn strokes (what the short code uses)
    def sketch(self, pts, w=.3, passes=None):
        """A contour the way a person finds it: bowed, overshot, restated until it looks right."""
        p = np.asarray(pts, float)
        # split at corners so each side is its own gesture; gentle bends stay in one stroke
        runs, cur = [], [p[0]]
        for i in range(1, len(p)):
            cur.append(p[i])
            if i < len(p) - 1:
                u, v = p[i] - p[i - 1], p[i + 1] - p[i]
                if (u @ v) < .8 * (np.hypot(*u) * np.hypot(*v) + 1e-9): runs.append(np.array(cur)); cur = [p[i]]
        runs.append(np.array(cur))
        for r in runs:
            d = np.r_[0, np.cumsum(np.hypot(*np.diff(r, axis=0).T))]; L = d[-1]
            if L < .3: continue
            k = passes or 1 + int(self.r.random() < min(.75, L / 14)) + int(self.r.random() < min(.3, L / 60))
            for j in range(k):
                # restatements cover part of the line and miss it slightly
                t0, t1 = (0, 1) if j == 0 else sorted(self.r.uniform([-.05, .55], [.4, 1.05]))
                over = min(1.1, L * .07); s0 = t0 * L - over * self.r.uniform(0, 1); s1 = t1 * L + over * self.r.uniform(0, 1)
                cuts = [s0, s1]
                if L > 22 and self.r.random() < .7: m = self.r.uniform(.35, .65) * (s1 - s0) + s0; cuts = [s0, m, s1]
                off = self.r.normal(0, .1 + .22 * (j > 0), 2) * min(1, L / 5)
                for c0, c1 in zip(cuts, cuts[1:]):
                    if len(cuts) == 3: c0 -= self.r.uniform(-.5, 1.6) * (c0 != s0)
                    n = max(4, int((c1 - c0) / .8)); t = np.linspace(c0, c1, n)
                    e0, e1 = (r[1] - r[0]), (r[-1] - r[-2]); e0 = e0 / (np.hypot(*e0) + 1e-9); e1 = e1 / (np.hypot(*e1) + 1e-9)
                    q = np.stack([np.interp(t, d, r[:, i]) for i in (0, 1)], 1)
                    q += np.minimum(t, 0)[:, None] * e0 + np.maximum(t - L, 0)[:, None] * e1
                    dr = (q[-1] - q[0]) / (np.hypot(*(q[-1] - q[0])) + 1e-9); nr = np.array([-dr[1], dr[0]]); u = np.linspace(0, 1, n)
                    ell = c1 - c0; bow = self.r.normal(0, .011) * ell; tilt = self.r.normal(0, .007) * ell
                    ph = self.r.uniform(0, 6.28, 2); trem = .09 * np.sin(t * .9 + ph[0]) + .05 * np.sin(t * 2.3 + ph[1])
                    q += nr * (np.clip(bow, -.6, .6) * np.sin(np.pi * u) + np.clip(tilt, -.5, .5) * (u - .5) + trem * min(1, ell / 4))[:, None] + off
                    self._ink(q, w * (1 if j == 0 else self.r.uniform(.4, .8)) * self.r.uniform(.85, 1.2))

    TONE = {1: (1.35, .16, 0), 2: (.85, .19, 0), 3: (.62, .24, 0), 4: (.62, .27, 1), 5: (.4, .36, 1)}
    WEIGHT = {1: .16, 2: .25, 3: .4, 4: .7}

    def run(self, code):
        """Short code, one stroke or fill per line, on a 300 x 400 grid:
        line WEIGHT x y x y ...   weight 1 hairline .. 4 brush
        curve WEIGHT x y ...
        stroke WEIGHT x y ...     one pass, exactly where it is put
        hatch ANGLE TONE x y ...  tone 1 pale .. 5 near black
        ivy TONE x y ...          leafy mass
        stones SIZE x y ...       some stones in a wall
        grass HEIGHT x y ...      blades along a line
        Returns the lines it could not read."""
        bad = []
        for ln in code.strip().splitlines():
            try:
                if ln.split()[0] in ('time', 'story', 'look', 'skip'): continue
                c, *v = ln.split(); v = [int(x) for x in v]; self.slow = {'line': .3, 'curve': .8, 'stones': .15}.get(c, 0); h = 2 if c == "hatch" else 1
                a, p = v[:h], [(x / 3, y / 3) for x, y in zip(v[h::2], v[h + 1::2])]
                if len(p) < (3 if c in ("hatch", "ivy", "stones") else 2) or (len(v) - h) % 2: raise ValueError
                if c == "line": self.sketch(p, self.WEIGHT[a[0]])
                elif c == "curve": self.curve(p, self.WEIGHT[a[0]], .06)
                elif c == "stroke": self.curve(p, self.WEIGHT[a[0]], .02) if len(p) > 2 else self._ink(self._wobble(p[0], p[1], .06), self.WEIGHT[a[0]])
                elif c == "hatch":
                    g, w, x = self.TONE[a[1]]; self.hatch(p, a[0], g, w, cross=bool(x), ragged=1.1)
                elif c == "ivy": self.ivy(p, .9, a[0] / 5)
                elif c == "stones": self.stones(p, a[0] / 3, .45)
                elif c == "grass": self.grass(p, a[0] / 3, max(4, int(LineString(p).length * .9)))
                else: raise ValueError
            except (ValueError, KeyError, IndexError): bad.append(ln)
        return bad

    # ---- tools
    def line(self, pts, w=.32, wobble=.16, over=.5, twice=.0):
        """Contour through straight segments. over = overshoot at corners, twice = chance of a restated line."""
        for a, b in zip(pts, pts[1:]):
            a, b = np.array(a, float), np.array(b, float)
            L = np.hypot(*(b - a)) or 1
            d = (b - a) / L * min(over, L * .1)
            for k in range(1 + (self.r.random() < twice)):
                o = self.r.normal(0, .18, 2) * k
                self._ink(self._wobble(a - d * self.r.random() + o, b + d * self.r.random() + o, wobble), w * (1 - .3 * k))

    def broken(self, pts, w=.32, dash=4, gap=.7, wobble=.16):
        """Contour that lifts off now and then, for old stone."""
        for a, b in zip(pts, pts[1:]):
            a, b = np.array(a, float), np.array(b, float)
            L = np.hypot(*(b - a)); s = 0
            while s < L - .2:
                e = min(L, s + dash * self.r.uniform(.4, 1.6))
                self._ink(self._wobble(a + (b - a) * s / L, a + (b - a) * e / L, wobble), w * self.r.uniform(.8, 1.2))
                s = e + gap * self.r.uniform(.4, 1.6)

    def curve(self, pts, w=.32, wobble=.08):
        """Smooth curve through points."""
        p = np.asarray(pts, float); q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); out = []
        for i in range(1, len(q) - 2):
            for t in np.linspace(0, 1, 10, endpoint=False):
                out.append(.5 * ((2 * q[i]) + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t**2 + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t**3))
        out = np.array(out + [p[-1]])
        self._ink(out + self.r.normal(0, wobble * .5, out.shape), w)

    def hatch(self, poly, angle=60, gap=.8, w=.2, cross=False, ragged=.5):
        """Parallel strokes filling a polygon. Smaller gap = darker. cross adds a second layer."""
        P = Polygon(poly).buffer(0)
        c = P.centroid; R = affinity.rotate(P, -angle, origin=c)
        x0, y0, x1, y1 = R.bounds; y = y0 + gap * .5
        while y < y1:
            tilt = self.r.normal(0, gap * .22)
            g = R.intersection(LineString([(x0 - 1, y), (x1 + 1, y + tilt)]))
            for s in getattr(g, 'geoms', [g]):
                if s.is_empty or s.length < .25: continue
                s = affinity.rotate(s, angle, origin=c); a, b = map(np.array, (s.coords[0], s.coords[-1]))
                u = (b - a) / s.length; j = min(ragged, s.length * .2)
                a = a + u * self.r.uniform(-j * .4, j); b = b - u * self.r.uniform(-j * .4, j)
                self._ink(self._wobble(a, b, .1), w * self.r.uniform(.8, 1.2))
            y += gap * self.r.uniform(.75, 1.25)
        if cross: self.hatch(poly, angle + 62, gap * 1.15, w, ragged=ragged)

    def scribble(self, pts, size=1.5, w=.24):
        """One continuous loopy line wandering along a path: loose foliage."""
        L = LineString(pts); n = max(6, int(L.length / size * 5)); q = []; th = 0
        for i in range(n):
            c = L.interpolate(i / (n - 1), True); th += self.r.uniform(.5, 2.1) * (1 if self.r.random() < .8 else -1)
            k = size * self.r.uniform(.35, 1.05); q.append((c.x + math.cos(th) * k, c.y + math.sin(th) * k))
        self.curve(q, w, .03)

    def _leaves(self, x, y, k, w=.2):
        """A few joined pointed bumps, like a leaf cluster drawn without lifting."""
        th = self.r.uniform(0, 6.28); q = [(x, y)]
        for _ in range(self.r.integers(2, 5)):
            th += self.r.uniform(-1.3, 1.3); d = k * self.r.uniform(.6, 1.3)
            px, py = q[-1]; side = th + self.r.choice([-1, 1]) * self.r.uniform(.6, 1.1)
            q += [(px + math.cos(side) * d * .7, py + math.sin(side) * d * .7), (px + math.cos(th) * d, py + math.sin(th) * d)]
        self._ink(np.array(q) + self.r.normal(0, k * .08, (len(q), 2)), w * self.r.uniform(.8, 1.3))

    def ivy(self, poly, size=.7, dark=.5, angle=50):
        """Leafy clump: ragged leaf clusters at the edge, patchy hatching inside. dark 0-1."""
        P = Polygon(poly).buffer(0); e = P.exterior; s = 0
        self.hatch(poly, angle, 1.25 - .7 * dark, .2, ragged=2.2)
        x0, y0, x1, y1 = P.bounds
        for _ in range(int(P.area * dark * .02) + 1):
            c = (self.r.uniform(x0, x1), self.r.uniform(y0, y1)); k = self.r.uniform(1.5, 3.5)
            g = P.intersection(Polygon([(c[0] + k * math.cos(t) * self.r.uniform(.6, 1.2), c[1] + k * 1.3 * math.sin(t) * self.r.uniform(.6, 1.2)) for t in np.linspace(0, 6.28, 9)[:-1]]).buffer(0))
            if g.geom_type == 'Polygon' and g.area > .5: self.hatch(list(g.exterior.coords), angle + self.r.uniform(-12, 35), .5, .22, ragged=1)
        while s < e.length:
            c = e.interpolate(s)
            for _ in range(self.r.integers(1, 4)):
                self._leaves(c.x + self.r.normal(0, size * .9), c.y + self.r.normal(0, size * .9), size * self.r.uniform(.5, 1.1))
            s += size * self.r.uniform(.8, 2.6)
        for _ in range(int(P.area * .12)):
            x, y = self.r.uniform(x0, x1), self.r.uniform(y0, y1)
            if P.contains(LineString([(x, y), (x + .1, y)])): self._leaves(x, y, size * .7)

    def stones(self, poly, size=2.5, density=.4):
        """Scattered partial stone outlines. Leaves most of the wall blank."""
        P = Polygon(poly).buffer(0); x0, y0, x1, y1 = P.bounds; y = y0; row = 0
        k = max(1, int(P.area / 140)); C0 = np.array([(self.r.uniform(x0, x1), self.r.uniform(y0, y1), self.r.uniform(5, 11)) for _ in range(k * 2)])
        near = lambda x, y: np.exp(-(((x - C0[:, 0]) ** 2 + (y - C0[:, 1]) ** 2) / C0[:, 2] ** 2)).max()
        while y < y1:
            h = size * .55 * self.r.uniform(.8, 1.2); x = x0 - self.r.uniform(0, size)
            while x < x1:
                ww = size * self.r.uniform(.6, 1.4)
                if self.r.random() < density * 2.1 * near(x, y) and P.contains(Polygon([(x, y), (x + ww, y), (x + ww, y + h), (x, y + h)])):
                    C = [(x, y + h * .2), (x + ww * .15, y), (x + ww * .9, y), (x + ww, y + h * .25), (x + ww * .95, y + h * .85), (x + ww * .1, y + h)]
                    i = self.r.integers(0, 6); m = self.r.integers(3, 6)
                    self.curve([C[(i + k) % 6] for k in range(m)], self.r.choice([.18, .24, .34]), .08)
                    if self.r.random() < .22: self.hatch([(x, y + h * .5), (x + ww, y + h * .5), (x + ww, y + h), (x, y + h)], 75, .45, .18)
                x += ww + .3
            y += h + .25; row += 1

    def grass(self, pts, height=5, n=14, w=.2):
        """Tuft of blades growing along a base line."""
        L = LineString(pts)
        for _ in range(n):
            c = L.interpolate(self.r.random(), True); h = height * self.r.uniform(.4, 1.1); l = self.r.normal(0, .35) * h
            self.curve([(c.x, c.y), (c.x + l * .3, c.y - h * .6), (c.x + l, c.y - h)], w, .02)

    def paper(self, poly):
        """Blank an area before drawing something in front."""
        p = skia.Path(); p.addPoly([skia.Point(x * S, y * S) for x, y in poly], True)
        self.c.drawPath(p, skia.Paint(AntiAlias=True, Color=self.tone))

    def save(self, f): self.surf.makeImageSnapshot().save(f, skia.kPNG)
