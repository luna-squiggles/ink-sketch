"""A hand holding one pen. Takes the pen code from brush_trace (dark shapes + lines) and draws it the way a person moves:
one nib, sweeping gestures, errors that drift rather than shake, hatching in bursts, darks from going over again.
hand.py PEN.txt PHOTO|- OUT.png [minutes]      units: long side of page = 400"""
import sys, json, numpy as np, cv2, skia
from scipy.ndimage import gaussian_filter1d
Z, NIB = 5, .8
def res(p, st):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; n = max(3, int(d[-1] / st) + 1); t = np.linspace(0, d[-1], n); return np.stack([np.interp(t, d, p[:, i]) for i in (0, 1)], 1), d[-1]
class Hand:
    def __init__(s, w, h, seed=3):
        s.r = np.random.default_rng(seed); s.surf = skia.Surface(int(w * Z), int(h * Z)); s.c = s.surf.getCanvas(); s.c.clear(skia.Color(244, 240, 230)); s.sec = 0.; s.n = 0; s.log = []
    def ink(s, p, w=1., flick=None, dot=None):
        """One movement. Fast in the middle so a touch thinner there; ink pools where it starts or stops; a flick lifts off early."""
        q, L = res(np.asarray(p, float), .7)
        if L < 1: return
        n = len(q); u = np.linspace(0, 1, n); v = np.sin(np.pi * np.clip(u, .02, .98)) ** .5; W = NIB * w * (1.1 - .22 * v * min(1, L / 25))
        if flick is None: flick = s.r.random() < .55
        if flick: W *= np.clip((1 - u) * L / min(6, .4 * L), .28, 1)
        if dot is None: dot = s.r.random() < .3
        ink = skia.Color(26, 24, 30)
        for a, b, ww in zip(q, q[1:], W): s.c.drawLine(*map(float, a * Z), *map(float, b * Z), skia.Paint(AntiAlias=True, Color=ink, StrokeWidth=float(ww * Z), StrokeCap=skia.Paint.kRound_Cap))
        if dot: s.c.drawCircle(*map(float, q[0] * Z), float(NIB * w * .68 * Z), skia.Paint(AntiAlias=True, Color=ink))
        s.sec += .22 + L / 90; s.n += 1; s.log.append(q)
    def gesture(s, p, w=1., again=None, close=False):
        """An outline: smoothed to what an arm would do, a slow drift off the true edge, run past the end, then gone over."""
        q, L = res(np.asarray(p, float), 1.)
        if L < 2.5: return
        q = gaussian_filter1d(q, min(3.2, L / 12), axis=0, mode='nearest') if len(q) > 6 else q
        k = again if again is not None else int(s.r.random() < min(.85, L / 45)) + int(s.r.random() < min(.4, L / 160))
        for j in range(1 + k):
            a, b = (0, 1) if j == 0 else sorted(s.r.uniform([-.0, .5], [.45, 1.])); i0, i1 = int(a * (len(q) - 1)), int(b * (len(q) - 1)) + 1; g = q[i0:i1]
            if len(g) < 3: continue
            m = len(g); u = np.linspace(0, 1, m); l = m; amp = min(1.5, .22 + .007 * l) * (1 if j == 0 else 1.5); d = np.gradient(g, axis=0); d /= np.hypot(*d.T)[:, None] + 1e-6; nr = np.stack([-d[:, 1], d[:, 0]], 1)
            off = s.r.normal(0, amp * .5) + s.r.normal(0, amp) * np.sin(np.pi * u) + s.r.normal(0, amp * .6) * np.sin(2 * np.pi * u) + s.r.normal(0, amp) * (u - .5)
            g = g + nr * off[:, None]; o = s.r.uniform(.2, .07 * min(l, 60) + .6, 2); g = np.vstack([g[0] - d[0] * o[0], g, g[-1] + d[-1] * o[1]]); s.ink(g, w * (1 if j == 0 else .85))
    def outline(s, p, w=1.):
        """Cut at real corners; between them each side is one gesture. Long sides may be two, overlapping."""
        q, L = res(np.asarray(p, float), 1.); n = len(q)
        if L < 3: return
        k = 4; a = np.zeros(n)
        for i in range(k, n - k): x, y = q[i] - q[i - k], q[i + k] - q[i]; a[i] = np.degrees(np.arccos(np.clip(x @ y / (np.hypot(*x) * np.hypot(*y) + 1e-6), -1, 1)))
        cut = [0]
        for i in range(k, n - k):
            if a[i] > 48 and a[i] == a[max(0, i - 5):i + 6].max() and i - cut[-1] > 4: cut.append(i)
        cut.append(n - 1)
        for i, j in zip(cut, cut[1:]):
            if j - i > 95: m = int(s.r.uniform(.4, .6) * (j - i)) + i; s.gesture(q[i:m + int(s.r.uniform(2, 12))], w); s.gesture(q[m - int(s.r.uniform(0, 8)):j + 1], w)
            else: s.gesture(q[i:j + 1], w)
    def burst(s, lines, w=1.):
        """Neighbouring strokes in one go. Often the pen does not leave the paper between them."""
        zig = s.r.random() < .4; path = []
        for i, l in enumerate(lines):
            if len(l) < 2: continue
            if zig:
                path.extend(l if i % 2 == 0 else l[::-1])
                if len(path) and s.r.random() < .22: s.zag(path, w); path = []
            else: s.ink(l, w, flick=s.r.random() < .8, dot=s.r.random() < .12)
        if zig and path: s.zag(path, w)
    def zag(s, path, w):
        q, L = res(np.array(path), .8); s.ink(gaussian_filter1d(q, .9, axis=0, mode='nearest'), w * .92, flick=True); s.sec -= .1
    def fill(s, mask, angle, gap=1.9, reach=(16, 34), dens=None, wrap=True, w=.9):
        """Tone in one shape. Strokes run along `angle` but lean with the two sides of the shape, so they wrap round it."""
        ys, xs = np.nonzero(mask)
        if len(ys) < 12: return
        th = np.radians(angle); e, f = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)]); P = np.stack([xs, ys], 1).astype(float); T = P @ e; O = P @ f; t0, t1 = T.min(), T.max(); nb = max(4, int(t1 - t0) + 1)
        b = np.clip((T - t0).astype(int), 0, nb - 1); lo = np.full(nb, np.inf); hi = np.full(nb, -np.inf); np.minimum.at(lo, b, O); np.maximum.at(hi, b, O); ok = np.isfinite(lo); ix = np.arange(nb); lo = np.interp(ix, ix[ok], lo[ok]); hi = np.interp(ix, ix[ok], hi[ok])
        sg = min(12, nb / 5); lo, hi = gaussian_filter1d(lo, sg, mode='nearest'), gaussian_filter1d(hi, sg, mode='nearest')
        if not wrap: lo, hi = np.full(nb, O.min()), np.full(nb, O.max())
        wide = float(np.max(hi - lo)) + .1; N = max(2, int(wide / gap)); H, W = mask.shape; k = 0; edge = s.r.uniform(-.3, .3)
        inside = lambda q: mask[np.clip(q[:, 1].round().astype(int), 0, H - 1), np.clip(q[:, 0].round().astype(int), 0, W - 1)] > 0
        while k < N:
            m = int(s.r.integers(6, 15)); rows = []; tilt = s.r.normal(0, .02); y = t0 - s.r.uniform(0, 10); 
            while y < t1: r_ = s.r.uniform(*reach); rows.append((y, y + r_)); y += r_ * s.r.uniform(.8, .97)
            for y0, y1 in rows:
                L_ = []
                for i in range(k, min(N, k + m)):
                    v = (i + .5 + s.r.normal(0, .13)) / N; a, z = y0 + s.r.normal(0, .7), y1 + s.r.normal(0, 2.2); t = np.arange(max(t0, a), min(t1, z), 1.)
                    if len(t) < 3: continue
                    j = np.clip((t - t0).astype(int), 0, nb - 1); o = lo[j] + v * (hi[j] - lo[j]) + tilt * (t - t.mean()) + .012 * s.r.normal(1, .4) * ((t - t.mean()) ** 2 - ((t - t.mean()) ** 2).mean()) * .35; q = t[:, None] * e + o[:, None] * f; g = inside(q)
                    if dens is not None: g &= dens[np.clip(q[:, 1].astype(int), 0, H - 1), np.clip(q[:, 0].astype(int), 0, W - 1)] > 0
                    d = np.diff(np.r_[0, g.astype(int), 0]); 
                    for i0, i1 in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                        if i1 - i0 >= 3: u = q[i0:i1]; ex = s.r.uniform(-.4, .9, 2); u = np.vstack([u[0] - (u[1] - u[0]) * ex[0], u, u[-1] + (u[-1] - u[-2]) * ex[1]]); L_.append(u)
                s.burst(L_, w)
            k += m - int(s.r.random() < .5)
def sketch(txt, photo=None, minutes=10, plan=None, seed=3):
    plan = plan or {}; I = []
    for ln in txt.splitlines():
        a, *v = ln.split(); wd = int(v.pop(0)) / 10 if a == 'pen' else 0; I.append((a, wd, np.array(v, float).reshape(-1, 2)))
    if photo is not None: h, w = photo.shape; k = 400 / max(h, w); W, H = round(w * k), round(h * k); lum = cv2.GaussianBlur(cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 3)
    else: q = np.vstack([p for *_, p in I]); W, H = plan['size']; lum = None
    s = Hand(W, H, seed); M = np.zeros((H, W), np.uint8)
    for a, _, p in I:
        if a != 'pen': cv2.fillPoly(M, [np.int32(p.round())], 1 if a == 'black' else 0)
    for (x0, y0), (x1, y1) in plan.get('cut', []): cv2.line(M, (int(x0 * W), int(y0 * H)), (int(x1 * W), int(y1 * H)), 0, 2)
    ALL = np.zeros((H, W), np.uint8)                                                           # what sits near what: a mark on its own is a scrap
    for a, _, p in I: cv2.polylines(ALL, [np.int32(p.round())], False, 1, 9)
    _, near, nst, _ = cv2.connectedComponentsWithStats(ALL); main = nst[1:, 4].max(); alone = lambda p: nst[near[int(np.clip(p[0][1], 0, H - 1)), int(np.clip(p[0][0], 0, W - 1))], 4] < .02 * main
    I = [z for z in I if not alone(z[2])]
    n, lab, st, cen = cv2.connectedComponentsWithStats(M); dt = cv2.distanceTransform(M, cv2.DIST_L2, 5)
    for a, wd, p in sorted(I, key=lambda z: -len(z[2])):                                    # find the big shapes first
        if a == 'pen' and np.hypot(*np.diff(p, axis=0).T).sum() > (7 if minutes <= 3 else 4.5): s.outline(p, 1.); 
        if a == 'pen' and wd > 2.2: s.outline(p + s.r.normal(0, .5, 2), 1.)                 # a thick line is the same pen again
        if a == 'black':
            if cv2.contourArea(np.float32(p)) > 60: s.outline(np.vstack([p, p[:1]]), 1.)
    for i in sorted(range(1, n), key=lambda i: -st[i, 4]):
        m = (lab == i).astype(np.uint8); A = st[i, 4]; x, y = cen[i] / [W, H]; ang = None
        for (x0, y0, x1, y1), g in plan.get('dirs', []):
            if x0 <= x <= x1 and y0 <= y <= y1: ang = g; break
        fat = dt[m > 0].max(); c = np.argwhere(m)[:, ::-1].astype(float); ax = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][0] if len(c) > 3 else np.array([1, 0]); long = np.degrees(np.arctan2(ax[1], ax[0]))
        if fat < 3.2: s.fill(m, long, 1.3, (14, 40), wrap=True); continue                   # narrow darks: a few strokes along them
        if ang is None: ang = 62 if fat > 14 else long + 90 if A > 300 else 62
        big = A > 1500; g1 = {3: 4.6, 6: 3.5, 10: 2.9}[minutes] * (1 if big else .72); reach = (26, 60) if big else (12, 30); d1 = d2 = d3 = None
        if lum is not None:
            v = lum[m > 0]
            if v.std() > 5: q = np.percentile(v, [30, 52, 84]); d1, d2, d3 = [(lum <= z).astype(np.uint8) for z in (q[2], q[1], q[0])]      # lightest part of the dark stays paper
        s.fill(m, ang, g1, reach, dens=d1)
        if minutes > 3: s.fill(m, ang + s.r.uniform(5, 10), g1 * .95, (14, 34), dens=d2)
        if minutes > 6: s.fill(m, ang + s.r.uniform(24, 34), g1 * 1.1, (10, 22), dens=d3, wrap=False)
    return s
PLAN = {'saucepan': dict(cut=[((.335, .59), (.5, .535))], dirs=[((.3, .4, 1, 1), 90)]), 'reader': dict(dirs=[((0, 0, 1, 1), 84)]), 'wine': dict(dirs=[((0, 0, 1, 1), 8)]), 'cafe': dict(dirs=[((0, 0, 1, .4), 84), ((0, .4, 1, 1), 72)]), 'castle': dict(dirs=[((0, 0, 1, 1), 70)]), 'edinburgh': dict(dirs=[((.7, 0, 1, 1), 84)]), 'cooking': dict(dirs=[((0, 0, 1, .5), 82)]), 'accordion': dict(dirs=[((0, 0, 1, .3), 80), ((.2, .45, .5, 1), 86), ((0, 0, 1, 1), 66)])}
if __name__ == '__main__':
    from under import photo
    r, *sp = sys.argv[1:]
    for a in sp:
        n, k, *m = a.split(':'); g = cv2.cvtColor(np.array(photo(n)), cv2.COLOR_RGB2GRAY)
        for mm in ([int(m[0])] if m else [10]):
            s = sketch(open(f'rounds/{r}/ink/{n}-{k}.pen.txt').read(), g, mm, PLAN.get(n)); import os; os.makedirs('rounds/r10', exist_ok=True); s.surf.makeImageSnapshot().save(f'rounds/r10/{n}-{mm}.png', skia.kPNG); print(n, mm, 'strokes', s.n, 'minutes', round(s.sec / 60, 1), flush=True)
