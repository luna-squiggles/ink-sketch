"""Turn an ink picture into short pen code: solid blacks as shapes, everything else as strokes with a width.
black x y ...   filled shape    bare x y ...   paper cut back out of it    pen WIDTH x y ...   one stroke, width in tenths of a unit
Long side of the page is 400 units."""
import sys, numpy as np, cv2, skia
from skimage.morphology import skeletonize
K = 4   # pixels per unit
def ink(path):
    g = cv2.imread(path, 0); s = 400 * K / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.resize(g, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA)
    paper = cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((61, 61))), (0, 0), 9)   # the lighting on the paper, not the drawing
    return (g / cv2.resize(paper, g.shape[::-1]) < .55).astype(np.uint8)
def paths(sk):
    """Follow a one-pixel skeleton from end to end, going straight on at crossings."""
    todo = set(map(tuple, np.argwhere(sk))); nb = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]; out = []
    deg = lambda p: sum((p[0] + a, p[1] + b) in todo for a, b in nb)
    def walk(p):
        q = [p]; todo.discard(p)
        while True:
            c = [(q[-1][0] + a, q[-1][1] + b) for a, b in nb if (q[-1][0] + a, q[-1][1] + b) in todo]
            if not c: return q
            d = np.subtract(q[-1], q[max(0, len(q) - 9)]); n = max(c, key=lambda z: np.dot(np.subtract(z, q[-1]), d) / np.hypot(*np.subtract(z, q[-1])))
            for z in c: 
                if z != n and max(abs(z[0] - n[0]), abs(z[1] - n[1])) <= 1 and deg(z) <= 2: todo.discard(z)
            q.append(n); todo.discard(n)
    for p in sorted(todo, key=deg):
        if p in todo:
            a = walk(p); b = walk(p) if deg(p) else [p]; q = b[::-1] + a[1:]
            if len(q) >= 2 * K: out.append(np.array(q)[:, ::-1])
    return out
def code(path, fat=2.2, eps=.55, least=3.):
    m = ink(path); k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * r * K) + 1,) * 2)
    shut = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k(.55))          # dense hatching counts as black
    mass = cv2.morphologyEx(shut, cv2.MORPH_OPEN, k(fat)); mass = cv2.dilate(mass, k(1.5)) & shut   # take in the rim, or a halo shows
    n, lab, st, _ = cv2.connectedComponentsWithStats(mass)
    for i in range(1, n):
        if st[i, 4] < 40 * K * K: mass[lab == i] = 0
    fmt = lambda p: ' '.join(f'{int(round(x / K))} {int(round(y / K))}' for x, y in p); out = []
    cs, h = cv2.findContours(mass, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for kind in (0, 1):
        for c, hh in zip(cs, h[0] if h is not None else []):
            if (hh[3] >= 0) == bool(kind) and cv2.contourArea(c) > (40, 7)[kind] * K * K:
                p = cv2.approxPolyDP(c, eps * K, True)[:, 0]
                if len(p) > 2: out.append((('black', 'bare')[kind], fmt(p)))
    rest = m & ~mass; wide = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    for q in sorted(paths(skeletonize(rest > 0)), key=len, reverse=True):
        L = len(q) / K; w = 2 * np.median(wide[q[:, 1], q[:, 0]]) / K
        if L < least: continue
        p = cv2.approxPolyDP(q.astype(np.int32), eps * K, False)[:, 0]; out.append((f'pen {max(3, int(round(w * 10)))}', fmt(p)))
    return '\n'.join(a + ' ' + b for a, b in out), m.shape
def smooth(p):
    """Rounded where the hand would round it, sharp at real corners."""
    P = skia.Path(); P.moveTo(*map(float, p[0]))
    for i in range(1, len(p) - 1):
        u, v = p[i] - p[i - 1], p[i + 1] - p[i]; c = u @ v / (np.hypot(*u) * np.hypot(*v) + 1e-6)
        if c < .3: P.lineTo(*map(float, p[i]))
        else: P.quadTo(*map(float, p[i]), *map(float, (p[i] + p[i + 1]) / 2))
    P.lineTo(*map(float, p[-1])); return P
def hand(c, p, w, z, r, dark, keep, miss):
    """keep: share of the line drawn at all. miss: how far a stroke lands from where it was meant to, in units."""
    M = skia.PathMeasure(smooth(p), False); L = M.getLength(); t = 0.
    while t < L - .5 * z:
        ell = min(L - t, r.uniform(9, 24) * z); e = min(L, t + ell)
        for k in range(1 + int(r.random() < .45 and ell > 7 * z)):
            if r.random() > keep: continue
            f, g = (0, 1) if k == 0 else sorted(r.uniform([0, .5], [.4, 1])); u = np.linspace(t + f * ell, min(L, t + g * ell), max(3, int(ell / z / 1.5)))
            q = np.array([tuple(M.getPosTan(float(x))[0]) for x in u]) if hasattr(M.getPosTan(0.)[0], '__iter__') else np.array([(M.getPosTan(float(x))[0].x(), M.getPosTan(float(x))[0].y()) for x in u])
            m = q.mean(0); a = r.normal(0, .012 + .02 * k); q = m + (q - m) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + r.normal(0, miss * (.35 + .6 * k), 2) * z * min(1, ell / 8 / z)
            for i, s_ in ((0, 1), (-1, -1)): d = q[i] - q[i + s_]; q[i] = q[i] + d / (np.hypot(*d) + 1e-6) * r.uniform(.1, 1.3) * z * min(1, ell / 10 / z)
            P = smooth(q); N = skia.PathMeasure(P, False); n = N.getLength(); h = np.linspace(0, n, max(4, int(n / 2))); W_ = w * z * r.uniform(.75, 1.25) * (1 if k == 0 else .6)
            for h0, h1 in zip(h, h[1:]):
                sg = skia.Path(); N.getSegment(float(h0), float(h1) + .6, sg, True); x = h0 / n
                c.drawPath(sg, skia.Paint(AntiAlias=True, Color=dark, Style=skia.Paint.kStroke_Style, StrokeWidth=float(W_ * (.55 + .6 * np.sin(np.pi * min(1, x * .8 + .25)))), StrokeCap=skia.Paint.kRound_Cap))
        t = e
def draw(txt, shape, z=3, seed=1, loose=False):
    r = np.random.default_rng(seed); h, w = [int(v / K * z) for v in shape]; s = skia.Surface(w, h); c = s.getCanvas(); tone = skia.Color(244, 240, 230); dark = skia.Color(22, 20, 24); c.clear(tone)
    for ln in txt.splitlines():
        a, *v = ln.split(); wd = 0
        if a == 'pen': wd = int(v.pop(0)) / 10
        p = np.array(v, float).reshape(-1, 2) * z
        if loose:                                              # the cathedral's line: short overlapping strokes, gone over again, never quite in the same place
            if a != 'pen':
                P = smooth(np.vstack([p, p[:1]])); P.close(); c.drawPath(P, skia.Paint(AntiAlias=True, Color=dark if a == 'black' else tone))
                if a == 'black': hand(c, np.vstack([p, p[:1]]), .55, z, r, dark, .45, 1.1)
            else: hand(c, p, max(.32, min(1.5, wd * .62)), z, r, dark, 1., .5)
            continue
        if a != 'pen':
            P = smooth(np.vstack([p, p[:1]])); P.close(); c.drawPath(P, skia.Paint(AntiAlias=True, Color=dark if a == 'black' else tone)); continue
        P = smooth(p); M = skia.PathMeasure(P, False); L = M.getLength(); n = max(4, int(L / 1.5)); t = np.linspace(0, L, n); f = r.uniform(0, 6.28, 2)
        ww = wd * z * (1 + .16 * np.sin(t / z * .3 + f[0]) + .08 * np.sin(t / z * .9 + f[1])) * np.clip((L - t) / (2.5 * z), .4, 1)
        for a_, b_, q in zip(t, t[1:], ww):
            seg = skia.Path(); M.getSegment(float(a_), float(b_) + .6, seg, True); c.drawPath(seg, skia.Paint(AntiAlias=True, Color=dark, Style=skia.Paint.kStroke_Style, StrokeWidth=float(q), StrokeCap=skia.Paint.kRound_Cap))
    return s.makeImageSnapshot()
if __name__ == '__main__':
    for f in sys.argv[1:]:
        t, sh = code(f); o = f.rsplit('.', 1)[0]; open(o + '.pen.txt', 'w').write(t); draw(t, sh).save(o + '.traced.png', skia.kPNG); draw(t, sh, loose=True).save(o + '.loose.png', skia.kPNG)
        print(o[-14:], 'lines', t.count('\n') + 1, 'black', t.count('black'), 'pen', t.count('pen'), 'numbers', len(t.split()))
