"""Finished sketches from hidden outlines + the photo's own light. sketch.py ROUND scene[:minutes] ... -> rounds/ROUND/<scene>-<min>.png/.txt"""
import sys, os, math, numpy as np, cv2
from PIL import Image
from skimage.morphology import skeletonize
import inkpen
from trace import chains
from ink_trace import join, ints
from loose import smooth
from scenes import S
R = 12                                                    # working pixels per page unit (page is 100 x 133)
gray = lambda im, w, h: cv2.cvtColor(np.array(im.convert("RGB").resize((w, h), Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
G = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s * R)
def frame(n):
    from under import photo
    im = photo(n); x0, y0, x1, y1 = (a * b for a, b in zip(S[n]["fit"], (100, 133.3, 100, 133.3))); z = min((x1 - x0) / im.width, (y1 - y0) / im.height)
    w, h = im.width * z, im.height * z; return im, int(w * R), int(h * R), np.array([(x0 + x1 - w) / 2, (y0 + y1 - h) / 2])
def rag(w, h, rng, d=3.):
    """Keep-mask with an uneven edge, so nothing stops in a ruled line at the photo's border."""
    m = np.ones((h, w), np.uint8)
    for n, ax in ((w, 0), (w, 1), (h, 2), (h, 3)):
        v = np.interp(np.arange(n), np.linspace(0, n, 14), rng.uniform(0, d * R, 14)).astype(int); a = np.arange(h if ax < 2 else w)
        k = (a[:, None] >= v[None]) if ax in (0, 2) else ((len(a) - 1 - a)[:, None] >= v[None]); m &= (k if ax < 2 else k.T).astype(np.uint8)
    return m
def attached(ink, keep, w, h, near=1.1, least=11):
    """Drop loose marks: small groups of lines that touch nothing larger. Small features (eyes, buttons) are kept inside the scene's keep boxes."""
    n, lb, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(near * R),) * 2))); out = ink.copy()
    for k in range(1, n):
        x, y, bw, bh = st[k, :4]; cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        if max(bw, bh) < least * R and not any(a <= cx <= c and b <= cy <= d for a, b, c, d in keep): out[lb == k] = 0
    return out
def lines(ink):
    """Every stroke of the outline drawing as points in frame units, with its natural width."""
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5); out = []
    for c in join(chains(skeletonize(ink > 0).astype(np.uint8), 4)):
        L = np.hypot(*np.diff(c, axis=0).T).sum() / R
        if L < .8: continue
        s = cv2.approxPolyDP(smooth(c, 4).astype(np.float32)[:, None], R * .15, False)[:, 0] / R
        if len(s) > 1: out.append((s, L, 2 * float(np.median(dt[c[:, 1], c[:, 0]])) / R))
    return out
def tone_map(im, w, h, sg=.45):
    g = gray(im, w, h); c = cv2.createCLAHE(3., (4, 4)).apply(g); out = []
    for a in (g, c): a = G(a, sg); lo, hi = np.percentile(a, (2, 98)); out.append(1 - np.clip((a - lo) / (hi - lo + 1e-6), 0, 1))
    return .55 * out[0] + .45 * out[1]
def surfaces(ink, inside):
    """Label each enclosed area and give it one stroke direction: along it if it is long and thin, else a hand's natural slant."""
    wall = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, lb, st, _ = cv2.connectedComponentsWithStats(((wall == 0) & inside).astype(np.uint8), connectivity=4); ang = {}
    for k in range(1, n):
        if st[k, 4] < R * R * .5: continue
        ys, xs = np.nonzero(lb[st[k, 1]:st[k, 1] + st[k, 3], st[k, 0]:st[k, 0] + st[k, 2]] == k); p = np.stack([xs, ys], 1)[:: max(1, len(xs) // 3000)].astype(float); ev, vec = np.linalg.eigh(np.cov((p - p.mean(0)).T) + np.eye(2) * 1e-3)
        a = math.degrees(math.atan2(vec[1, 1], vec[0, 1])) % 180; ang[k] = a if ev[1] > 5 * ev[0] and 3.5 * ev[0] ** .5 < 7 * R else 68 + (k * 37 % 17) - 8
    return lb, ang
def hatch(mask, a, gap, rng, off=0., reach=15, fray=.8, bow=0., soft=None):
    """Loose parallel strokes across a mask: uneven gaps, ragged ends, now and then lifted."""
    ys, xs = np.nonzero(mask[::3, ::3]); out = []
    if len(ys) < 4: return out
    t = math.radians(a); d, nrm = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)]); P = np.stack([xs, ys], 1) * 3.; u, v = P @ d, P @ nrm; h, w = mask.shape; y = v.min() + gap * R * (.3 + off); mid, half = (v.max() + v.min()) / 2, (v.max() - v.min()) / 2 + 1
    while y < v.max():
        tilt = rng.normal(0, .025); s = np.arange(u.min(), u.max(), 3.); q = s[:, None] * d + (y + (s - s.mean()) * tilt)[:, None] * nrm; i = np.round(q).astype(int)
        ok = (i[:, 0] >= 0) & (i[:, 0] < w) & (i[:, 1] >= 0) & (i[:, 1] < h); on = np.zeros(len(s), bool); on[ok] = mask[i[ok, 1], i[ok, 0]] > 0
        if soft is not None: V, t0, sd = soft; vv = V[i[ok, 1], i[ok, 0]]; on[ok] &= (vv >= t0 - .05 + rng.exponential(sd)) | (vv > .9)
        e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for b, c in zip(e[::2], e[1::2]):
            while (c - b) * 3 > .7 * R:
                f = min(c, b + int(rng.uniform(.55, 1.1) * reach * R / 3)); f = c if (c - f) * 3 < 2 * R else f
                j = min(fray * R, (f - b) * .5); p0, p1 = q[b] - d * rng.uniform(-j, j * .5), q[f - 1] + d * rng.uniform(-j, j * .7)
                m = (p0 + p1) / 2 + nrm * (rng.normal(0, .012) + bow * (y - mid) / half) * (f - b) * 3; out.append(np.array([p0, m, p1]) / R); b = f + int(rng.uniform(.1, .5) * R / 3)
        y += gap * R * rng.uniform(.65, 1.35)
    return out
def searched(p, near, rng, minutes, small=False):
    """One contour as a hand finds it: short overlapping strokes, heavy where it is dark, thin or lifted where light hits, restated where it matters."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; L = d[-1]; h, w = near.shape; out = []
    at = lambda t: np.stack([np.interp(t, d, p[:, k]) for k in (0, 1)], -1)
    def dark(q):                                           # the darker of the two sides, and how different they are
        t = q[-1] - q[0]; n = np.array([-t[1], t[0]]) / (np.hypot(*t) + 1e-6); v = []
        for o in (-1.3, 1.3): i = np.clip(((q + n * o) * R).astype(int), 0, [w - 1, h - 1]); v.append(float(near[i[:, 1], i[:, 0]].mean()))
        return max(v), abs(v[0] - v[1])
    if small or L < 2.2: return [(L, 1 + (dark(p)[0] > .6), p)]
    u = at(np.arange(0, L, .5)); a = np.unwrap(np.arctan2(*np.gradient(u, axis=0).T[::-1])) if len(u) > 5 else np.zeros(len(u)); k = 3
    bend = np.array([abs(a[min(len(a) - 1, i + k)] - a[max(0, i - k)]) for i in range(len(a))]); cut = [0.]
    while cut[-1] < L - .1:                                # lift at corners, else after a comfortable reach of the hand
        reach = rng.uniform(5, 13) * (1.25 if minutes <= 3 else 1); lo, hi = int((cut[-1] + 1.8) / .5), int(min(L, cut[-1] + reach) / .5)
        c = [i for i in range(lo, min(hi, len(bend))) if bend[i] > .75]; e = c[0] * .5 + .5 if c else cut[-1] + reach; cut.append(L if L - e < 2.2 else e)
    for b, c in zip(cut, cut[1:]):
        c = min(c, L); ell = c - b; q = at(np.linspace(b, c, max(3, int(ell / 1.4)))); v, e = dark(q)
        if v < .14 and ell > 4 and L > 9 and rng.random() < .2: c -= ell * rng.uniform(.25, .5); q = at(np.linspace(b, c, max(3, int((c - b) / 1.4))))   # light eats the line
        wt = 1 + int(v > .28) + int(v > .46 and e > .08) + int(v > .68 and e > .2 and ell > 3); wt = max(1, max(wt, 2 if L > 8 and rng.random() < .75 else 1) - int(rng.random() < .18))
        def go(q, over, miss):
            t0, t1 = q[0] - q[1], q[-1] - q[-2]; o = rng.uniform(.2, 1, 2) * over; q = q.copy(); m = q.mean(0); tl = rng.normal(0, .02 + .02 * miss)
            q = m + (q - m) @ np.array([[math.cos(tl), math.sin(tl)], [-math.sin(tl), math.cos(tl)]]) + rng.normal(0, .1 + .26 * miss, 2)
            return np.vstack([q[0] + t0 / (np.hypot(*t0) + 1e-6) * o[0], q, q[-1] + t1 / (np.hypot(*t1) + 1e-6) * o[1]])
        out.append((ell + 3 * wt, wt, go(q, min(1.3, .13 * ell), 0)))
        for _ in range(int(rng.random() < .3 + .5 * (wt > 1)) + int(wt > 2 and rng.random() < .5)):   # restated, never quite in the same place
            if ell < 3: break
            f, g = sorted(rng.uniform([0, .55], [.45, 1.])); out.append((ell * .5, max(1, wt - 1 - (rng.random() < .3)), go(at(np.linspace(b + f * ell, b + g * ell, max(3, int(ell * (g - f) / 1.4)))), min(1.6, .16 * ell), 1)))
    return out
def mood(want, field, rng, minutes, reach=(5, 13)):
    """Loose strokes laid one over another until the paper is as dark as it should feel. No patches: tone thins out into light."""
    z = 4; h, w = want.shape; T = cv2.resize(want.astype(np.float32), (int(w / R * z), int(h / R * z)), interpolation=cv2.INTER_AREA); A = np.zeros_like(T); out = []; ys, xs = np.nonzero(T > .06)
    if not len(ys): return out
    order = rng.permutation(len(ys))[:9000]; heavy = minutes <= 3
    for i in order:
        y, x = ys[i], xs[i]; t = T[y, x]
        if cv2.getRectSubPix(A, (7, 7), (float(x), float(y))).mean() > t * .82: continue
        wt = 1 + 2 * heavy + int(t > .42) + int(t > .6 and rng.random() < .4); L = rng.uniform(*reach) * (.6 + .6 * t); a = math.radians(field(x / z, y / z) + rng.normal(0, 5) + (32 if t > .6 and rng.random() < .28 else 0)); dv = np.array([math.cos(a), math.sin(a)]); q = np.array([x, y]) / z + np.linspace(-.5, .5, 7)[:, None] * L * dv; q += np.array([-dv[1], dv[0]]) * (rng.normal(0, .035) * L * (1 - np.linspace(-1, 1, 7) ** 2))[:, None]
        j = np.clip((q * z).astype(int), 0, [T.shape[1] - 1, T.shape[0] - 1]); ok = T[j[:, 1], j[:, 0]] > .06; q = q[ok]
        if len(q) < 4: continue
        cv2.polylines(A, [np.int32(q * z)], False, 1., 1 + (wt > 2) + heavy); out.append((min(3, wt), q[[0, len(q) // 2, -1]]))
    return out
def company(tone, near=3.2, least=9):
    """Drop strokes that stand alone or in a tiny group: a patch of tone is a crowd or it is a scrap."""
    if len(tone) < 2: return tone
    m = np.array([p.mean(0) for _, p in tone]); g = (np.hypot(*(m[:, None] - m[None]).transpose(2, 0, 1)) < near).astype(np.uint8); seen = -np.ones(len(m), int); k = 0
    for i in range(len(m)):
        if seen[i] >= 0: continue
        todo = [i]; seen[i] = k
        while todo:
            for j in np.flatnonzero(g[todo.pop()]):
                if seen[j] < 0: seen[j] = k; todo.append(j)
        k += 1
    n = np.bincount(seen); return [t for t, q in zip(tone, seen) if n[q] >= least]
def form(D, lb, ang):
    """Turn each larger surface a little: its own lightest part stays paper, its own darkest goes darkest."""
    D = D.copy()
    for k in ang:
        m = lb == k
        if m.sum() < 25 * R * R: continue
        v = D[m]; o = np.sort(v); D[m] = .74 * v + .26 * np.searchsorted(o, v) / len(o)
    return D
def shade(D, lb, ang, ink, cover, gap, rng, reach=17, least=(9, 7, 6, 2.5), fray=.8, black=None, flat=False):
    """cover = share of the area each layer takes, darkest first: light strokes, strokes between them, crossed strokes, then solid blacks."""
    out = []; v = D[(lb > 0) & (D > 0)]
    if not len(v): return out
    V = G(D, .8)
    for l, c in enumerate(cover):
        if not c: continue
        t = max(float(np.quantile(v, 1 - min(.98, c))), (.42, .5, .58, .66)[l]); f = (2, 2, 3, 6)[l]
        M = cv2.morphologyEx(cv2.morphologyEx((D >= t - .015).astype(np.uint8), cv2.MORPH_OPEN, np.ones((R // f, R // f), np.uint8)), cv2.MORPH_CLOSE, np.ones((R, R) if l < 3 else (R // 3, R // 3), np.uint8))
        if l == 3 and black is not None: M = M & black
        c_, cl, st, _ = cv2.connectedComponentsWithStats(M); M[np.isin(cl, np.nonzero(st[:, 4] < least[l] * R * R)[0])] = 0   # no specks: a patch of tone or nothing
        M[~np.isin(cl, np.unique(cl[cv2.dilate(ink, np.ones((2 * R, 2 * R), np.uint8)) > 0]))] = 0   # and it must sit against a drawn line
        for k, a in ang.items():
            out += [(l, p) for p in hatch(M & (lb == k), a + (0, 0, 42, 12)[l], gap * (1, 1, 1.1, .5)[l], rng, .5 * (l == 1), reach, fray, .13 if fray < 1 and l < 3 and not flat else 0, (V, t, .08 if fray > 1 else (.035, .035, .035, .05)[l]))]
    return out
def build(rnd, n, minutes, seed=1, hand=None):
    s = S[n]; im, w, h, off = frame(n); rng = np.random.default_rng(seed); lev = "few" if minutes <= 3 else "rich" if minutes >= 10 and len(s["squint"]) > 2 else "full"
    u = gray(Image.open(f"rounds/{rnd}/under/{n}-{lev}.png"), w, h)
    for x0, y0, x1, y1, *only in s.get("drop", []):
        if only and (minutes <= 3) != (only[0] == 3): continue
        u[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    for pts in s.get("add", []): u = cv2.polylines(u.copy(), [np.int32([(x * w, y * h) for x, y in pts])], False, 0, max(2, R // 4))   # lines placed by hand
    edge = rag(w, h, rng); edge[:int(.06 * h)] |= np.uint8(bool(s.get('top'))); ink = (u < 140).astype(np.uint8) * edge
    k, cl, st, _ = cv2.connectedComponentsWithStats(ink); ink[np.isin(cl, np.nonzero(st[:, 4] < R * R * .35)[0])] = 0
    for x0, y0, x1, y1 in s.get("solid", []): ink[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    ink = attached(ink, s.get('keep', []), w, h)
    D = tone_map(im, w, h, 1. if minutes <= 3 else .7 if minutes <= 6 else .5) * edge; far = G(tone_map(im, w, h, 1.5), 3.)
    for x0, y0, x1, y1 in s.get('bare', []): D[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0; far[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    raw = (u < 140).astype(np.uint8); ff = cv2.morphologyEx(cv2.copyMakeBorder(raw, 2, 2, 2, 2, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((s.get('seal', R // 2),) * 2, np.uint8)); ff[2:, :2] = ff[2:, -2:] = ff[-2:] = 1; cv2.floodFill(ff, None, (0, 0), 2); inside = (ff != 2)[2:-2, 2:-2]
    lb, ang = surfaces(cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((s['seal'],) * 2, np.uint8)) if s.get('seal') else raw if s.get("whole") else ink, inside);   # whole: shapes stay separate right up to the margin
    D = form(D, lb, ang)
    hair = []
    for cx, cy, rx, ry, a_, z in s.get("hair", []):          # a head whose outline has a gap: shade it as a shape anyway, darkest away from the light
        yy, xx = np.mgrid[0:h, 0:w]; m = (((xx / w - cx) / rx) ** 2 + ((yy / h - cy) / ry) ** 2 < 1) & (ink == 0); k_ = max(ang, default=0) + 1; lb = lb.copy(); lb[m] = k_; ang[k_] = a_; hair.append((m, z))
    B = None                                                  # solid blacks only where the scene asks for them
    if "black" in s:
        B = np.zeros((h, w), np.uint8)
        for x0, y0, x1, y1 in s["black"]: B[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 1
    fx, fy, fr = s.get("focus", (.5, .5, 9)); Y, X = np.mgrid[0:h, 0:w]; F = np.clip(1.25 - np.hypot((X / w - fx), (Y / h - fy) * h / w) / fr * .5, .55, 1).astype(np.float32); D = D * F
    for x0, y0, x1, y1, z, *only in s.get("weigh", []):
        if only and (minutes <= 3) != (only[0] == 3): continue
        D[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] *= z
    for x0, y0, x1, y1, z in s.get('fill', []):               # a named part that is simply dark, whatever the photo says
        for k in ang:
            ys, xs = np.nonzero(lb == k)
            if len(xs) and x0 <= xs.mean() / w <= x1 and y0 <= ys.mean() / h <= y1:
                if isinstance(z, tuple): g = (xs - xs.min()) / (np.ptp(xs) + 1) + .03 * np.sin(ys / R * .3 + 1); D[ys, xs] = np.interp(g, np.linspace(0, 1, len(z)), z)   # tones from left edge to right edge, so round things turn
                else: D[ys, xs] = z
    if s.get("light") and minutes >= 6:                      # (dx, dy) = where the light comes from: large forms get a shadow side
        lx, ly = s["light"]; P = -(X * lx + Y * ly).astype(np.float32); no = s.get("nolight", [])
        for k in ang:
            m = lb == k
            if m.sum() < 45 * R * R: continue
            ys, xs = np.nonzero(m); cx, cy = xs.mean() / w, ys.mean() / h
            if any(a <= cx <= c and b <= cy <= d for a, b, c, d in no): continue
            v = P[m]; lo, hi = np.percentile(v, (2, 98)); D[m] = np.maximum(D[m], np.clip(((v - lo) / (hi - lo + 1e-6) - (.72 if minutes < 10 else .55)) * 2.2, 0, .64))
    for m, z in hair: D[m] = np.interp(((np.mgrid[0:h, 0:w][1] / w)[m] - np.nonzero(m)[1].min() / w) / (np.ptp(np.nonzero(m)[1]) / w + 1e-6), np.linspace(0, 1, len(z)), z)
    D = np.clip(D, 0, 1) * edge
    for x0, y0, x1, y1 in s.get('bare', []): D[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    for x0, y0, x1, y1, a in s.get("dirs", []):                # which way the strokes run on a named part
        for k in ang:
            ys, xs = np.nonzero(lb == k) if (lb[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] == k).any() else ((), ())
            if len(xs) and x0 <= xs.mean() / w <= x1 and y0 <= ys.mean() / h <= y1: ang[k] = a
    near = G(D, 1.2); base = []
    def thin(q): m = q.mean(0) / (w, h); return any(a <= m[0] <= c and b <= m[1] <= d for a, b, c, d in s.get('thin', []))

    if hand: return hand(n, minutes, dict(ink=ink, D=D, lb=lb, ang=ang, near=near, F=F, off=off, w=w, h=h, thin=thin, s=s))
    LR = np.random.default_rng(seed + 7); side = G(D, .55); kp = s.get("keep", [])
    for p, ln, wd in lines(ink):
        if minutes <= 3 and ln < 1.8: continue
        if s.get('settled'):                              # the cathedral keeps the line it already has
            q = np.clip((p * R).astype(int), 0, [w - 1, h - 1]); dk = float(near[q[:, 1], q[:, 0]].mean()); far_ = float(F[q[:, 1], q[:, 0]].mean()) < .68; wt = 1 - far_ + (ln > 3) + (dk > .5 and ln > 2) + (ln > 9 and dk > .4) + (minutes <= 3 and ln > 5) - (dk < .28)
            wt = 1 if thin(q) else wt; base.append((ln, f"{'line' if ln > (9 if minutes <= 3 else 2.5) and not thin(q) else 'stroke'} {min(4, max(1, wt))} {ints(p + off)}")); continue
        q = np.clip((p * R).astype(int), 0, [w - 1, h - 1]); m = q.mean(0) / (w, h)
        for o, wt, z in searched(p, side, LR, minutes, thin(q)):
            if thin(q): wt = 1
            base.append((o, f"stroke {min(4, max(1, max(wt, 3 if any(a <= m[0] <= c and b <= m[1] <= d for a, b, c, d in s.get('bold', [])) else 1) + (minutes <= 6 and wt > 1 and o > (6 if minutes <= 3 else 12))))} {ints(z + off)}"))
    base = [c for _, c in sorted(base, key=lambda z: -z[0])]; dry = inkpen.Page(seed, dry=True); dry.run("\n".join(base)); t0 = dry.seconds
    gap, cover = {3: (1.75, (.34, 0, 0, .05)), 6: (1.3, (.5, .22, 0, .07)), 10: (1.1, (.68, .42, .24, .13))}[minutes]; cover = s.get("cover", {}).get(minutes, cover); best = []
    for z in (1.15, 1., .87, .75, .62, .5, .38, .25):     # the most tone that suits the time: shading stays even everywhere and is never cut off
        r = np.random.default_rng(seed); cv = [c * (max(z, .85) if s.get('glow') else z) for c in cover]; tone = company(shade(D, lb, ang, ink, cv, gap, r, black=B, flat=s.get('flat', False)), 3.6 if minutes <= 3 else 2.6, 5 if minutes <= 3 else 8)
        if s.get("bg") and minutes not in s.get("nobg", ()):
            cx, cy, rx, ry, an = s.get("bg3", s["bg"]) if minutes <= 3 else s["bg"]; yy, xx = np.mgrid[0:h, 0:w]; e = ((xx / w - cx) / rx) ** 2 + ((yy / h - cy) / ry) ** 2; nz = cv2.resize(r.normal(0, .1 if s.get('wrap') or s.get('glow') else .26, (9, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            wall = cv2.dilate(ink, np.ones((R // 3, R // 3), np.uint8)); area = (e + nz < 1) & ~inside & (wall == 0) & (rag(w, h, r, 6.) > 0) & (yy / h < s.get('floor', 1)); src = np.clip(1.05 - .6 * np.maximum(e, 0), .45, 1) if s.get('wrap') or minutes <= 3 and s.get('bg3') else far; 
            if s.get("glow"):                                 # light source: bare paper, then darker with distance
                d = np.min([np.hypot((xx / w - a) / c, (yy / h - b) / e_) for a, b, c, e_ in s["glow"]], 0) + (cv2.resize(np.random.default_rng(seed + 3).normal(0, .3, (11, 11)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) if s.get('billow') else 0); src = np.where(d > 1, np.clip(.5 + .4 * (d - 1), 0, 1), 0).astype(np.float32)
            if s.get("glow") or s.get("loose"):
                cx, cy, rx, ry, an = s["bg"]; e = np.hypot((xx / w - cx) / rx, (yy / h - cy) / ry); src = src * np.clip((1.04 - e) * 2., 0, 1) * np.clip(np.minimum.reduce([xx / w, 1 - xx / w, yy / h * 1.2]) / .13, 0, 1) * area; src = G(src, .5) * area; g0 = s.get("glow", [(9, 9)])[0]
                def field(x, y):                          # strokes lean one way, and bend round the light as they get near it
                    dx, dy = x * R / w - g0[0], (y * R / h - g0[1]) * h / w; near_ = math.exp(-(dx * dx + dy * dy) / .09); t_ = math.degrees(math.atan2(dx, -dy)) % 180; return an + ((t_ - an + 90) % 180 - 90) * near_ * .8
                air = [(l, p) for l, p in mood(np.clip(src * {3: .3, 6: .52, 10: .74}[minutes] * (.6 + .4 * min(z, 1)), 0, 1), field, r, minutes, {3: (10, 21), 6: (8, 18), 10: (7, 16)}[minutes])]
            bgap = gap * (.8 if minutes <= 3 else 1.1); tone = ([] if s.get('glow') or s.get('loose') else shade(np.where(area, src, 0), area.astype(int), {1: an}, ink, [cv[0] * 1.25, cv[1] * 1.3, cv[2] * .8, 0], bgap, r, 26, (140, 110, 80, 1), 3.5)) + tone; tone = company(tone) if s.get('glow') else tone; tone = [(l, p) for l, p in tone if np.hypot(*(p[-1] - p[0])) > (4 if minutes <= 3 else 1.6)]
        code = [f"stroke {(1, 1, 1, 3)[l] + (minutes <= 3 or l == 1 and minutes > 6)} {ints(p + off)}" for l, p in tone]; code = ([f"stroke {l} {ints(p + off)}" for l, p in air] if (s.get('glow') or s.get('loose')) and s.get('bg') and minutes not in s.get('nobg', ()) else []) + code; dry = inkpen.Page(seed, dry=True); dry.run("\n".join(code)); best = code
        if t0 + dry.seconds <= minutes * 60: break
    pg = inkpen.Page(seed); bad = pg.run("\n".join(base + best)); assert not bad, bad[:2]
    f = f"rounds/{rnd}/{n}-{minutes}"; pg.save(f + ".png"); open(f + ".txt", "w").write("\n".join(base + best) + "\n")
    print(f"{n} {minutes} min: {len(base)} lines ({t0 / 60:.1f} min) + {len(best)} shading, {pg.seconds / 60:.1f} min, tone x{z}", flush=True)
if __name__ == "__main__":
    for a in sys.argv[2:]:
        n, *m = a.split(":")
        for k in (m or [3, 6, 10]): build(sys.argv[1], n, int(k))
