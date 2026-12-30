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
def build(rnd, n, minutes, seed=1):
    s = S[n]; im, w, h, off = frame(n); rng = np.random.default_rng(seed); lev = "few" if minutes <= 3 else "rich" if minutes >= 10 and len(s["squint"]) > 2 else "full"
    u = gray(Image.open(f"rounds/{rnd}/under/{n}-{lev}.png"), w, h)
    for x0, y0, x1, y1, *only in s.get("drop", []):
        if only and (minutes <= 3) != (only[0] == 3): continue
        u[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 255
    for pts in s.get("add", []): u = cv2.polylines(u.copy(), [np.int32([(x * w, y * h) for x, y in pts])], False, 0, max(2, R // 4))   # lines placed by hand
    edge = rag(w, h, rng); ink = (u < 140).astype(np.uint8) * edge
    k, cl, st, _ = cv2.connectedComponentsWithStats(ink); ink[np.isin(cl, np.nonzero(st[:, 4] < R * R * .35)[0])] = 0
    for x0, y0, x1, y1 in s.get("solid", []): ink[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    ink = attached(ink, s.get('keep', []), w, h)
    D = tone_map(im, w, h, 1. if minutes <= 3 else .7 if minutes <= 6 else .5) * edge; far = G(tone_map(im, w, h, 1.5), 3.)
    for x0, y0, x1, y1 in s.get('bare', []): D[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0; far[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    raw = (u < 140).astype(np.uint8); ff = cv2.morphologyEx(cv2.copyMakeBorder(raw, 2, 2, 2, 2, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, np.ones((R // 2, R // 2), np.uint8)); ff[2:, :2] = ff[2:, -2:] = ff[-2:] = 1; cv2.floodFill(ff, None, (0, 0), 2); inside = (ff != 2)[2:-2, 2:-2]
    lb, ang = surfaces(raw if s.get("whole") else ink, inside);   # whole: shapes stay separate right up to the margin
    D = form(D, lb, ang)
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
    D = np.clip(D, 0, 1) * edge
    for x0, y0, x1, y1 in s.get('bare', []): D[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    for x0, y0, x1, y1, a in s.get("dirs", []):                # which way the strokes run on a named part
        for k in ang:
            ys, xs = np.nonzero(lb == k) if (lb[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] == k).any() else ((), ())
            if len(xs) and x0 <= xs.mean() / w <= x1 and y0 <= ys.mean() / h <= y1: ang[k] = a
    near = G(D, 1.2); base = []
    def thin(q): m = q.mean(0) / (w, h); return any(a <= m[0] <= c and b <= m[1] <= d for a, b, c, d in s.get('thin', []))

    for p, ln, wd in lines(ink):
        if minutes <= 3 and ln < 1.8: continue
        q = np.clip((p * R).astype(int), 0, [w - 1, h - 1]); dk = float(near[q[:, 1], q[:, 0]].mean()); far_ = float(F[q[:, 1], q[:, 0]].mean()) < .68; wt = 1 - far_ + (ln > 3) + (dk > .5 and ln > 2) + (ln > 9 and dk > .4) + (minutes <= 3 and ln > 5) - (dk < .28)
        wt = 1 if thin(q) else wt; base.append((ln, f"{'line' if ln > (9 if minutes <= 3 else 2.5) and not thin(q) else 'stroke'} {min(4, max(1, wt))} {ints(p + off)}"))
    base = [c for _, c in sorted(base, key=lambda z: -z[0])]; dry = inkpen.Page(seed, dry=True); dry.run("\n".join(base)); t0 = dry.seconds
    gap, cover = {3: (1.75, (.34, 0, 0, .05)), 6: (1.3, (.5, .22, 0, .07)), 10: (1.1, (.68, .42, .24, .13))}[minutes]; cover = s.get("cover", {}).get(minutes, cover); best = []
    for z in (1.15, 1., .87, .75, .62, .5, .38, .25):     # the most tone that suits the time: shading stays even everywhere and is never cut off
        r = np.random.default_rng(seed); cv = [c * z for c in cover]; tone = company(shade(D, lb, ang, ink, cv, gap, r, black=B, flat=s.get('flat', False)), 2.5, 5)
        if s.get("bg") and minutes not in s.get("nobg", ()):
            cx, cy, rx, ry, an = s.get("bg3", s["bg"]) if minutes <= 3 else s["bg"]; yy, xx = np.mgrid[0:h, 0:w]; e = ((xx / w - cx) / rx) ** 2 + ((yy / h - cy) / ry) ** 2; nz = cv2.resize(r.normal(0, .1 if s.get('wrap') or s.get('glow') else .26, (9, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            wall = cv2.dilate(ink, np.ones((R // 3, R // 3), np.uint8)); area = (e + nz < 1) & ~inside & (wall == 0) & (rag(w, h, r, 6.) > 0) & (yy / h < s.get('floor', 1)); src = np.clip(1.05 - .6 * np.maximum(e, 0), .45, 1) if s.get('wrap') or minutes <= 3 and s.get('bg3') else far; 
            if s.get("glow"):                                 # light source: bare paper, then darker with distance
                d = np.min([np.hypot((xx / w - a) / c, (yy / h - b) / e_) for a, b, c, e_ in s["glow"]], 0); src = np.where(d > 1, np.clip(.4 + .3 * (d - 1), 0, 1), 0).astype(np.float32)
            bgap = gap * (.8 if minutes <= 3 else 1.1); tone = shade(np.where(area, src, 0), area.astype(int), {1: an}, ink, [cv[0] * 1.25, cv[1] * 1.3, cv[2] * .8, 0], bgap, r, 26, (140, 110, 80, 1), 3.5) + tone; tone = company(tone) if s.get('glow') else tone; tone = [(l, p) for l, p in tone if np.hypot(*(p[-1] - p[0])) > (4 if minutes <= 3 else 1.6)]
        code = [f"stroke {(1, 1, 1, 3)[l] + (minutes <= 3 or l == 1 and minutes > 6)} {ints(p + off)}" for l, p in tone]; dry = inkpen.Page(seed, dry=True); dry.run("\n".join(code)); best = code
        if t0 + dry.seconds <= minutes * 60: break
    pg = inkpen.Page(seed); bad = pg.run("\n".join(base + best)); assert not bad, bad[:2]
    f = f"rounds/{rnd}/{n}-{minutes}"; pg.save(f + ".png"); open(f + ".txt", "w").write("\n".join(base + best) + "\n")
    print(f"{n} {minutes} min: {len(base)} lines ({t0 / 60:.1f} min) + {len(best)} shading, {pg.seconds / 60:.1f} min, tone x{z}", flush=True)
if __name__ == "__main__":
    for a in sys.argv[2:]:
        n, *m = a.split(":")
        for k in (m or [3, 6, 10]): build(sys.argv[1], n, int(k))
