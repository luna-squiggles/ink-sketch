"""Ink drawing -> pen code. ink_trace.py drawing.png [...]  -> <name>.txt and <name>-pen.png"""
import sys, math, numpy as np, cv2
from PIL import Image
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from skimage.morphology import skeletonize
import inkpen
from trace import chains, polys
W, H, U = 800, 1064, 8
def ints(p): return " ".join(f"{int(round(min(100, max(0, x)) * 3))} {int(round(min(133, max(0, y)) * 3))}" for x, y in p)
def join(cs):
    """Carry strokes on through crossings when the direction agrees."""
    cs = [c for c in cs if len(c) > 3]; alive = dict(enumerate(cs)); grid = {}
    end = lambda c, e: (c[0], c[0] - c[min(9, len(c) - 1)]) if e == 0 else (c[-1], c[-1] - c[max(-10, -len(c))])
    pairs = []
    for i, c in alive.items():
        for e in (0, 1): p, _ = end(c, e); grid.setdefault((p[0] // 8, p[1] // 8), []).append((i, e))
    for (gx, gy), v in grid.items():
        near = [q for a in (-1, 0, 1) for b in (-1, 0, 1) for q in grid.get((gx + a, gy + b), [])]
        for i, e in v:
            p, d = end(cs[i], e)
            for j, f in near:
                if j <= i: continue
                q, g = end(cs[j], f); dist = math.dist(p, q)
                if dist > 6: continue
                cos = -(d @ g) / (np.linalg.norm(d) * np.linalg.norm(g) + 1e-9)
                if cos > .86: pairs.append((cos - dist * .02, i, e, j, f))
    taken = set(); link = {}
    for _, i, e, j, f in sorted(pairs, reverse=True):
        if (i, e) in taken or (j, f) in taken: continue
        taken |= {(i, e), (j, f)}; link[(i, e)] = (j, f); link[(j, f)] = (i, e)
    seen = set(); out = []
    for i in range(len(cs)):
        if i in seen: continue
        s, e, hops = i, 0, {i}
        while (s, e) in link and link[(s, e)][0] not in hops: j, f = link[(s, e)]; hops.add(j); s, e = j, 1 - f
        pts = []; k, e_in = s, e
        while True:
            if k in seen: break
            seen.add(k); pts += list(cs[k] if e_in == 0 else cs[k][::-1])
            nx = link.get((k, 1 - e_in))
            if not nx: break
            k, e_in = nx
        if pts: out.append(np.array(pts))
    return out
def trace(path, detail=1.):
    g = cv2.cvtColor(np.array(Image.open(path).convert("RGB").resize((W * 2, H * 2), Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
    bg = cv2.medianBlur(cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA), 61); bg = cv2.resize(bg, (W * 2, H * 2)).astype(np.float32)
    ink = (g < np.minimum(bg, 235) * .62).astype(np.uint8); ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(ink); ink[np.isin(lb, np.nonzero(st[:, 4] < 30)[0])] = 0
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5); K = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)); q = 2 * U
    fills = []; solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, K(25)); small = cv2.resize(solid, (W, H), interpolation=cv2.INTER_AREA)
    for p in polys(small, .8, .22)[:60]:
        x0, y0, x1, y1 = p.bounds; fills.append(f"hatch {78 if y1 - y0 > x1 - x0 else 8} 5 {ints(p.exterior.coords[:-1])}")
    rest = ink.copy(); rest[cv2.dilate(solid, K(5)) > 0] = 0
    st_ = []
    for c in join(chains(skeletonize(rest > 0).astype(np.uint8), 5)):
        L = np.hypot(*np.diff(c, axis=0).T).sum() / q
        if L < .8: continue
        w = 2 * float(np.median(dt[c[:, 1], c[:, 0]])) / q; s = cv2.approxPolyDP(c.astype(np.int32)[:, None], q * .16 / detail, False)[:, 0] / q
        if len(s) > 1: st_.append((s, L, w))
    # ---- tangled cross-hatching becomes patches of tone, long contours stay
    f = (rest > 0).astype(np.float32); D = cv2.GaussianBlur(f, (0, 0), 13); cross = np.zeros_like(D); m = lambda s_: s_[len(s_) // 2]
    for s_, L, w in st_:
        if L < 7: x, y = np.clip((m(s_) * q).astype(int), 0, [W * 2 - 1, H * 2 - 1]); cross[y, x] += 1
    cross = cv2.GaussianBlur(cross, (0, 0), 17) * 2 * math.pi * 17 ** 2 / 9; dense = ((D > .22) & (cross > .4)).astype(np.uint8)
    dense = cv2.morphologyEx(cv2.morphologyEx(dense, cv2.MORPH_OPEN, K(13)), cv2.MORPH_CLOSE, K(21)); keep = []; drop = []
    for z in st_:
        x, y = np.clip((m(z[0]) * q).astype(int), 0, [W * 2 - 1, H * 2 - 1]); (drop if dense[y, x] and z[1] < 12 else keep).append(z)
    st_ = keep
    for lo, hi, lev in ((.2, .3, 2), (.3, .48, 3), (.48, .7, 4), (.7, 2, 5)):
        part = cv2.morphologyEx((dense & (D > lo) & (D <= hi)).astype(np.uint8), cv2.MORPH_OPEN, K(9))
        for p in polys(cv2.resize(part * 1., (W, H), interpolation=cv2.INTER_AREA).__gt__(.5).astype(np.uint8), 1.5, .3)[:40]:
            near = [(s_, L) for s_, L, w in drop if p.contains(LineString([m(s_), m(s_) + .01]))]
            v = sum((L * np.exp(2j * math.atan2(*(s_[-1] - s_[0])[::-1])) for s_, L in near), 0j); a = math.degrees(np.angle(v) / 2) % 180 if near else 60
            fills.append(f"hatch {a:.0f} {lev} {ints(p.exterior.coords[:-1])}")
    # ---- straight parallel neighbours become one hatch
    info = []
    for k, (s, L, w) in enumerate(st_):
        ch = math.dist(s[0], s[-1])
        if 1.2 < L < 26 and ch > .95 * L: info.append((k, LineString([s[0], s[-1]]), math.atan2(s[-1][1] - s[0][1], s[-1][0] - s[0][0]) % math.pi, ch))
    par = list(range(len(info))); gaps = {}
    def root(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    if info:
        T = STRtree([x[1] for x in info])
        for a, (_, la, ta, ca) in enumerate(info):
            for b in T.query(la.buffer(2.)):
                if b <= a: continue
                _, l2, tb, cb = info[b]; d = abs(ta - tb); d = min(d, math.pi - d)
                if d > .2: continue
                u = np.array([math.cos(ta), math.sin(ta)]); o = np.array(la.coords[0]); pr = [(np.array(z) - o) @ u for z in l2.coords]; own = [0, (np.array(la.coords[1]) - o) @ u]
                ov = min(max(pr), max(own)) - max(min(pr), min(own)); perp = abs((np.array(l2.centroid.coords[0]) - o) @ np.array([-u[1], u[0]]))
                if ov > .45 * min(ca, cb) and .25 < perp < 1.9: par[root(a)] = root(int(b)); gaps.setdefault(a, []).append(perp); gaps.setdefault(int(b), []).append(perp)
    groups = {}; [groups.setdefault(root(a), []).append(a) for a in range(len(info))]; gone = set()
    for v in groups.values():
        if len(v) < 5: continue
        gp = float(np.median([min(gaps[a]) for a in v if a in gaps])); area = unary_union([info[a][1].buffer(gp * .75, cap_style=2) for a in v]).buffer(gp * .5).buffer(-gp * .5)
        t2 = 2 * np.array([info[a][2] for a in v]); wt = np.array([info[a][3] for a in v]); ang = math.degrees(math.atan2((np.sin(t2) * wt).sum(), (np.cos(t2) * wt).sum()) / 2) % 180
        wd = float(np.median([st_[info[a][0]][2] for a in v])); lev = 1 if gp > 1.1 else 2 if gp > .74 else 3
        if wd > .34 and lev < 3: lev += 1
        ok = False
        for p in getattr(area, "geoms", [area]):
            p = Polygon(p.exterior).simplify(.4)
            if p.geom_type == "Polygon" and p.area > 1.5: fills.append(f"hatch {ang:.0f} {lev} {ints(p.exterior.coords[:-1])}"); ok = True
        if ok: gone |= {info[a][0] for a in v}
    lines = [(L * (w + .15), f"stroke {1 if w < .22 else 2 if w < .36 else 3 if w < .58 else 4} {ints(s)}") for k, (s, L, w) in enumerate(st_) if k not in gone]
    return "\n".join([c for _, c in sorted(lines, key=lambda z: -z[0])] + fills)
if __name__ == "__main__":
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tok = get_tokenizer("thinkingmachines/Inkling-2-Mini")
    for f in sys.argv[1:]:
        code = trace(f); p = inkpen.Page(1); bad = p.run(code); assert not bad, bad[:3]; b = f.rsplit(".", 1)[0]
        open(b + ".txt", "w").write(code + "\n"); p.save(b + "-pen.png"); k = [c.split()[0] for c in code.splitlines()]
        print(f"{b}: {k.count('stroke')} strokes + {k.count('hatch')} hatches, {len(tok.encode(code))} tokens, {p.seconds / 60:.1f} min", flush=True)
