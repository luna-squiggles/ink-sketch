"""Timed sketch from an outline-only underdrawing: every line is part of a real thing.
loose2.py MINUTES[,MINUTES] name:plan [...] -> loose/<name>-<min>min.png/.txt"""
import sys, os, json, math, numpy as np, cv2
from PIL import Image
from shapely.geometry import LineString, Polygon
from skimage.morphology import skeletonize
import inkpen
from trace import chains, polys
from compose import importance
from ink_trace import join, ints
from loose import smooth, K, W, H, U, q
def marks(name, k, plan):
    rd = lambda f: cv2.cvtColor(np.array(Image.open(f).convert("RGB").resize((W * 2, H * 2), Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
    g = rd(f"flux/{name}-contour-{k}.png"); I = cv2.resize(np.asarray(importance(plan), np.float32), (W * 2, H * 2)); I /= I.max()
    ink = (g < 150).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(ink); ink[np.isin(lb, np.nonzero(st[:, 4] < 90)[0])] = 0
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5); lines = []
    for c in join(chains(skeletonize(ink > 0).astype(np.uint8), 5)):
        L = np.hypot(*np.diff(c, axis=0).T).sum() / q; i = float(I[c[:, 1], c[:, 0]].mean())
        if L < .7: continue
        w = 2 * float(np.median(dt[c[:, 1], c[:, 0]])) / q; s = cv2.approxPolyDP(smooth(c, 5).astype(np.float32)[:, None], q * .16, False)[:, 0] / q
        if len(s) < 2: continue
        wt = min(4, max(1, (1 if w < .2 else 2) + (1 if i > .55 and L > 4 else 0) + (1 if i > .8 and L > 12 else 0) - (1 if i < .3 else 0)))
        # the subject is finished as a whole; away from it only the long lines earn a place
        lines.append((i + .55 * min(1, L / 18), L ** .8 * (.35 + i), f"{'line' if L > 3 else 'stroke'} {wt} {ints(s)}"))
    # shade: the real darks in the photo's own shadow, one patch each, near the subject
    f = f"flux/{name}-plan-{k}.png"; fills = []
    if os.path.exists(f):
        D = cv2.GaussianBlur((rd(f) < 120).astype(np.float32), (0, 0), 16); m = cv2.morphologyEx(cv2.morphologyEx((D > .55).astype(np.uint8), cv2.MORPH_OPEN, K(27)), cv2.MORPH_CLOSE, K(31))
        for p in polys(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), 4, .6)[:8]:
            x, y = p.representative_point().coords[0]; fills.append((p.area ** .5 * (.2 + float(I[int(min(H - 1, y * U)) * 2, int(min(W - 1, x * U)) * 2])), f"hatch 65 3 {ints(p.exterior.coords[:-1])}"))
    o = lambda v, j=0: [z[-1] for z in sorted(v, key=lambda z: -z[j])]
    return o(lines, 1), o(lines), o(fills)
def pts(c): v = [int(x) / 3 for x in c.split()[3 if c[0] == "h" else 2:]]; return list(zip(v[::2], v[1::2]))
def draw(big, subject, fills, minutes, seed=1):
    dry = inkpen.Page(seed, dry=True); keep = []
    for v, upto in ((big, .4), (subject, .88), (fills, 1.)):   # big shapes, then the subject, then its darks
        for c in v:
            if c in keep: continue
            if v is fills:                                     # never shade where nothing is drawn
                P = Polygon(pts(c)).buffer(0); near = sum(l.intersection(P.buffer(1.5)).length for l in drawn)
                if near < 2.2 * P.area ** .5: continue
            t = dry.seconds; dry.run(c)
            if dry.seconds > minutes * 60 * upto:
                dry.seconds = t
                if v is fills: continue
                break
            keep.append(c)
        drawn = [LineString(pts(c)) for c in keep if c[0] != "h"]
    p = inkpen.Page(seed); bad = p.run("\n".join(keep)); assert not bad, bad[:2]
    return p, keep
if __name__ == "__main__":
    os.makedirs("loose", exist_ok=True)
    for a in sys.argv[2:]:
        n, k = a.split(":"); P = json.load(open(f"plans/auto/{n}.json")); B, L, F = marks(n, int(k), P[int(k) % len(P)])
        for m in sys.argv[1].split(","):
            p, keep = draw(B, L, F, float(m)); p.save(f"loose/{n}-{m}min.png"); open(f"loose/{n}-{m}min.txt", "w").write("\n".join(keep) + "\n")
            print(n[:22], m, "min:", sum(c[0] != "h" for c in keep), "of", len(L), "lines,", sum(c[0] == "h" for c in keep), f"patches, {p.seconds / 60:.1f} min", flush=True)
