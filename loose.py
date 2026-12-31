"""Loose timed sketch from a hidden underdrawing. loose.py MINUTES[,MINUTES] name:plan [...] -> loose/<name>-<min>min.png/.txt"""
import sys, os, json, math, numpy as np, cv2
from PIL import Image
from shapely.geometry import LineString
from skimage.morphology import skeletonize
import inkpen
from trace import chains, polys
from compose import importance
from ink_trace import join, ints
W, H, U = 800, 1064, 8; q = 2 * U
K = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
def smooth(c, s):
    n = len(c)
    if n < 8: return c.astype(float)
    p = np.pad(c.astype(float), ((3 * s, 3 * s), (0, 0)), mode="reflect", reflect_type="odd") if n > 3 * s else c.astype(float)
    if len(p) == n: return p
    k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2); k /= k.sum()
    return np.stack([np.convolve(p[:, i], k, "valid") for i in (0, 1)], 1)
def marks(path, plan):
    g = cv2.cvtColor(np.array(Image.open(path).convert("RGB").resize((W * 2, H * 2), Image.LANCZOS)), cv2.COLOR_RGB2GRAY)
    ink = (g < 125).astype(np.uint8); I = np.asarray(importance(plan), np.float32); I = cv2.resize(I, (W * 2, H * 2)); I = I / I.max()
    n, lb, st, _ = cv2.connectedComponentsWithStats(ink); ink[np.isin(lb, np.nonzero(st[:, 4] < 60)[0])] = 0
    out = []
    # ---- shadow: a few big patches, each one direction of parallel strokes
    D = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 20); used = np.zeros_like(ink)
    gx, gy = (cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32), cv2.CV_32F, *d) for d in ((1, 0), (0, 1)))
    c2, s2 = cv2.GaussianBlur(gx * gx - gy * gy, (0, 0), 30), cv2.GaussianBlur(2 * gx * gy, (0, 0), 30)
    for lo, lev in ((.5, 3),):
        m = cv2.morphologyEx(cv2.morphologyEx((D > lo).astype(np.uint8), cv2.MORPH_OPEN, K(31)), cv2.MORPH_CLOSE, K(41)); used |= m
        for p in polys(cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST), 5, .8)[:8]:
            x, y = p.representative_point().coords[0]; a = (math.degrees(math.atan2(s2[int(min(H - 1, y * U)) * 2, int(min(W - 1, x * U)) * 2], c2[int(min(H - 1, y * U)) * 2, int(min(W - 1, x * U)) * 2])) / 2 + 90) % 180
            a = min((65, 90, 115, 10), key=lambda z: abs((z - a + 90) % 180 - 90))          # a hand keeps to a few comfortable angles
            i = float(I[int(min(H - 1, y * U)) * 2, int(min(W - 1, x * U)) * 2]); out.append((p.area ** .5 * (.35 + i) * 1.3, f"hatch {a} {lev} {ints(p.exterior.coords[:-1])}"))
    # ---- lines: long and important first, small marks only where the eye should land
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    for c in join(chains(skeletonize(ink > 0).astype(np.uint8), 7)):
        L = np.hypot(*np.diff(c, axis=0).T).sum() / q; mid = c[len(c) // 2]; i = float(I[c[:, 1], c[:, 0]].mean()); inside = used[c[:, 1], c[:, 0]].mean()
        if L < 1.3 or (inside > .8 and math.dist(c[0], c[-1]) < q * L * .6) or L < 3.5 * (1 - i): continue
        w = 2 * float(np.median(dt[c[:, 1], c[:, 0]])) / q; s = smooth(c, 6); s = cv2.approxPolyDP(s.astype(np.float32)[:, None], q * .2, False)[:, 0] / q
        if len(s) < 2: continue
        wt = min(4, max(1, (1 if w < .2 else 2 if w < .42 else 3) + (1 if i > .7 and L > 7 else 0) - (1 if i < .35 else 0)))
        straight = math.dist(s[0], s[-1]) > .97 * L
        out.append((min(L, 22) ** .5 * (.1 + i) ** 1.7, f"{'line' if straight and L > 6 else 'curve'} {wt} {ints(s)}"))
    return [c for _, c in sorted(out, key=lambda z: -z[0])]
def draw(ms, minutes, seed=1):
    keep = []                                            # draw first, shade after: a third of the time at most
    for kind, share in ((False, .87), (True, .13)):
        dry = inkpen.Page(seed, dry=True)
        for c in ms:
            if c.startswith("hatch") != kind: continue
            t = dry.seconds; dry.run(c)
            if dry.seconds > minutes * 60 * share:
                if kind: dry.seconds = t; continue       # that shadow is too big for the time left, try a smaller one
                break
            keep.append(c)
    keep.sort(key=lambda c: c.startswith("hatch")); p = inkpen.Page(seed); bad = p.run("\n".join(keep)); assert not bad, bad[:2]
    return p, keep
if __name__ == "__main__":
    os.makedirs("loose", exist_ok=True)
    for a in sys.argv[2:]:
        n, k = a.split(":"); P = json.load(open(f"plans/auto/{n}.json")); ms = marks(f"flux/{n}-plan-{k}.png", P[int(k) % len(P)])
        for m in sys.argv[1].split(","):
            p, keep = draw(ms, float(m)); p.save(f"loose/{n}-{m}min.png"); open(f"loose/{n}-{m}min.txt", "w").write("\n".join(keep) + "\n")
            print(n[:22], m, "min:", sum(c[0] != "h" for c in keep), "lines", sum(c[0] == "h" for c in keep), "patches of", len(ms), f"{p.seconds / 60:.1f} min", len("\n".join(keep)), "chars", flush=True)
