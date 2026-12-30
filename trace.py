"""Photo -> pen code. trace.py photo.jpg [...]  writes traces/<name>.py and .png"""
import sys, os, re, math, numpy as np, cv2, torch
from PIL import Image
from shapely.geometry import Polygon, box
from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation, AutoModelForDepthEstimation
import inkpen
from tinker_cookbook.tokenizer_utils import get_tokenizer
U = 8; W, H = 100 * U, 133 * U
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
SEG, DEP = "nvidia/segformer-b2-finetuned-ade-512-512", "depth-anything/Depth-Anything-V2-Small-hf"
# ADE20K ids
SKY = [2]; VEG = [4, 9, 17, 29, 66, 72]; GROUND = [3, 6, 11, 13, 46, 52, 53, 54, 59, 94, 121]; PERSON = [12]

def load():
    return (AutoImageProcessor.from_pretrained(SEG), AutoModelForSemanticSegmentation.from_pretrained(SEG).to(DEV).eval(),
            AutoImageProcessor.from_pretrained(DEP), AutoModelForDepthEstimation.from_pretrained(DEP).to(DEV).eval())

def crop(im):
    w, h = im.size; r = W / H
    if w / h > r: k = int(h * r); im = im.crop(((w - k) // 2, 0, (w - k) // 2 + k, h))
    else: k = int(w / r); y = int((h - k) * .35); im = im.crop((0, y, w, y + k))
    return im.resize((W, H), Image.LANCZOS)

f1 = lambda v: ("%.1f" % v).rstrip("0").rstrip(".") or "0"
def P(pts): return "[" + ",".join(f"({f1(x)},{f1(y)})" for x, y in pts) + "]"

def polys(mask, min_area, eps=.55):
    """Mask -> hole-free simplified polygons in page units."""
    cs, hi = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); out = []
    if hi is None: return out
    for i, c in enumerate(cs):
        if hi[0][i][3] >= 0 or len(c) < 8: continue
        holes = []; j = hi[0][i][2]
        while j >= 0:
            if cv2.contourArea(cs[j]) / U**2 > 1.5: holes.append(cs[j][:, 0] / U)
            j = hi[0][j][0]
        todo = [Polygon(c[:, 0] / U, holes).buffer(0)]
        while todo:
            g = todo.pop()
            for q in getattr(g, "geoms", [g]):
                if q.geom_type != "Polygon" or q.area < min_area: continue
                if q.interiors:   # cut through the hole so no polygon needs one
                    x = q.interiors[0].centroid.x; x0, y0, x1, y1 = q.bounds
                    todo += [q.intersection(box(x0 - 1, y0 - 1, x, y1 + 1)), q.intersection(box(x, y0 - 1, x1 + 1, y1 + 1))]; continue
                s = q.simplify(eps)
                if s.geom_type == "Polygon" and s.area >= min_area: out.append(s)
    return sorted(out, key=lambda q: -q.area)

def chains(edge, minlen):
    """Walk thin edges into ordered pixel chains."""
    pts = set(map(tuple, np.argwhere(edge > 0))); out = []
    N = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    while pts:
        s = pts.pop(); ch = [s]
        for end in (0, 1):
            cur, d = s, None
            while True:
                nb = [(cur[0] + a, cur[1] + b) for a, b in N if (cur[0] + a, cur[1] + b) in pts]
                if not nb: break
                if d is not None: nb.sort(key=lambda n: -((n[0] - cur[0]) * d[0] + (n[1] - cur[1]) * d[1]))
                n = nb[0]; pts.discard(n); ch.append(n) if end == 0 else ch.insert(0, n)
                k = ch[-6:] if end == 0 else ch[:6][::-1]; d = (k[-1][0] - k[0][0], k[-1][1] - k[0][1]); cur = n
        if len(ch) >= minlen: out.append(np.array(ch)[:, ::-1])
    return out

def merge(segs):
    """Join collinear, nearby line segments."""
    segs = sorted(segs, key=lambda s: -math.dist(s[:2], s[2:])); out = []
    for s in segs:
        a = math.atan2(s[3] - s[1], s[2] - s[0]) % math.pi; done = False
        for k, o in enumerate(out):
            b = math.atan2(o[3] - o[1], o[2] - o[0]) % math.pi; d = abs(a - b); d = min(d, math.pi - d)
            if d > .06: continue
            u = np.array([math.cos(b), math.sin(b)]); n = np.array([-u[1], u[0]]); o0 = np.array(o[:2])
            pa, pb = np.array(s[:2]) - o0, np.array(s[2:]) - o0
            if max(abs(pa @ n), abs(pb @ n)) > .55: continue
            L = np.array([0, (np.array(o[2:]) - o0) @ u]); t = np.array([pa @ u, pb @ u])
            if t.min() - L.max() > 1.2 or L.min() - t.max() > 1.2: continue
            lo, hi = min(L.min(), t.min()), max(L.max(), t.max())
            out[k] = (*(o0 + u * lo), *(o0 + u * hi)); done = True; break
        if not done: out.append(tuple(s))
    return out

def ints(pts): return " ".join(f"{int(round(np.clip(x, 0, 100) * 3))} {int(round(np.clip(y, 0, 133) * 3))}" for x, y in pts)

def surfaces(im, key, cls, lab):
    """Label map: SAM surfaces, with big ones split into light and shadow planes."""
    from regions import regions
    L = np.zeros((H, W), np.int32); n = 1
    for m in sorted(regions(im, key), key=lambda m: -m.sum()):
        if m.sum() > 25 * U: L[m] = n; n += 1
    L[(cls == 1) | (cls == 2)] = -1; nsam = n
    for i in range(0, n):
        m = L == i
        if m.sum() < .05 * W * H: continue
        z = np.float32(lab[m]); z[:, 1:] *= .7
        _, lb, _ = cv2.kmeans(z[::7], 3, None, (3, 20, .5), 2, cv2.KMEANS_PP_CENTERS); C = np.array([z[::7][lb[:, 0] == j].mean(0) for j in range(3)])
        k = np.zeros((H, W), np.uint8); k[m] = 1 + np.argmin(((z[:, None] - C) ** 2).sum(-1), 1)
        k = cv2.medianBlur(cv2.resize(k, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST), 13); k = cv2.resize(k, (W, H), interpolation=cv2.INTER_NEAREST)
        for j in (1, 2, 3):
            c, cc, st, _ = cv2.connectedComponentsWithStats(((k == j) & m).astype(np.uint8))
            for q in range(1, c):
                if st[q, 4] > 5 * U * U: L[cc == q] = n; n += 1
    return L, nsam

def trace(path, M, nlines=75):
    im = crop(Image.open(path).convert("RGB")); a = np.array(im); key = os.path.splitext(os.path.basename(path))[0]
    with torch.no_grad():
        lo = M[1](**M[0](images=im, return_tensors="pt").to(DEV)).logits
        seg = torch.nn.functional.interpolate(lo, (H, W), mode="bilinear").argmax(1)[0].cpu().numpy()
        dep = M[3](**M[2](images=im, return_tensors="pt").to(DEV)).predicted_depth
        dep = torch.nn.functional.interpolate(dep[None], (H, W), mode="bilinear")[0, 0].cpu().numpy()
    dep = (dep - dep.min()) / (np.ptp(dep) + 1e-6); K = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    cls = np.zeros((H, W), np.uint8)
    for v, ids in ((1, SKY), (2, VEG), (3, GROUND), (4, PERSON)): cls[np.isin(seg, ids)] = v
    cls = cv2.medianBlur(cls, 9); ns = cls != 1
    if ns.sum() < 1000: return None
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); sm = cv2.createCLAHE(1.6, (3, 4)).apply(cv2.bilateralFilter(g, 9, 45, 9))
    lab = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2LAB), (0, 0), U * .9); tone = lab[..., 0].astype(np.float32)
    lo_, hi_ = np.percentile(tone[ns], (4, 94)); T = np.clip((tone - lo_) / (hi_ - lo_ + 1), 0, 1)
    tex = cv2.GaussianBlur(np.abs(g.astype(np.float32) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 6)), (0, 0), 8)
    S_, nsam = surfaces(im, key, cls, lab)
    sg = cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(sm, (0, 0), 1.0))[0]
    sg = [] if sg is None else [tuple(s / U) for s in np.asarray(sg).reshape(-1, 4) if math.dist(s[:2], s[2:]) > 1.1 * U]
    f0 = cv2.GaussianBlur(sm, (0, 0), 1.6).astype(np.float32); em = cv2.dilate(np.hypot(cv2.Sobel(f0, cv2.CV_32F, 1, 0), cv2.Sobel(f0, cv2.CV_32F, 0, 1)), K(9))
    real = (cv2.dilate(cv2.Canny(f0.astype(np.uint8), 30, 80), K(9)) > 0).astype(np.uint8)
    fills, lines = [], []; used = np.zeros((H, W), np.uint8); G = np.zeros((7, 5)); cell = lambda x, y: (min(6, int(y / 19.1)), min(4, int(x / 20.1)))
    dg = np.hypot(cv2.Sobel(dep, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(dep, cv2.CV_32F, 0, 1, ksize=5)).astype(np.float32); dg = cv2.dilate(dg, K(9)); dg = np.clip(dg / (np.percentile(dg, 97) + 1e-6), 0, 1.5)
    skyd = cv2.dilate((cls == 1).astype(np.uint8), K(9)); veg = cv2.dilate((cls == 2).astype(np.uint8), K(7))
    def along(m, s, n=14):
        t = np.linspace(0, 1, n); x = np.clip((s[0] + (s[2] - s[0]) * t) * U, 0, W - 1).astype(int); y = np.clip((s[1] + (s[3] - s[1]) * t) * U, 0, H - 1).astype(int); return float(m[y, x].mean())
    def mark(p):
        cv2.polylines(used, [(np.array(p) * U).astype(np.int32)], False, 1, 11)
        for x, y in p: G[cell(min(99, max(0, x)), min(132, max(0, y)))] += 1
    # ---- skyline first, as one confident contour
    sky_out = []
    for c in cv2.findContours(cv2.morphologyEx(ns.astype(np.uint8), cv2.MORPH_OPEN, K(5)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0]
        if len(c) < 12 * U: continue
        good = np.array([3 < x < W - 4 and 3 < y < H - 4 and not veg[y, x] for x, y in c])
        if good.all(): runs = [c]
        else: c, good = np.roll(c, -int(np.argmin(good)), 0), np.roll(good, -int(np.argmin(good))); runs = [c[k] for k in np.split(np.arange(len(c)), np.nonzero(np.diff(good.astype(int)))[0] + 1) if good[k[0]]]
        for r in runs:
            if len(r) < 2.5 * U: continue
            q = cv2.approxPolyDP(r.astype(np.int32)[:, None], U * .45, False)[:, 0] / U
            if len(q) > 1: sky_out.append(f"line 3 {ints(q)}"); mark([tuple(z) for z in q])
    # ---- one decision per surface: how dark, which way the strokes run
    page = W * H; ids, cnt = np.unique(S_[S_ >= 0], return_counts=True)
    for i, n in sorted(zip(ids, cnt), key=lambda z: -z[1]):
        if n < .7 * U * U: continue
        m = S_ == i; mu = m.astype(np.uint8); area = n / U**2; c = np.bincount(cls[m], minlength=5).argmax(); t = float(np.median(T[m]))
        ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 20, max(0, xs.min() - 20), xs.max() + 20
        ring = np.zeros_like(m); ring[y0:y1, x0:x1] = (cv2.dilate(mu[y0:y1, x0:x1], K(19)) > 0) & ~m[y0:y1, x0:x1] & ns[y0:y1, x0:x1]
        dt = t - (float(np.median(T[ring])) if ring.sum() > 50 else t)
        lev = int(np.digitize(t, [.1, .22, .38, .54, .74])); lev = 5 - lev
        if area < 250 and dt < -.1: lev += 1 + (dt < -.25)
        if dt > .12: lev -= 1
        lev = int(np.clip(lev, 0, 5 if area < 260 else 3))
        if c == 3: lev = min(lev, 2)
        # stroke direction follows the surface
        inside = [s for s in sg if m[min(H - 1, int((s[1] + s[3]) / 2 * U)), min(W - 1, int((s[0] + s[2]) / 2 * U))]]
        hist = np.zeros(18)
        for s in inside: hist[int((math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180) // 10)] += math.dist(s[:2], s[2:])
        if c == 3: ang = 2
        else:
            hist[[0, 1, 16, 17]] = 0; j = int(hist.argmax()); ang = j * 10 + 5 if hist[j] > 6 and hist[j] > .3 * hist.sum() else 78 if area > 25 else 62
        ps = polys(cv2.morphologyEx(mu, cv2.MORPH_OPEN, K(5)), .7, .5 if area > 20 else .3)[:4]
        for q in ps:
            pts = list(q.exterior.coords[:-1])
            if lev: fills.append(f"hatch {ang} {lev} {ints(pts)}")
            if c == 0 and q.area > 60 and lev <= 2 and float(np.median(tex[m])) > 5.5:
                inn = q.buffer(-1.5).simplify(1.2); inn = max(getattr(inn, "geoms", [inn]), key=lambda z: z.area)
                if inn.area > 30: fills.append(f"stones {int(np.clip(5 + 9 * float(np.median(dep[m])), 6, 13))} {ints(inn.exterior.coords[:-1])}")
            # inside big surfaces, the deepest shadow gets a second pass
            if q.area > 60 and lev < 4:
                mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [(np.array(pts) * U).astype(np.int32)], 1)
                b = cv2.morphologyEx((mk & m & (T < t - .13)).astype(np.uint8), cv2.MORPH_OPEN, K(11)); b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, K(15))
                for z in polys(b, 3, .7)[:5]: fills.append(f"hatch {(ang + 12) % 180} {min(5, lev + 2)} {ints(z.exterior.coords[:-1])}")
            # outline, skipping sides already drawn
            run = []
            for u, v in zip(pts, pts[1:] + pts[:1]):
                sd = (*u, *v); edge = min(u[0], v[0]) < .6 and max(u[0], v[0]) < .6 or min(u[0], v[0]) > 99.2 or min(u[1], v[1]) > 132.2 or max(u[1], v[1]) < .6
                if edge or along(used, sd) > .5 or along(veg, sd) > .6 or (along(skyd, sd) < .5 and (i >= nsam or along(real, sd) < .55)):
                    if len(run) > 1: lines.append(run)
                    run = []
                else: run = (run or [u]) + [v]
            if len(run) > 1: lines.append(run)
            for r in lines[-4:]: mark(r)
    out = sky_out
    lines = sorted(lines, key=lambda r: -sum(math.dist(u, v) for u, v in zip(r, r[1:])))[:70]
    heavy = 0
    for r in lines:
        ln = sum(math.dist(u, v) for u, v in zip(r, r[1:]))
        if ln < 1.5: continue
        d = np.mean([along(dg, (*u, *v)) for u, v in zip(r, r[1:])]); sk = np.mean([along(skyd, (*u, *v)) for u, v in zip(r, r[1:])])
        w = 2 if ln > 5 else 1
        if sk > .5 or d > .8: w = 3
        if d > 1.05 and ln > 10 and heavy < 6: w = 4; heavy += 1
        out.append(f"line {w} {ints(r)}")
    # ---- detail lines, shared out so no part of the building is left empty
    ok = cv2.erode(np.isin(cls, (0, 3, 4)).astype(np.uint8), K(5)); f = cv2.GaussianBlur(sm, (0, 0), 1.3).astype(np.float32); mag = np.hypot(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
    cand = [s for s in merge(merge(sg)) if along(ok, s) > .6 and math.dist(s[:2], s[2:]) > 2]
    sc = np.array([min(30, math.dist(s[:2], s[2:])) ** .7 * (along(mag, s) / 60 + along(dg, s)) for s in cand]); cl = [cell((s[0] + s[2]) / 2, (s[1] + s[3]) / 2) for s in cand]; k = 0
    while k < nlines and len(cand) and sc.max() > 0:
        j = int(np.argmax(sc / np.array([1 + .22 * G[c] for c in cl]))); s = cand[j]; good = sc[j] > 0; sc[j] = -1
        if not good: break
        if along(used, s, 24) > .45: continue
        out.append(f"line {2 if math.dist(s[:2], s[2:]) > 12 else 1} {ints([s[:2], s[2:]])}"); mark([s[:2], s[2:]]); k += 1
    # ---- planting
    for q in polys(cv2.morphologyEx(((cls == 2) & (seg != 9)).astype(np.uint8), cv2.MORPH_OPEN, K(13)), 8, 1.2)[:7]:
        mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [(np.array(q.exterior.coords) * U).astype(np.int32)], 1)
        fills.append(f"ivy {int(np.clip(round(4.5 - 4 * float(T[mk > 0].mean())), 1, 4))} {ints(q.exterior.coords[:-1])}")
    gr = cv2.morphologyEx((seg == 9).astype(np.uint8), cv2.MORPH_OPEN, K(13)); r = np.random.default_rng(0)
    for q in polys(gr, 15, 1.5)[:3]:
        x0, y0, x1, y1 = q.bounds
        for _ in range(int(min(12, 2 + q.area / 90))):
            x, y = r.uniform(x0, x1), r.uniform(y0 + 1, y1); w = r.uniform(4, 11)
            if q.contains(box(x - .2, y - .2, x + .2, y + .2)): fills.append(f"grass {int(5 + 10 * (y / 133) ** 2)} {ints([(x, y), (min(x + w, x1), y + r.uniform(-.6, .6))])}")
    return im, cls, "\n".join(fills + out)

def draw(code, png, seed=1):
    p = inkpen.Page(seed); bad = p.run(code); p.save(png); assert not bad, bad[:3]; return p.strokes

if __name__ == "__main__":
    os.makedirs("traces", exist_ok=True); M = load(); T = get_tokenizer("thinkingmachines/Inkling-2-Mini")
    for f in sys.argv[1:]:
        n = os.path.splitext(os.path.basename(f))[0]; r = trace(f, M)
        if not r: print(n, "skipped: mostly sky"); continue
        im, cls, code = r; open(f"traces/{n}.txt", "w").write(code + "\n"); k = draw(code, f"traces/{n}.png")
        out = Image.open(f"traces/{n}.png").convert("RGB").resize((W, H), Image.LANCZOS); pair = Image.new("RGB", (W * 2, H)); pair.paste(im, (0, 0)); pair.paste(out, (W, 0)); pair.save(f"traces/{n}-pair.png")
        print(f"{n}: {code.count(chr(10)) + 1} calls, {k} strokes, {len(T.encode(code))} tokens")
