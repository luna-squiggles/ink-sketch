"""Photo + plan + minutes -> pen code. compose.py MINUTES[,MINUTES] name [name ...]"""
import sys, os, json, math, numpy as np, cv2, torch
from PIL import Image
from shapely.geometry import Polygon, box
import inkpen, trace as t
from trace import U, W, H, DEV, SKY, VEG, GROUND, PERSON, polys, chains, merge, ints
from regions import regions
K = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

def big_crop(im, k):
    w, h = im.size; r = W / H
    if w / h > r: q = int(h * r); im = im.crop(((w - q) // 2, 0, (w - q) // 2 + q, h))
    else: q = int(w / r); y = int((h - q) * .35); im = im.crop((0, y, w, y + q))
    return im.resize((W * k, H * k), Image.LANCZOS)

def importance(plan, focus=1.):
    I = np.zeros((H, W), np.float32); s = U / 3
    for x0, y0, x1, y1, v in plan["look"]: I[int(y0 * s):int(y1 * s), int(x0 * s):int(x1 * s)] = v / 10
    I = cv2.GaussianBlur(I, (0, 0), 2.2 * U)
    I = I ** focus                                         # above 1: a tighter focus, below 1: attention spread wider
    y, x = np.mgrid[0:H, 0:W]; e = np.minimum.reduce([x, W - x, y, H - y]) / U
    return I * (.35 + .65 * np.clip(e / 9, 0, 1))          # let the drawing fade before the paper's edge

def lsd(g, minlen):
    s = cv2.createLineSegmentDetector().detect(g)[0]
    return [] if s is None else [tuple(map(float, v)) for v in np.asarray(s).reshape(-1, 4) if math.dist(v[:2], v[2:]) > minlen]

def marks(name, M, plan, focus=1.):
    """Every mark an artist might make, each with a value. Choosing among them comes later."""
    src = f"photos/large/{name}.jpg"; src = src if os.path.exists(src) else f"photos/{name}.jpg"
    Z = 3; big = big_crop(Image.open(src).convert("RGB"), Z); im = big.resize((W, H), Image.LANCZOS); a = np.array(im); s3 = U / 3
    # leave-outs: find the object inside each box, then treat it as if the surface behind carried on
    skip = np.zeros((H, W), np.uint8); sam = regions(im, name)
    for p in plan["skip"]:
        bx = np.zeros((H, W), np.uint8); cv2.fillPoly(bx, [(np.array(p).reshape(-1, 2) * s3).astype(np.int32)], 1); bx = bx > 0
        hit = [m for m in sam if (m & bx).sum() > .75 * m.sum() and m.sum() > .06 * bx.sum()]
        skip |= (np.any(hit, 0) if hit else bx).astype(np.uint8)
    skip = cv2.dilate(skip, K(9)) if skip.any() else skip
    def carry_on(S):
        if skip.any():
            _, lb = cv2.distanceTransformWithLabels(skip, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            src_ = np.zeros(lb.max() + 1, S.dtype); src_[lb[skip == 0]] = S[skip == 0]; S[skip > 0] = src_[lb[skip > 0]]
        return S
    I = importance(plan, focus)
    with torch.no_grad():
        seg = torch.nn.functional.interpolate(M[1](**M[0](images=im, return_tensors="pt").to(DEV)).logits, (H, W), mode="bilinear").argmax(1)[0].cpu().numpy()
        dep = torch.nn.functional.interpolate(M[3](**M[2](images=im, return_tensors="pt").to(DEV)).predicted_depth[None], (H, W), mode="bilinear")[0, 0].cpu().numpy()
    dep = (dep - dep.min()) / (np.ptp(dep) + 1e-6)
    cls = np.zeros((H, W), np.uint8)
    for v, ids in ((1, SKY), (2, VEG), (3, GROUND), (4, PERSON)): cls[np.isin(seg, ids)] = v
    cls = cv2.medianBlur(cls, 9); ns = cls != 1
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); sm = cv2.createCLAHE(1.6, (3, 4)).apply(cv2.bilateralFilter(g, 9, 45, 9))
    lab = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2LAB), (0, 0), U * .5); tone = lab[..., 0].astype(np.float32)
    lo, hi = np.percentile(tone[ns], (4, 94)); T = np.clip((tone - lo) / (hi - lo + 1), 0, 1)
    tex = cv2.GaussianBlur(np.abs(g.astype(np.float32) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 6)), (0, 0), 8)
    S, nsam = t.surfaces(im, name, cls, lab); S = carry_on(S); sg = [tuple(v / U for v in q) for q in lsd(cv2.GaussianBlur(sm, (0, 0), 1.), 1.1 * U)]
    # ---- look closer at the focal areas: finer surfaces, lines and curves
    fine, curves, objs = [], [], list(sam); n = int(S.max()) + 1000; focal = set()
    for j, (x0, y0, x1, y1, v) in enumerate(plan["look"]):
        if v < 8 or sum(q[4] >= 8 for q in plan['look'][j + 1:]) >= 2: continue
        b = [int(max(0, x0 - 4) * s3), int(max(0, y0 - 4) * s3), min(W, int(min(300, x1 + 4) * s3)), min(H, int(min(400, y1 + 4) * s3))]
        c = big.crop([q * Z for q in b]); c.thumbnail((900, 900), Image.LANCZOS); f = c.width / (b[2] - b[0])
        for m in sorted(regions(c, f"{name}_f{j}_{x0}_{y0}_{x1}_{y1}", 18), key=lambda m: -m.sum()):
            m = cv2.resize(m.astype(np.uint8), (b[2] - b[0], b[3] - b[1]), interpolation=cv2.INTER_AREA) > 0
            if not .3 * U * U < m.sum() < .12 * m.size: continue
            if m.sum() > 3 * U * U: o = np.zeros((H, W), bool); o[b[1]:b[3], b[0]:b[2]] = m; objs.append(o)
            v_ = S[b[1]:b[3], b[0]:b[2]]; q = m & (v_ >= 0)
            if q.sum() > .25 * U * U: v_[q] = n; focal.add(n); n += 1
        cg = cv2.createCLAHE(2., (4, 4)).apply(cv2.bilateralFilter(cv2.cvtColor(np.array(c), cv2.COLOR_RGB2GRAY), 9, 40, 9)); back = lambda x, y: ((x / f + b[0]) / U, (y / f + b[1]) / U)
        fine += [(*back(*q[:2]), *back(*q[2:])) for q in lsd(cv2.GaussianBlur(cg, (0, 0), 1.2), .9 * U * f)]
        for ch in chains(cv2.Canny(cv2.GaussianBlur(cg, (0, 0), 2.), 45, 120), int(2.2 * U * f)):
            q = cv2.approxPolyDP(ch.astype(np.int32)[:, None], U * f * .22, False)[:, 0]
            if 3 <= len(q) <= 14: curves.append([back(*z) for z in q])
    S = carry_on(S)
    at = lambda m, x, y: m[min(H - 1, max(0, int(y * U))), min(W - 1, max(0, int(x * U)))]
    def along(m, s, n=14):
        u = np.linspace(0, 1, n); return float(m[np.clip((s[1] + (s[3] - s[1]) * u) * U, 0, H - 1).astype(int), np.clip((s[0] + (s[2] - s[0]) * u) * U, 0, W - 1).astype(int)].mean())
    path = lambda m, r: float(np.average([along(m, (*u, *v)) for u, v in zip(r, r[1:])], weights=[math.dist(u, v) + 1e-6 for u, v in zip(r, r[1:])]))
    ln = lambda r: sum(math.dist(u, v) for u, v in zip(r, r[1:]))
    used = np.zeros((H, W), np.uint8); mark = lambda r, w=9: cv2.polylines(used, [(np.array(r) * U).astype(np.int32)], False, 1, w)
    dg = np.hypot(cv2.Sobel(dep, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(dep, cv2.CV_32F, 0, 1, ksize=5)).astype(np.float32); dg = np.clip(cv2.dilate(dg, K(9)) / (np.percentile(dg, 97) + 1e-6), 0, 1.5)
    real = (cv2.dilate(cv2.Canny(cv2.GaussianBlur(sm, (0, 0), 1.6), 30, 80), K(9)) > 0).astype(np.uint8); skyd = cv2.dilate((cls == 1).astype(np.uint8), K(9)); veg = cv2.dilate((cls == 2).astype(np.uint8), K(7))
    clear = lambda r: path(skip, r) < .35
    sg = [q for q in sg if along(skip, q) < .35]; fine = [q for q in fine if along(skip, q) < .35]; curves = [q for q in curves if clear(q)]
    out = []                                              # (value, layer, code)
    # weight comes from the plan, never from the photo's own contrast
    weight = lambda i, outline: (3 if i > .55 else 2 if i > .28 else 1) if outline else (2 if i > .6 else 1)
    # ---- big shapes against the sky
    for c in cv2.findContours(cv2.morphologyEx(ns.astype(np.uint8), cv2.MORPH_OPEN, K(5)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        c = c[:, 0]
        if len(c) < 12 * U: continue
        ok = np.array([3 < x < W - 4 and 3 < y < H - 4 and not veg[y, x] for x, y in c]); k0 = int(np.argmin(ok))
        runs = [c] if ok.all() else [q for q, o in ((np.roll(c, -k0, 0)[k], np.roll(ok, -k0)[k[0]]) for k in np.split(np.arange(len(c)), np.nonzero(np.diff(np.roll(ok, -k0).astype(int)))[0] + 1)) if o]
        for r in runs:
            if len(r) < 2.5 * U: continue
            q = [tuple(z) for z in cv2.approxPolyDP(r.astype(np.int32)[:, None], U * .3, False)[:, 0] / U]
            while len(q) > 1:                             # change weight where importance changes
                e = 1; w0 = weight(path(I, q[:2]), 1)
                while e < len(q) - 1 and weight(path(I, q[e:e + 2]), 1) == w0: e += 1
                r_ = q[:e + 1]; i = path(I, r_); mark(r_); (i < .07 or not clear(r_)) or out.append((1.5 + 7 * i, 2, f"line {w0} {ints(r_)}")); q = q[e:]
    # ---- the outline of every object, biggest first
    for m in sorted(objs, key=lambda m: -m.sum()):
        if not 4 * U * U < m.sum() < .7 * W * H: continue
        m_ = cv2.morphologyEx(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3), cv2.MORPH_OPEN, K(5)) > .5
        for c in cv2.findContours(m_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < 4 * U * U: continue
            q = [tuple(z) for z in cv2.approxPolyDP(c, U * (.28 if m.sum() < 900 * U * U else .4), True)[:, 0] / U]; run, rs = [], []
            for u, v in zip(q, q[1:] + q[:1]):
                sd = (*u, *v); edge = max(u[0], v[0]) < 1 or min(u[0], v[0]) > 99 or min(u[1], v[1]) > 132 or max(u[1], v[1]) < 1
                if edge or along(used, sd) > .5 or along(veg, sd) > .6 or along(skip, sd) > .4:
                    if len(run) > 1: rs.append(run)
                    run = []
                else: run = (run or [u]) + [v]
            if len(run) > 1:
                if rs and rs[0][0] == run[-1]: rs[0] = run + rs[0][1:]
                else: rs.append(run)
            for r in rs:
                L = ln(r); i = path(I, r)
                if L < 2.5 or i < .07: continue
                mark(r); out.append((1.2 + 3.6 * i + 2.2 * min(1, L / 40), 2, f"line {weight(i, L > 14)} {ints(r)}"))
    # ---- surfaces
    ids, cnt = np.unique(S[S >= 0], return_counts=True)
    for i_, n_ in sorted(zip(ids, cnt), key=lambda z: -z[1]):
        area = n_ / U**2; isf = i_ in focal
        if area < (.3 if isf else 1.): continue
        m = S == i_; mu = m.astype(np.uint8); c = np.bincount(cls[m], minlength=5).argmax(); tv = float(np.median(T[m])); imp = float(I[m].mean())
        ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(0, ys.min() - 20), ys.max() + 20, max(0, xs.min() - 20), xs.max() + 20
        ring = np.zeros_like(m); ring[y0:y1, x0:x1] = (cv2.dilate(mu[y0:y1, x0:x1], K(19)) > 0) & ~m[y0:y1, x0:x1] & ns[y0:y1, x0:x1]
        dt = tv - (float(np.median(T[ring])) if ring.sum() > 50 else tv)
        lev = 5 - int(np.digitize(tv, [.1, .22, .38, .54, .74])) + (1 + (dt < -.25) if area < 250 and dt < -.1 else 0) - (dt > .12)
        cap = 0 if imp < .1 else 1 if imp < .27 else 2 if imp < .45 else 3 if imp < .62 else 5
        lev = int(np.clip(lev, 0, min(cap, 5 if area < 260 else 3, 2 if c == 3 else 5)))
        ins = [s for s in sg if at(m, (s[0] + s[2]) / 2, (s[1] + s[3]) / 2)]; hist = np.zeros(18)
        for s in ins: hist[int((math.degrees(math.atan2(s[3] - s[1], s[2] - s[0])) % 180) // 10)] += math.dist(s[:2], s[2:])
        hist[[0, 1, 16, 17]] = 0; j = int(hist.argmax()); ang = 2 if c == 3 else j * 10 + 5 if hist[j] > 6 and hist[j] > .3 * hist.sum() else 78 if area > 25 else 62
        for q in polys(cv2.morphologyEx(mu, cv2.MORPH_OPEN, K(3 if isf else 5)), .3 if isf else .7, .22 if isf else .5 if area > 20 else .3)[:4]:
            pts = list(q.exterior.coords[:-1])
            if lev: out.append((7 * imp * (.45 + .14 * lev) + (.8 if isf else 0) + min(.8, q.area / 500), 0, f"hatch {ang} {lev} {ints(pts)}"))
            if c == 0 and q.area > 60 and lev <= 2 and imp > .22 and float(np.median(tex[m])) > 5:
                inn = q.buffer(-1.5).simplify(1.2); inn = max(getattr(inn, "geoms", [inn]), key=lambda z: z.area)
                if inn.area > 30: out.append((5 * imp, 1, f"stones {int(np.clip(5 + 9 * float(np.median(dep[m])), 6, 12))} {ints(inn.exterior.coords[:-1])}"))
            if q.area > 40 and lev < 5 and imp > .3:      # shadow inside a big shape
                mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [(np.array(pts) * U).astype(np.int32)], 1)
                b = cv2.morphologyEx(cv2.morphologyEx((mk & m & (skip == 0) & (T < tv - .12)).astype(np.uint8), cv2.MORPH_OPEN, K(9)), cv2.MORPH_CLOSE, K(13))
                for z in polys(b, 2, .5)[:6]:
                    zi = float(I[int(z.centroid.y * U) % H, int(z.centroid.x * U) % W]); out.append((6.5 * zi, 0, f"hatch {(ang + 12) % 180} {min(cap, lev + 2)} {ints(z.exterior.coords[:-1])}"))
            run, rs = [], []
            for u, v in zip(pts, pts[1:] + pts[:1]):
                sd = (*u, *v); edge = (max(u[0], v[0]) < .6) or min(u[0], v[0]) > 99.2 or min(u[1], v[1]) > 132.2 or max(u[1], v[1]) < .6
                if edge or along(used, sd) > .5 or along(veg, sd) > .6 or (along(skyd, sd) < .5 and nsam <= i_ and not isf) or (not isf and along(real, sd) < .55):
                    if len(run) > 1: rs.append(run)
                    run = []
                else: run = (run or [u]) + [v]
            if len(run) > 1: rs.append(run)
            for r in rs:
                L = ln(r); i = path(I, r)
                if L < 1.2 or not clear(r): continue
                mark(r, 7 if isf else 9); w = weight(i, L > 14 and not isf); w = 4 if w == 3 and i > .8 and L > 18 and path(dg, r) > .9 else w
                out.append((3.2 * i + 2.4 * min(1, L / 28) + (1.2 if isf else 0), 2, f"line {w} {ints(r)}"))
    # ---- detail, mostly where the eye should land
    f0 = cv2.GaussianBlur(sm, (0, 0), 1.3).astype(np.float32); mag = np.hypot(cv2.Sobel(f0, cv2.CV_32F, 1, 0), cv2.Sobel(f0, cv2.CV_32F, 0, 1)); mag /= np.percentile(mag[ns], 95) + 1e-6
    ok = cv2.erode(np.isin(cls, (0, 3, 4)).astype(np.uint8), K(3)); G = np.zeros((14, 10))
    cand = [(s, 1.) for s in merge(merge(sg)) if math.dist(s[:2], s[2:]) > 2] + [(s, 1.25) for s in merge(fine) if math.dist(s[:2], s[2:]) > 1.1]
    sc = [min(25, math.dist(s[:2], s[2:])) ** .5 * (min(1.5, along(mag, s)) + .3) * b * along(I, s) ** 1.3 if along(ok, s) > .6 else 0 for s, b in cand]
    for j in np.argsort(sc)[::-1][:700]:
        s = cand[j][0]; i = along(I, s); L = math.dist(s[:2], s[2:]); c = (min(13, int((s[1] + s[3]) / 19.1)), min(9, int((s[0] + s[2]) / 20.1)))
        if sc[j] <= .05 or along(used, s, 24) > .4 or G[c] > 3 + 22 * i: continue
        mark([s[:2], s[2:]], 5); G[c] += 1; out.append((4.6 * i + min(1, L / 25) - .06 * G[c], 2, f"line {weight(i, 0) if L > 5 else 1} {ints([s[:2], s[2:]])}"))
    for q in sorted(curves, key=lambda q: -ln(q)):
        i = path(I, q)
        if i < .5 or path(ok, q) < .7 or path(used, q) > .4: continue
        mark(q, 5); out.append((4.4 * i + min(1, ln(q) / 15), 2, f"curve {2 if ln(q) > 7 else 1} {ints(q)}"))
    # ---- planting
    for q in polys(cv2.morphologyEx(((cls == 2) & (seg != 9)).astype(np.uint8), cv2.MORPH_OPEN, K(13)), 8, 1.2)[:7]:
        mk = np.zeros((H, W), np.uint8); cv2.fillPoly(mk, [(np.array(q.exterior.coords) * U).astype(np.int32)], 1); i = float(I[mk > 0].mean())
        out.append((2.2 + 3 * i, 0, f"ivy {int(np.clip(round(4.5 - 4 * float(T[mk > 0].mean())), 1, 1 + int(4 * i)))} {ints(q.exterior.coords[:-1])}"))
    r = np.random.default_rng(0)
    for q in polys(cv2.morphologyEx((seg == 9).astype(np.uint8), cv2.MORPH_OPEN, K(13)), 15, 1.5)[:3]:
        x0, y0, x1, y1 = q.bounds
        for _ in range(int(min(10, 2 + q.area / 90))):
            x, y, w = r.uniform(x0, x1), r.uniform(y0 + 1, y1), r.uniform(4, 11)
            if q.contains(box(x - .2, y - .2, x + .2, y + .2)): out.append((1.8, 1, f"grass {int(5 + 10 * (y / 133) ** 2)} {ints([(x, y), (min(x + w, x1), y + .4)])}"))
    return im, out

def length(c):
    v = [int(x) / 3 for x in c.split()[2:]]; p = list(zip(v[::2], v[1::2])); return sum(math.dist(a, b) for a, b in zip(p, p[1:]))

def spend(ms, minutes, plan, tone=0.):
    """Fill the time available with the most valuable marks: big shapes, then the focal point, then the rest."""
    left = minutes * 60; keep = []; hurry = float(np.clip((12 - minutes) / 9, 0, 1)); adj = []
    for v, l, c in ms:
        L = length(c)
        if c.startswith(("line", "curve")): v += hurry * (3.2 * min(1, L / 32) - (1.5 if L < 5 else .5 if L < 9 else 0)) + .8 * min(1, L / 40)
        elif c.startswith("ivy"): v += 1.2
        else: v -= hurry * 1.3
        v += tone if c.startswith(('hatch', 'ivy', 'stones')) else -.4 * tone
        adj.append((v, l, c))
    for v, l, c in sorted(adj, key=lambda z: -z[0]):
        if v < 1.1: break
        w = c.split(); k = {"hatch": 2, "ivy": 1}.get(w[0])
        while True:                                       # too slow for the time left? draw it lighter
            p = inkpen.Page(1, dry=True); p.run(" ".join(w))
            if p.seconds <= left and p.seconds <= max(18, minutes * 60 * .13): left -= p.seconds; keep.append((l, " ".join(w))); break
            if not k or int(w[k]) <= 1: 
                if w[0] == "ivy" and p.seconds <= min(left, minutes * 60 * .25): left -= p.seconds; keep.append((l, " ".join(w)))
                break
            w[k] = str(int(w[k]) - 1)
        if left < 1: break
    head = [f"time {minutes}", "story " + plan["story"]] + ["look " + " ".join(map(str, q)) for q in plan["look"]] + ["skip " + " ".join(map(str, q)) for q in plan["skip"]]
    return "\n".join(head + [c for l, c in sorted(keep, key=lambda z: z[0])]), minutes * 60 - left

if __name__ == "__main__":
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    tok = get_tokenizer("thinkingmachines/Inkling-2-Mini"); M = t.load(); os.makedirs("out", exist_ok=True)
    for n in sys.argv[2:]:
        plan = json.load(open(f"plans/{n}.json")); im, ms = marks(n, M, plan); im.resize((600, 798)).save(f"out/{n}-photo.png")
        for k in map(int, sys.argv[1].split(",")):
            code, sec = spend(ms, k, plan); p = inkpen.Page(1); bad = p.run(code); assert not bad, bad[:3]
            p.save(f"out/{n}-{k}min.png"); open(f"out/{n}-{k}min.txt", "w").write(code + "\n")
            print(f"{n} {k} min: {len(ms)} possible marks, {code.count(chr(10)) + 1} kept, {p.strokes} strokes, {sec / 60:.1f} min used, {len(tok.encode(code))} tokens", flush=True)
