"""Round 8's drawing and light map, drawn by the new hand. hand2.py UNDER_ROUND OUT_ROUND scene:minutes ..."""
import sys, os, numpy as np, cv2, skia
import sketch as K
from hand import Hand
U = 3   # hand units per sketch unit
def draw(n, minutes, d, seed=4):
    R = K.R; w, h = d['w'], d['h']; off = np.array(d['off'], float) * U; H = Hand(300, 400, seed); W_, H_ = round(w / R * U), round(h / R * U)
    lb = cv2.resize(d['lb'].astype(np.float32), (W_, H_), interpolation=cv2.INTER_NEAREST).astype(int); D = cv2.resize(d['D'].astype(np.float32), (W_, H_), interpolation=cv2.INTER_AREA)
    ink = H.ink; H.ink = lambda p, *a, **k: ink(np.asarray(p) + off, *a, **k)
    v = D[(lb > 0) & (D > 0)]; cov = {3: (.3, 0, 0), 6: (.46, .2, .06), 10: (.58, .34, .16)}[minutes]; T = [max(np.quantile(v, 1 - c), m) if c else 9 for c, m in zip(cov, (.42, .52, .6))]
    for p, ln, wd in sorted(K.lines(d['ink']), key=lambda z: -z[1]):
        if ln < (1.8 if minutes <= 3 else .9): continue
        q = np.clip((p * R).astype(int), 0, [w - 1, h - 1]); dk = float(d['near'][q[:, 1], q[:, 0]].mean()); f = float(d['F'][q[:, 1], q[:, 0]].mean())
        k = 0 if dk < .28 else int(ln > 2.2) + int(dk > .5 and ln > 2) + int(dk > .42 and ln > 7); k = max(0, k - (f < .68) - (minutes <= 3))
        if ln < 2.4: H.gesture(p * U, .8 if dk < .28 else 1., again=min(1, k)); continue
        for j in range(1 + k): H.outline(p * U + (H.r.normal(0, .45, 2) if j else 0), .78 if dk < .28 else 1.) if j == 0 or H.r.random() < .85 else None
    g = {3: 3.4, 6: 2.5, 10: 2.1}[minutes]
    for i in sorted(d['ang'], key=lambda i: -(lb == i).sum()):
        m = lb == i; A = m.sum()
        if A < 14: continue
        a = d['ang'][i]
        for l, t in enumerate(T):
            M = cv2.morphologyEx((m & (D >= t)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)); c, cl, st, _ = cv2.connectedComponentsWithStats(M)
            for j in range(1, c):
                if st[j, 4] < (12, 16, 20)[l]: continue
                H.fill((cl == j).astype(np.uint8), a + (0, H.r.uniform(4, 9), H.r.uniform(26, 38))[l], g * (1, 1, 1.15)[l], (14, 36) if A > 900 else (9, 24), wrap=l < 2, w=.88)
    return H
if __name__ == '__main__':
    u, o, *sp = sys.argv[1:]; os.makedirs(f'rounds/{o}', exist_ok=True)
    for a in sp:
        n, m = a.split(':'); H = K.build(u, n, int(m), hand=draw); H.surf.makeImageSnapshot().save(f'rounds/{o}/{n}-{m}.png', skia.kPNG); print(n, m, H.n, 'strokes', round(H.sec / 60, 1), 'min')
