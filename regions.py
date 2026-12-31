"""Split a photo into surfaces (roof planes, walls, windows, doors) with SAM 2.1. Cached in cache/."""
import os, sys, time, numpy as np, torch, cv2
from PIL import Image
from transformers import pipeline
_g = None
def regions(im, key, grid=32):
    f = f"cache/{key}.npz"; os.makedirs("cache", exist_ok=True)
    if os.path.exists(f):
        d = np.load(f); return np.unpackbits(d["m"], axis=-1)[..., :d["w"]].astype(bool)
    global _g
    if _g is None: _g = pipeline("mask-generation", model="facebook/sam2.1-hiera-small", device="mps" if torch.backends.mps.is_available() else "cpu", dtype=torch.float32)
    o = _g(im, points_per_batch=64, points_per_crop=grid, pred_iou_thresh=.72, stability_score_thresh=.86)
    m = np.array([np.asarray(x) for x in o["masks"]]).astype(bool).reshape(-1, im.height, im.width)
    np.savez_compressed(f, m=np.packbits(m, axis=-1), w=im.width); return m
if __name__ == "__main__":
    from trace import crop
    for p in sys.argv[1:]:
        t = time.time(); k = os.path.basename(p)[:-4]; im = crop(Image.open(p).convert("RGB")); m = regions(im, k)
        r = np.random.default_rng(0); v = np.array(im) // 3
        for x in sorted(m, key=lambda x: -x.sum()): v[x] = v[x] * .4 + r.integers(40, 255, 3) * .6
        Image.fromarray(v.astype(np.uint8)).save(f"cache/{k}.png"); print(k, len(m), "surfaces", round(time.time() - t, 1), "s", flush=True)
