"""Hidden underdrawings, outlines only. under.py ROUND scene[:few|full[:seed]] ... -> rounds/ROUND/under/<scene>-<few|full>.png"""
import sys, os, time
from PIL import Image
from scenes import S
def photo(n, hide=False):
    s = S[n]; f = f"photos/{s['photo']}.jpg"; im = Image.open(f).convert("RGB"); w, h = im.size; b = s["box"]
    im = im.crop((int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)))
    if hide and s.get("hide"):                             # paint over things that should not be drawn, before the outline is made
        import numpy as np; q = np.array(im); H, W = q.shape[:2]
        for x0, y0, x1, y1 in s["hide"]:
            r = q[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]; r[:] = np.median(r.reshape(-1, 3), 0)
        im = Image.fromarray(q)
    if s.get("pad"):                                       # room at the left and right edge, so a subject the photo cuts off can be finished
        import numpy as np; l, r = (int(p * im.width) for p in s["pad"]); im = Image.fromarray(np.pad(np.array(im), ((0, 0), (l, r), (0, 0)), "edge"))
    return im
def prompt(n):
    s = S[n]; skip = f" Leave out completely: {s['skip']}." if s.get("skip") else ""
    return (f"Turn this photo into a very simple line drawing, the kind an artist makes quickly with a black pen: as few confident lines as possible. Draw only this: {s['say']}. Everything else is empty white paper.{skip} "
            "The main subject is complete, with nothing cut short. Same viewpoint, position and size as in the photo. "
            "Outlines only: no shading, no hatching, no grey, no colour, no solid black areas, no texture, no individual bricks or tiles, no fabric pattern. Slightly wobbly, imperfect hand-drawn lines. No text, no border.")
def squint(im, px, w, h):
    z = (px / im.width / im.height) ** .5; return im.resize((round(im.width * z), round(im.height * z)), Image.LANCZOS).resize((w, h), Image.BICUBIC)
if __name__ == "__main__":
    import torch; from diffusers import Flux2KleinPipeline
    r = sys.argv[1]; os.makedirs(f"rounds/{r}/under", exist_ok=True)
    p = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16).to("mps"); print("loaded", flush=True)
    for a in sys.argv[2:]:
        n, lev, k = (a.split(":") + ["", ""])[:3]
        for l in ([lev] if lev else ["few", "full", "rich"][:len(S[n]["squint"])]):
            t = time.time(); im = photo(n, True); z = (640 * 880 / im.width / im.height) ** .5; w, h = (round(v * z / 16) * 16 for v in im.size)
            p(image=squint(im, S[n]["squint"][("few", "full", "rich").index(l)], w, h), prompt=prompt(n), width=w, height=h, guidance_scale=1.0, num_inference_steps=4,
              generator=torch.Generator("cpu").manual_seed(int(k or 0))).images[0].save(f"rounds/{r}/under/{n}-{l}{'-' + k if k else ''}.png"); print(n, l, round(time.time() - t), "s", flush=True)
