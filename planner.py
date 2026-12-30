"""Ask Inkling for composition plans. planner.py N name [name ...]  -> plans/auto/<name>.json (list of plans)"""
import sys, os, json, re, asyncio, tinker
from PIL import Image, ImageDraw
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.messages import ImagePart, TextPart, Message
from tinker_cookbook.supervised.data import conversation_to_datums
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ASK = """You are an urban sketcher about to draw this photo in black pen in ten minutes. You cannot draw everything, so decide what the drawing is about.
Choose the one thing the eye should land on, what supports it, and what to barely suggest or leave out. Things like lampposts, signs, drainpipes, bins, cables, cars and blank walls are rarely the subject, even when they are dark, large or close.
Reply with only JSON:
{"story": "one short plain sentence", "look": [["name", x0, y0, x1, y1, importance], ...], "skip": [["name", x0, y0, x1, y1], ...]}
Boxes are on a page where the top left is 0,0 and the bottom right is 1000,1000. x is across, y is down. Importance is 0 to 10. Give 3 to 7 look boxes, from background to foreground: start with the quiet areas and end with the focal point. Exactly one or two boxes score 9 or 10. Boxes must fit tightly around what they name. skip may be empty."""

def clean(txt):
    m = re.search(r"\{.*\}", txt, re.S); d = json.loads(m[0]); look = [[0, 0, 300, 400, 2]]
    q = lambda b: [round(min(1000, max(0, float(b[0]))) * .3), round(min(1000, max(0, float(b[1]))) * .4), round(min(1000, max(0, float(b[2]))) * .3), round(min(1000, max(0, float(b[3]))) * .4)]
    flat = lambda e: [e[0]] + (list(e[1]) + list(e[2:]) if isinstance(e[1], list) else list(e[1:]))
    for n, *b in map(flat, d["look"]):
        x = q(b)
        if x[2] - x[0] > 6 and x[3] - x[1] > 6: look.append(x + [int(min(10, max(0, float(b[4]))))])
    assert len(look) > 2 and max(l[4] for l in look) >= 8
    skip = []
    for n, *b in map(flat, d.get("skip", [])[:5]):
        x0, y0, x1, y1 = q(b)
        inside = max([max(0, min(x1, l[2]) - max(x0, l[0])) * max(0, min(y1, l[3]) - max(y0, l[1])) for l in look if l[4] >= 9] or [0])
        if 0 < (x1 - x0) * (y1 - y0) < 9000 and (inside < .5 * (x1 - x0) * (y1 - y0) or (x1 - x0) * (y1 - y0) < 2500): skip.append([x0, y0, x1, y0, x1, y1, x0, y1])   # small things only
    return dict(story=str(d["story"])[:140], look=look, skip=skip, names=[l[0] for l in d["look"]], skip_names=[str(flat(x)[0]) for x in d.get("skip", [])[:5]])

def show(im, p, f):
    im = im.resize((450, 600)); d = ImageDraw.Draw(im)
    for x0, y0, x1, y1, v in p["look"][1:]: d.rectangle([x0 * 1.5, y0 * 1.5, x1 * 1.5, y1 * 1.5], outline=(255, 255 - v * 25, 0), width=1 + v // 3); d.text((x0 * 1.5 + 4, y0 * 1.5 + 3), str(v), fill="red")
    for s in p["skip"]: d.rectangle([s[0] * 1.5, s[1] * 1.5, s[4] * 1.5, s[5] * 1.5], outline="blue", width=2)
    d.text((5, 585), p["story"], fill="white"); im.save(f)

async def main(n, names):
    from trace import crop
    sc = await tinker.ServiceClient().create_sampling_client(base_model=MODEL); R = get_default_renderer(MODEL)
    from tinker_cookbook.completers import tinker_messages_to_message_list
    from tml_renderers.tinker import token_spans_to_tinker_model_input
    async def one(name):
        im = crop(Image.open(f"photos/{name}.jpg").convert("RGB")); s = im.copy(); s.thumbnail((900, 900))
        spans, parser = R.render_for_completion(tinker_messages_to_message_list([Message(role="user", content=[ImagePart(type="image", image=s), TextPart(type="text", text=ASK)])]))
        r = await sc.sample(prompt=token_spans_to_tinker_model_input(spans), num_samples=n, sampling_params=tinker.SamplingParams(max_tokens=6000, temperature=.9, stop=R.stop()))
        good = []; err = []
        for q in r.sequences:
            txt = R.tokenizer.decode(q.tokens)
            try: good.append(clean(txt[txt.rfind('{"story"'):] if '{"story"' in txt else txt))
            except Exception as e: err.append((repr(e)[:80], len(q.tokens), txt[-200:]))
        os.makedirs("plans/auto", exist_ok=True); json.dump(good, open(f"plans/auto/{name}.json", "w"), indent=1)
        for i, p in enumerate(good[:3]): show(im, p, f"cache/{name}-plan{i}.png")
        print(f"{name}: {len(good)}/{n} usable", [p["story"] for p in good], err[:1], flush=True)
    for r in await asyncio.gather(*map(one, names), return_exceptions=True):
        if r is not None: print("failed:", repr(r)[:300])
if __name__ == "__main__": asyncio.run(main(int(sys.argv[1]), sys.argv[2:]))
