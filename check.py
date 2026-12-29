"""One tiny photo -> pen code training step on the free tier. Run: uv run --env-file .env python check.py"""
import os, sys, tinker
from PIL import Image
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.messages import ImagePart, TextPart, Message
from tinker_cookbook.supervised.data import conversation_to_datums
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
img = Image.open("samples/tower.png").convert("RGB"); img.thumbnail((640, 640))
code = open("samples/tower.py").read()
def datum(with_img):
    parts = ([ImagePart(type="image", image=img)] if with_img else []) + [TextPart(type="text", text="Draw this building in pen and ink using inkpen.")]
    return conversation_to_datums([Message(role="user", content=parts), Message(role="assistant", content=code)], get_default_renderer(MODEL), None)
d, t = datum(True), datum(False)
n, m = sum(x.model_input.length for x in d), sum(x.model_input.length for x in t)
print(f"example: {n} tokens, of which image {n - m}")
if not os.environ.get("TINKER_API_KEY") and "--go" not in sys.argv: sys.exit("no key yet: offline part passed")
tc = tinker.ServiceClient().create_lora_training_client(base_model=MODEL, rank=32).result()
for i in range(3):
    f = tc.forward_backward(d, "cross_entropy"); o = tc.optim_step(tinker.AdamParams(learning_rate=2e-4))
    print("step", i, f.result().metrics); o.result()
print("photo training works")
