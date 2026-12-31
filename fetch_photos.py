"""Search Wikimedia Commons for openly licensed building photos. Usage: fetch_photos.py "query" n [...]"""
import sys, json, re, time, io, os, urllib.request, urllib.parse, urllib.error
from PIL import Image
UA = {"User-Agent": "ink-sketch-dataset/0.1 (personal research script)"}
OK = re.compile(r"^(cc0|public domain|pd|cc by( |-)(sa )?\d|cc by-sa \d)", re.I)
def get(u):
    for t in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or t == 3: raise
            time.sleep(int(e.headers.get("Retry-After") or 0) or 10 * (t + 1))
meta = json.load(open("photos/credits.json")) if os.path.exists("photos/credits.json") else {}
import threading
lock = threading.Lock()
def search(u):
    for t in range(5):
        with lock: r = json.loads(get(u)); time.sleep(1)
        if "error" not in r: return r
        print("search error:", r["error"].get("code"), r["error"].get("info", "")[:120]); time.sleep(3 * (t + 1))
    print("gave up on", u[:150]); return {}
strip = lambda s: re.sub(r"<[^>]+>", "", s or "").strip()[:120]
def run(job):
    q, n = job
    u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(dict(action="query", format="json", generator="search", gsrsearch=f"filetype:bitmap {q}", gsrnamespace=6, gsrlimit=50, prop="imageinfo", iiprop="url|extmetadata|size|mime", iiurlwidth=1600))
    pages = sorted(search(u).get("query", {}).get("pages", {}).values(), key=lambda p: p["index"]); k = 0
    for p in pages:
        i = p["imageinfo"][0]; m = i["extmetadata"]; lic = m.get("LicenseShortName", {}).get("value", "")
        if k >= n or i["mime"] != "image/jpeg" or i["width"] < 1200 or not OK.match(lic) or not .55 < i["width"] / i["height"] < 1.4: continue
        name = f"{re.sub('[^a-z]+', '-', q.lower()).strip('-')[:24]}-{p['pageid']}.jpg"
        try: im = Image.open(io.BytesIO(get(i.get("thumburl") or i["url"]))).convert("RGB")
        except Exception as e: print("skip", p["title"], e); continue
        im.thumbnail((2000, 2000)); im.save("photos/" + name, quality=90); k += 1
        meta[name] = dict(title=p["title"], author=strip(m.get("Artist", {}).get("value")), licence=lic, page=i["descriptionurl"])
        print(name, "|", lic, "|", p["title"][:70]); time.sleep(1.5)
from concurrent.futures import ThreadPoolExecutor
try:
    with ThreadPoolExecutor(1) as ex: list(ex.map(run, zip(sys.argv[1::2], map(int, sys.argv[2::2]))))
finally:
    json.dump(meta, open("photos/credits.json", "w"), indent=1, ensure_ascii=False)
