"""A1/A2 icin Turkce metin topla.

- taze: Turkce Vikipedi'de 1-12 Aralik 2026 arasinda OLUSTURULAN maddeler
  (modellerin egitiminde gorulmus olamaz).
- edebi: Vikikaynak'tan Omer Seyfettin oykuleri (kamu mali).
Cikti: data/metin_taze.jsonl, data/metin_edebi.jsonl
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

VERI = Path(__file__).resolve().parent.parent / "data"
VERI.mkdir(exist_ok=True)
UA = {"User-Agent": "research-script/0.1 (python-urllib)"}


def api(site, **p):
    """Istekler arasi 4 sn; 429 gelirse Retry-After kadar beklenir."""
    p.update(format="json", formatversion="2")
    url = f"https://{site}/w/api.php?" + urllib.parse.urlencode(p)
    for deneme in range(6):
        time.sleep(4)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            time.sleep(int(e.headers.get("Retry-After", "30")) + 15 * deneme)
        except Exception:  # noqa
            time.sleep(10)
    raise RuntimeError(url)


def metinler(site, basliklar, hedef=None, en_az=2500):
    """Tam metin istekleri tek tek ve yavas yapilir (hiz siniri)."""
    out = {}
    for b in basliklar:
        try:
            d = api(site, action="query", prop="extracts", explaintext="1",
                    exsectionformat="plain", titles=b)
        except RuntimeError:
            time.sleep(10)
            continue
        for s in d.get("query", {}).get("pages", []):
            if s.get("extract"):
                out[s["title"]] = s["extract"]
        if hedef and sum(len(v) >= en_az for v in out.values()) >= hedef:
            break
    return out


def taze(hedef=100, en_az=2500):
    yeni, devam = [], {}
    while len(yeni) < 3000:
        d = api("tr.wikipedia.org", action="query", list="recentchanges", rctype="new",
                rcnamespace="0", rcshow="!redirect|!bot", rclimit="500", rcprop="title|timestamp|sizes",
                rcstart="2026-12-12T23:59:59Z", rcend="2026-12-01T00:00:00Z", **devam)
        yeni += [r for r in d["query"]["recentchanges"]]
        if "continue" not in d:
            break
        devam = d["continue"]
    # olusturuldugunda buyuk olan maddeler (cogu ceviri degil ozgun/uzun icerik)
    yeni = sorted({r["title"]: r for r in yeni}.values(), key=lambda r: -r.get("newlen", 0))
    aday = [r["title"] for r in yeni if r.get("newlen", 0) > 6000][:hedef * 3]
    m = metinler("tr.wikipedia.org", aday, hedef, en_az)
    kayit = []
    for b in aday:
        t = m.get(b, "")
        if len(t) >= en_az:
            kayit.append({"baslik": b, "metin": t[:4000]})
        if len(kayit) >= hedef:
            break
    return kayit


def edebi():
    d = api("tr.wikisource.org", action="query", list="categorymembers",
            cmtitle="Kategori:Ömer Seyfettin", cmlimit="200", cmnamespace="0")
    b = [x["title"] for x in d["query"].get("categorymembers", [])]
    if not b:
        d = api("tr.wikisource.org", action="query", list="search", srsearch="Ömer Seyfettin", srlimit="50")
        b = [x["title"] for x in d["query"]["search"]]
    m = metinler("tr.wikisource.org", b)
    return [{"baslik": k, "metin": v[:4000]} for k, v in m.items() if len(v) >= 2500][:60]


if __name__ == "__main__":
    time.sleep(90)
    for ad, f in [("taze", taze), ("edebi", edebi)]:
        k = f()
        with open(VERI / f"metin_{ad}.jsonl", "w", encoding="utf-8") as fh:
            for x in k:
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(ad, len(k), "madde,", sum(len(x["metin"]) for x in k), "karakter")
        print("  ornek basliklar:", [x["baslik"] for x in k[:8]])
