"""Coktan secmeli testler: birkac ornekli istem, yanit harfinin olasiligi puanlanir.

Her model her soruda ayni metni gorur: baslik + 5 cozulmus ornek + soru + "Cevap:".
Sonraki belirtecin " A".." E" harfleri uzerindeki olasiligi alinir.
Ornek on eki bir kez islenir ve onbellege alinir.

Kullanim: python scripts/04_csm.py --model bilge --gorev kultur atasozu arc_tr ...
"""
import argparse
import math
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

from ortak import Model, kaydet, SONUC
from veri import GOREVLER

HARF = "ABCDE"


def blok(m, etiket, cevap_et, yanit=True):
    s = f"{etiket}: {m['soru']}\n"
    for h, sec in zip(HARF, m["secenekler"]):
        s += f"{h}. {sec}\n"
    s += f"{cevap_et}:"
    if yanit:
        s += f" {HARF[m['dogru']]}\n\n"
    return s


def kos(model, ad, sinir=None):
    g = GOREVLER[ad]()
    en = g.get("dil") == "en"
    etiket = g.get("soru_etiketi", "Question" if en else "Soru")
    cevap_et = "Answer" if en else "Cevap"
    test = g["test"][:sinir] if sinir else g["test"]
    gruplar = sorted({m["grup"] for m in test}) if g.get("gruplu") else [None]
    kayit, t0 = [], time.time()
    for grup in gruplar:
        ornekler = g["ornek"][grup] if grup is not None else g["ornek"]
        baslik = g["baslik"].format(grup=grup) if grup is not None else g["baslik"]
        on_ek = baslik + "\n\n" + "".join(blok(o, etiket, cevap_et) for o in ornekler)
        on_ids = model.kodla(on_ek)
        cache = make_prompt_cache(model.model)
        model.model(mx.array([on_ids]), cache=cache)
        mx.eval([c.state for c in cache])
        harf_ids = None
        for m in (x for x in test if grup is None or x["grup"] == grup):
            n = len(m["secenekler"])
            istem = on_ek + blok(m, etiket, cevap_et, yanit=False)
            ids = model.kodla(istem)
            assert ids[:len(on_ids)] == on_ids, "on ek belirtecleri uyusmuyor"
            if harf_ids is None:
                harf_ids = []
                for h in HARF:
                    t = model.kodla(istem + " " + h)
                    assert t[:len(ids)] == ids and len(t) == len(ids) + 1, (ad, h)
                    harf_ids.append(t[-1])
            kalan = ids[len(on_ids):]
            logits = model.model(mx.array([kalan]), cache=cache)[0, -1].astype(mx.float32)
            lp = nn.log_softmax(logits, axis=-1)
            ham = [float(lp[i]) for i in harf_ids[:n]]
            trim_prompt_cache(cache, len(kalan))
            mx_ = max(ham)
            z = [math.exp(x - mx_) for x in ham]
            p = [x / sum(z) for x in z]
            kayit.append({"id": m["id"], "grup": m["grup"], "n": n, "dogru": m["dogru"],
                          "tahmin": p.index(max(p)), "p": [round(x, 5) for x in p],
                          "harf_kutlesi": round(sum(math.exp(x) for x in ham), 4)})
    dogru = sum(k["tahmin"] == k["dogru"] for k in kayit)
    ozet = {"model": model.ad, "gorev": ad, "n": len(kayit), "dogruluk": dogru / len(kayit),
            "sans": sum(1 / k["n"] for k in kayit) / len(kayit),
            "harf_kutlesi_ort": sum(k["harf_kutlesi"] for k in kayit) / len(kayit),
            "sure_sn": time.time() - t0}
    kaydet(f"csm_{model.ad}_{ad}.json", {"ozet": ozet, "kayit": kayit})
    return ozet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gorev", nargs="+", required=True)
    ap.add_argument("--sinir", type=int)
    ap.add_argument("--atla", action="store_true", help="sonucu olan gorevi yeniden kosma")
    a = ap.parse_args()
    model = Model(a.model)
    for g in a.gorev:
        if a.atla and (SONUC / f"csm_{a.model}_{g}.json").exists():
            continue
        o = kos(model, g, a.sinir)
        print(f"{o['model']:12s} {o['gorev']:14s} n={o['n']:5d} dogruluk={100*o['dogruluk']:5.1f} "
              f"(sans {100*o['sans']:.0f})  harf kutlesi={o['harf_kutlesi_ort']:.2f}  {o['sure_sn']:.0f} sn", flush=True)
