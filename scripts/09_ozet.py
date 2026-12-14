"""Tum sonuclari tek tabloda topla; C2 kalibrasyon ve konformal tahmin.

Konformal: bolunmus (split) konformal, uyumsuzluk puani 1 - p(dogru sinif) (LAC),
hedef kapsama %90, 500 rastgele yari-yari bolme ortalamasi.
Dogruluk icin %95 Wilson guven araligi.
"""
import glob
import json
import math
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent.parent / "results"
ALFA = 0.10


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def ece(P, y, kutu=10):
    guven = P.max(1)
    dogru = (P.argmax(1) == y).astype(float)
    e = 0.0
    for a in np.linspace(0, 1, kutu + 1)[:-1]:
        m = (guven > a) & (guven <= a + 1 / kutu)
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - guven[m].mean())
    return e


def konformal(P, y, tekrar=500, tohum=0):
    r = np.random.default_rng(tohum)
    n = len(y)
    kap, boy = [], []
    for _ in range(tekrar):
        s = r.permutation(n)
        kal, tst = s[: n // 2], s[n // 2:]
        puan = 1 - P[kal, y[kal]]
        q = np.quantile(puan, min(1.0, math.ceil((len(kal) + 1) * (1 - ALFA)) / len(kal)), method="higher")
        kume = (1 - P[tst]) <= q
        kap.append(kume[np.arange(len(tst)), y[tst]].mean())
        boy.append(kume.sum(1).mean())
    return float(np.mean(kap)), float(np.mean(boy))


def oku():
    satir = []
    for f in sorted(glob.glob(str(S / "csm_*.json"))):
        d = json.load(open(f))
        k = d["kayit"]
        nmax = max(x["n"] for x in k)
        P = np.array([x["p"] + [0.0] * (nmax - x["n"]) for x in k])
        y = np.array([x["dogru"] for x in k])
        dogru = int((P.argmax(1) == y).sum())
        a, u = wilson(dogru, len(y))
        kap, boy = konformal(P, y)
        satir.append({"model": d["ozet"]["model"], "gorev": d["ozet"]["gorev"], "n": len(y), "secenek": nmax,
                      "dogruluk": dogru / len(y), "ga_alt": a, "ga_ust": u, "ece": ece(P, y),
                      "kapsama": kap, "kume_boyu": boy,
                      "grup": {g: float(np.mean([(x["tahmin"] == x["dogru"]) for x in k if x["grup"] == g]))
                               for g in sorted({x["grup"] for x in k}) if g}})
    return satir


if __name__ == "__main__":
    satir = oku()
    (S / "OZET_csm.json").write_text(json.dumps(satir, ensure_ascii=False, indent=1))
    modeller = sorted({s["model"] for s in satir})
    gorevler = []
    for s in satir:
        if s["gorev"] not in gorevler:
            gorevler.append(s["gorev"])
    print(f"{'gorev':14s} {'n':>5s} " + " ".join(f"{m:>22s}" for m in modeller))
    for g in sorted(gorevler):
        h = {s["model"]: s for s in satir if s["gorev"] == g}
        n = next(iter(h.values()))["n"]
        print(f"{g:14s} {n:5d} " + " ".join(
            (f"{100*h[m]['dogruluk']:5.1f} [{100*h[m]['ga_alt']:4.1f},{100*h[m]['ga_ust']:4.1f}]".rjust(22) if m in h else " " * 22)
            for m in modeller))
    print("\nKalibrasyon ve konformal (%90 hedef): ECE / kapsama / ortalama kume boyu")
    for g in sorted(gorevler):
        h = {s["model"]: s for s in satir if s["gorev"] == g}
        print(f"{g:14s}       " + " ".join(
            (f"{100*h[m]['ece']:4.1f} / {100*h[m]['kapsama']:4.1f} / {h[m]['kume_boyu']:.2f}".rjust(22) if m in h else " " * 22)
            for m in modeller))
    for f in sorted(glob.glob(str(S / "A3_dilbilgisi_*.json"))):
        o = json.load(open(f))["ozet"]
        print("dilbilgisi", o["model"], round(100 * o["dogruluk"], 1), {k: round(100 * v) for k, v in o["olgu"].items()})
    for f in sorted(glob.glob(str(S / "A2_bpc_*.json"))):
        o = json.load(open(f))
        print("bpc", o["model"], {t: round(o[t]["bit_karakter"], 4) for t in ["taze", "edebi"] if t in o})
