"""A2 ve A3: dil temeli testleri.

A3 dilbilgisi ciftleri: model dogru cumleye bozuk cumleden daha yuksek olasilik veriyor mu?
A2 karakter basina bit: taze ve edebi Turkce metinde tahmin gucu (belirtecleyiciden bagimsiz).

Kullanim: python scripts/05_dil.py --model bilge [--test dilbilgisi bpc]
"""
import argparse
import math
import time

from ortak import Model, VERI, jsonl_oku, kaydet


def dilbilgisi(model):
    veri = jsonl_oku(VERI / "dilbilgisi.jsonl")
    kayit = []
    for m in veri:
        d, _ = model.devam_logp("", m["dogru"])
        b, _ = model.devam_logp("", m["bozuk"])
        kayit.append({"id": m["id"], "olgu": m["olgu"], "lp_dogru": d, "lp_bozuk": b, "basari": d > b})
    olgular = sorted({k["olgu"] for k in kayit})
    ozet = {"model": model.ad, "n": len(kayit), "dogruluk": sum(k["basari"] for k in kayit) / len(kayit),
            "olgu": {o: sum(k["basari"] for k in kayit if k["olgu"] == o) / sum(k["olgu"] == o for k in kayit)
                     for o in olgular}}
    kaydet(f"A3_dilbilgisi_{model.ad}.json", {"ozet": ozet, "kayit": kayit})
    return ozet


def turblimp(model, olgu_basina=150, tohum=0):
    """TurBLiMP (Basar ve ark. 2025): 16 olgu, olgu basina rastgele 150 cift."""
    import glob
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(VERI / "kiyas/turblimp/data/*.parquet")))])
    df = df[df.sentence_good != df.sentence_bad]
    df = df.groupby("linguistic_phenomenon", group_keys=False).apply(
        lambda g: g.sample(n=olgu_basina, random_state=tohum))
    kayit = []
    for _, r in df.iterrows():
        d, _ = model.devam_logp("", r.sentence_good)
        b, _ = model.devam_logp("", r.sentence_bad)
        kayit.append({"olgu": r.linguistic_phenomenon, "id": r.item_id, "basari": d > b})
    olgular = sorted({k["olgu"] for k in kayit})
    ozet = {"model": model.ad, "n": len(kayit), "dogruluk": sum(k["basari"] for k in kayit) / len(kayit),
            "olgu": {o: sum(k["basari"] for k in kayit if k["olgu"] == o) / olgu_basina for o in olgular}}
    kaydet(f"A3_turblimp_{model.ad}.json", {"ozet": ozet, "kayit": kayit})
    return {"model": model.ad, "dogruluk": round(ozet["dogruluk"], 4),
            "olgu": {k: round(v, 2) for k, v in ozet["olgu"].items()}}


def bpc(model):
    ozet = {"model": model.ad}
    for tur in ["taze", "edebi"]:
        yol = VERI / f"metin_{tur}.jsonl"
        if not yol.exists():
            continue
        nll = kar = bel = 0
        belge = []
        for m in jsonl_oku(yol):
            n, t = model.metin_nll(m["metin"])
            nll += n; kar += len(m["metin"]); bel += t
            belge.append({"baslik": m["baslik"], "bpc": n / math.log(2) / len(m["metin"])})
        ozet[tur] = {"belge": len(belge), "karakter": kar, "belirtec": bel,
                     "bit_karakter": nll / math.log(2) / kar,
                     "karakter_belirtec": kar / bel,
                     "perplexity_belirtec": math.exp(nll / bel)}
        ozet[tur + "_belge"] = belge
    kaydet(f"A2_bpc_{model.ad}.json", ozet)
    return {k: v for k, v in ozet.items() if not k.endswith("_belge")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", nargs="+", default=["dilbilgisi", "bpc"])
    a = ap.parse_args()
    model = Model(a.model)
    for t in a.test:
        t0 = time.time()
        print(t, {"dilbilgisi": dilbilgisi, "bpc": bpc, "turblimp": turblimp}[t](model), f"{time.time()-t0:.0f} sn", flush=True)
