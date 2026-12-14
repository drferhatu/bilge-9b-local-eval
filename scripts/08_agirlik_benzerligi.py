"""E1: Bilge-9B-base ile Qwen3-8B-Base agirliklari arasinda benzerlik.

Iki model ayni mimaride (36 katman, gizli boyut 4096). Biri digerinden ince ayar ya da
devam egitimiyle turetilmisse karsilikli katmanlarin agirliklari yuksek kosinus
benzerligi gosterir; bagimsiz baslatilip egitilmis iki modelde benzerlik sifira yakindir.
Karsilastirma icin ayni modelin farkli katmanlari arasindaki benzerlik de verilir.
"""
import json
import re
from pathlib import Path

import mlx.core as mx

KOK = Path(__file__).resolve().parent.parent


def yukle(klasor):
    w = {}
    for f in sorted((KOK / klasor).glob("*.safetensors")):
        w.update(mx.load(str(f)))
    return w


def kos(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return float((a * b).sum() / (mx.sqrt((a * a).sum()) * mx.sqrt((b * b).sum())))


if __name__ == "__main__":
    B = yukle("models/Bilge-9B-base")
    Q = yukle("models/Qwen3-8B-Base")
    ortak = [k for k in B if k in Q and B[k].shape == Q[k].shape]
    print("Bilge tensor:", len(B), "Qwen tensor:", len(Q), "ayni ad ve boyut:", len(ortak))
    print("boyutu farkli:", [(k, B[k].shape, Q[k].shape) for k in B if k in Q and B[k].shape != Q[k].shape][:6])
    kayit = {}
    for k in ortak:
        if B[k].ndim < 2:
            continue
        kayit[k] = kos(B[k], Q[k])
    # karsilastirma tabani: ayni turde, FARKLI katman numarali Qwen-Qwen ciftleri
    taban = []
    for k in list(kayit)[:400]:
        m = re.match(r"(.*layers\.)(\d+)(\..*)", k)
        if not m:
            continue
        j = (int(m.group(2)) + 7) % 36
        k2 = f"{m.group(1)}{j}{m.group(3)}"
        if k2 in Q and Q[k2].shape == Q[k].shape:
            taban.append(abs(kos(Q[k], Q[k2])))
    v = sorted(abs(x) for x in kayit.values())
    tur = {}
    for k, x in kayit.items():
        t = re.sub(r"layers\.\d+\.", "", k)
        tur.setdefault(t, []).append(abs(x))
    ozet = {"tensor": len(kayit), "mutlak_kosinus_ort": sum(v) / len(v), "medyan": v[len(v) // 2],
            "en_buyuk": v[-1], "taban_farkli_katman_ort": sum(taban) / max(len(taban), 1),
            "tur_ort": {t: sum(x) / len(x) for t, x in tur.items()}}
    print(json.dumps(ozet, indent=1))
    (KOK / "results" / "E1_agirlik_benzerligi.json").write_text(json.dumps({"ozet": ozet, "kayit": kayit}, indent=1))
