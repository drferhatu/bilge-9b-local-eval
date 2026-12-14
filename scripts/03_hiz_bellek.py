"""D1: uretim hizi, yukleme suresi ve tepe bellek. Her model ayri surecte calistirilir.

Kullanim: python scripts/03_hiz_bellek.py bilge bilge-8bit bilge-4bit
"""
import json
import subprocess
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent

ISTEMLER = [
    "Anadolu'da kış geceleri uzun olur. Köy odasında toplanan insanlar",
    "Yapay zekâ, son yıllarda sağlık alanında",
    "Türk mutfağının en bilinen özelliklerinden biri",
    "Elektrik enerjisi üretiminde yenilenebilir kaynakların payı",
    "Bir yazılım projesinde en sık yapılan hata",
]

TEK = r'''
import json, sys, time
sys.path.insert(0, "%(scripts)s")
import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from ortak import Model, KOK, MODELLER
ad = sys.argv[1]
istemler = json.loads(sys.argv[2])
m = Model(ad)
s = make_sampler(temp=0.0)
for r in stream_generate(m.model, m.tok, "Merhaba", max_tokens=8, sampler=s):
    pass  # isinma
mx.reset_peak_memory()
hiz, ilk = [], []
for p in istemler:
    son = None
    t = time.time(); t1 = None
    for r in stream_generate(m.model, m.tok, p, max_tokens=200, sampler=s):
        if t1 is None: t1 = time.time() - t
        son = r
    hiz.append(son.generation_tps); ilk.append(t1)
yol = KOK / MODELLER[ad]
boyut = sum(f.stat().st_size for f in yol.glob("*.safetensors")) / 2**30
print("SONUC" + json.dumps({"model": ad, "yukleme_sn": m.yukleme_sn, "token_sn": sum(hiz)/len(hiz),
      "token_sn_min": min(hiz), "token_sn_max": max(hiz), "ilk_token_sn": sum(ilk)/len(ilk),
      "tepe_bellek_gb": mx.get_peak_memory()/2**30, "disk_gb": boyut}))
'''

if __name__ == "__main__":
    yol = KOK / "results" / "D1_hiz_bellek.json"
    hepsi = json.loads(yol.read_text()) if yol.exists() else {}
    for ad in sys.argv[1:]:
        out = subprocess.run([sys.executable, "-c", TEK % {"scripts": str(KOK / "scripts")}, ad,
                              json.dumps(ISTEMLER)], capture_output=True, text=True)
        satir = [s for s in out.stdout.splitlines() if s.startswith("SONUC")]
        if not satir:
            print(ad, "HATA", out.stderr[-800:])
            continue
        r = json.loads(satir[0][5:])
        hepsi[ad] = r
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    yol.write_text(json.dumps(hepsi, indent=1))
