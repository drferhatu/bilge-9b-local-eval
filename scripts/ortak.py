"""Ortak altyapi: model yukleme ve log-olasilik puanlama (MLX)."""
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data"
SONUC = KOK / "results"
SONUC.mkdir(exist_ok=True)

MODELLER = {
    "bilge": "models/Bilge-9B-base",
    "bilge-8bit": "models/Bilge-9B-base-8bit",
    "bilge-4bit": "models/Bilge-9B-base-4bit",
    "qwen": "models/Qwen3-8B-Base",
    "qwen-4bit": "models/Qwen3-8B-Base-4bit",
    "gemma": "models/gemma-2-9b-bf16",
    "gemma-4bit": "models/gemma-2-9b-4bit",
}
HARFLER = ["A", "B", "C", "D"]


def jsonl_oku(yol):
    return [json.loads(s) for s in Path(yol).read_text(encoding="utf-8").splitlines() if s.strip()]


def kaydet(ad, veri):
    yol = SONUC / ad
    yol.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    return yol


class Model:
    def __init__(self, ad):
        self.ad = ad
        t = time.time()
        self.model, self.tok = load(str(KOK / MODELLER[ad]))
        self.yukleme_sn = time.time() - t
        # Belirtecleyici kendiliginden bir baslangic belirteci ekliyor mu?
        bos = self.tok.encode("a")
        tek = self.tok.encode("a", add_special_tokens=False)
        self.bos_ekler = len(bos) > len(tek)
        # Eklemiyorsa (Qwen), lm-eval gelenegi: metin sonu belirteci on ek olur.
        self.on_ek = [] if self.bos_ekler else [self.tok.eos_token_id]

    def kodla(self, s):
        return self.on_ek + self.tok.encode(s)

    def _logp(self, ids):
        """ids[1:] icin log-olasiliklar; (T-1, V)."""
        logits = self.model(mx.array([ids[:-1]]))[0]
        return nn.log_softmax(logits.astype(mx.float32), axis=-1)

    def devam_logp(self, baglam, devam):
        """log P(devam | baglam). Donus: (toplam, belirtec sayisi)."""
        tam = self.kodla(baglam + devam)
        on = self.kodla(baglam) if baglam else list(self.on_ek) or tam[:1]
        n = 0
        while n < min(len(on), len(tam)) and on[n] == tam[n]:
            n += 1
        n = max(n, 1)
        lp = self._logp(tam)
        idx = mx.array(tam[n:])
        sec = mx.take_along_axis(lp[n - 1:], idx[:, None], axis=-1)
        return float(sec.sum()), len(tam) - n

    def metin_nll(self, metin, pencere=1024):
        """Metnin toplam negatif log-olasiligi (nat) ve puanlanan belirtec sayisi.
        Uzun metin, ortusmeyen pencerelere bolunur; her pencere on ekle baslar."""
        ids = self.tok.encode(metin, add_special_tokens=False)
        bas = self.kodla("")[:1] if self.bos_ekler else list(self.on_ek)
        if not bas:
            bas = [self.tok.eos_token_id]
        toplam, say = 0.0, 0
        for i in range(0, len(ids), pencere):
            parca = bas + ids[i:i + pencere]
            lp = self._logp(parca)
            idx = mx.array(parca[1:])
            toplam -= float(mx.take_along_axis(lp, idx[:, None], axis=-1).sum())
            say += len(parca) - 1
        return toplam, say

    def harf_belirtecleri(self, istem):
        """'Cevap:' ile biten istemden sonra ' A'..' D' icin tek belirtec kimligi."""
        on = self.kodla(istem)
        out = []
        for h in HARFLER:
            tam = self.kodla(istem + " " + h)
            assert tam[:len(on)] == on and len(tam) == len(on) + 1, (self.ad, h, tam[len(on):])
            out.append(tam[-1])
        return out

    def harf_olasilik(self, istem, harf_ids):
        """Son konumda dort harfin log-olasiligi (tum dagarcik uzerinden) ve
        dort harf arasinda yeniden normalize edilmis olasiliklar."""
        ids = self.kodla(istem)
        logits = self.model(mx.array([ids]))[0, -1].astype(mx.float32)
        lp = nn.log_softmax(logits, axis=-1)
        ham = [float(lp[i]) for i in harf_ids]
        m = max(ham)
        z = [math.exp(x - m) for x in ham]
        s = sum(z)
        return ham, [x / s for x in z]


def csm_istem(baslik, ornekler, soru):
    """Coktan secmeli birkac ornekli istem. Her model ayni metni gorur."""
    def blok(m, yanit=True):
        s = "Soru: " + m["soru"] + "\n"
        for h, sec in zip(HARFLER, m["secenekler"]):
            s += f"{h}. {sec}\n"
        s += "Cevap:"
        if yanit:
            s += " " + HARFLER[m["dogru"]] + "\n\n"
        return s
    return baslik + "\n\n" + "".join(blok(o) for o in ornekler) + blok(soru, yanit=False)
