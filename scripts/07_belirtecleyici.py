"""A1: belirtecleyici verimliligi. Model agirligi yuklenmez, yalnizca tokenizer.json.

Olcumler: kelime basina belirtec, belirtec basina karakter; ayrica Belebele'nin
paralel Turkce-Ingilizce metinlerinde ayni icerik icin TR/EN belirtec orani.
"""
import json
from pathlib import Path

from tokenizers import Tokenizer

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "data"


def jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def kodlayicilar():
    out = {}
    for ad, yol in [("Bilge-9B", "models/Bilge-9B-base"), ("Qwen3-8B", "models/Qwen3-8B-Base"),
                    ("gemma-2-9b", "models/gemma-2-9b")]:
        f = KOK / yol / "tokenizer.json"
        if f.exists():
            t = Tokenizer.from_file(str(f))
            out[ad] = (lambda s, t=t: len(t.encode(s, add_special_tokens=False).ids), t.get_vocab_size())
    try:
        import tiktoken
        for ad in ["o200k_base", "cl100k_base"]:
            e = tiktoken.get_encoding(ad)
            out[f"tiktoken {ad}"] = (lambda s, e=e: len(e.encode(s, disallowed_special=())), e.n_vocab)
    except ImportError:
        pass
    return out


if __name__ == "__main__":
    kumeler = {}
    for tur in ["taze", "edebi"]:
        p = VERI / f"metin_{tur}.jsonl"
        if p.exists():
            kumeler[f"tr_{tur}"] = [m["metin"] for m in jl(p)]
    tr = {(x["link"]): x["flores_passage"] for x in jl(VERI / "kiyas/belebele/data/tur_Latn.jsonl")}
    en = {(x["link"]): x["flores_passage"] for x in jl(VERI / "kiyas/belebele/data/eng_Latn.jsonl")}
    ortak = sorted(set(tr) & set(en))
    kumeler["tr_paralel"] = [tr[k] for k in ortak]
    kumeler["en_paralel"] = [en[k] for k in ortak]
    sonuc = {}
    for ad, (say, dagarcik) in kodlayicilar().items():
        r = {"dagarcik": dagarcik}
        for k, metinler in kumeler.items():
            b = sum(say(m) for m in metinler)
            kel = sum(len(m.split()) for m in metinler)
            kar = sum(len(m) for m in metinler)
            r[k] = {"belirtec": b, "kelime": kel, "karakter": kar,
                    "belirtec_kelime": b / kel, "karakter_belirtec": kar / b}
        r["tr_en_orani"] = r["tr_paralel"]["belirtec"] / r["en_paralel"]["belirtec"]
        sonuc[ad] = r
        print(f"{ad:22s} dagarcik={dagarcik:7d} " + " ".join(
            f"{k}: {v['belirtec_kelime']:.2f} bel/kel" for k, v in r.items() if isinstance(v, dict))
            + f" | TR/EN={r['tr_en_orani']:.2f}")
    (KOK / "results" / "A1_belirtecleyici.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))
