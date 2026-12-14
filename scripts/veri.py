"""Coktan secmeli gorevleri tek bicime cevirir.

Her gorev: {"baslik": str, "ornek": [madde], "test": [madde], "gruplu": bool}
Madde: {"id", "grup", "soru", "secenekler": [..], "dogru": int, "baglam"/"devam_on" (devam kipinde)}
"""
import json
import random
from pathlib import Path

VERI = Path(__file__).resolve().parent.parent / "data"
K = VERI / "kiyas"


def _jl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding="utf-8").splitlines() if s.strip()]


def _bizim(ad, baslik):
    def cevir(m):
        return {"id": m["id"], "grup": m.get("kategori", ""), "soru": m["soru"],
                "secenekler": m["secenekler"], "dogru": m["dogru"]}
    return {"baslik": baslik, "ornek": [cevir(m) for m in _jl(VERI / f"{ad}_ornek.jsonl")],
            "test": [cevir(m) for m in _jl(VERI / f"{ad}.jsonl")]}


def kultur():
    return _bizim("kultur", "Aşağıda Türk kültürü hakkında çoktan seçmeli sorular ve doğru cevapları verilmiştir.")


def atasozu():
    return _bizim("atasozu", "Aşağıda Türkçe atasözleri ve deyimler hakkında çoktan seçmeli sorular ve doğru cevapları verilmiştir.")


def _arc(dil):
    d = json.loads((K / "ARC-Challenge-TR/ARC-Challenge-TR.json").read_text(encoding="utf-8"))
    q, c = ("question translated", "choices translated") if dil == "tr" else ("question", "choices")
    out = []
    for x in d:
        et = x["choices"]["label"]
        out.append({"id": x["id"], "grup": "", "soru": x[q], "secenekler": x[c]["text"],
                    "dogru": et.index(x["answerKey"])})
    b = ("Aşağıda fen bilimleri hakkında çoktan seçmeli sorular ve doğru cevapları verilmiştir." if dil == "tr"
         else "The following are multiple choice science questions with their correct answers.")
    return {"baslik": b, "ornek": out[:5], "test": out[5:], "dil": dil}


def arc_tr():
    return _arc("tr")


def arc_en():
    return _arc("en")


def hellaswag_tr():
    d = json.loads((K / "Hellaswag-TR/HellaSwag-TR.json").read_text(encoding="utf-8"))
    out = [{"id": x["id"], "grup": "", "soru": x["question"],
            "secenekler": [c["text"] for c in x["choices"]],
            "dogru": [c["label"] for c in x["choices"]].index(x["answer"]),
            "baglam": x["question"]} for x in d]
    return {"baslik": "Aşağıda bir metin ve dört olası devamı verilmiştir. Doğru devam seçilmiştir.",
            "ornek": out[:5], "test": out[5:], "soru_etiketi": "Metin"}


def piqa_tr():
    def c(x, i, on):
        return {"id": f"{on}{i}", "grup": "", "soru": x["goal_tr"],
                "secenekler": [x["sol1_tr"], x["sol2_tr"]], "dogru": int(x["label"])}
    egit = _jl(K / "PIQA-TR/data/train.jsonl")
    test = _jl(K / "PIQA-TR/data/validation.jsonl")
    return {"baslik": "Aşağıda gündelik işler hakkında sorular ve doğru cevapları verilmiştir.",
            "ornek": [c(x, i, "e") for i, x in enumerate(egit[:5])],
            "test": [c(x, i, "t") for i, x in enumerate(test)]}


def tmmlu():
    ad = {"Biology": "Biyoloji", "Chemistry": "Kimya", "Geography": "Coğrafya", "History": "Tarih",
          "Mathematics": "Matematik", "Philosophy": "Felsefe", "Physics": "Fizik",
          "Religion and Ethics": "Din Kültürü ve Ahlak Bilgisi",
          "Turkish Language and Literature": "Türk Dili ve Edebiyatı"}
    orn, test = {}, []
    for en, tr in ad.items():
        def c(x, i, on):
            return {"id": f"{en}-{on}{i}", "grup": tr, "soru": x["question"], "secenekler": x["choices"],
                    "dogru": "ABCDE".index(x["answer"])}
        orn[tr] = [c(x, i, "d") for i, x in enumerate(json.loads((K / f"TurkishMMLU/dev/TurkishMMLU_{en}.json").read_text(encoding="utf-8")))]
        test += [c(x, i, "t") for i, x in enumerate(json.loads((K / f"TurkishMMLU/test/TurkishMMLU_{en}.json").read_text(encoding="utf-8")))]
    return {"baslik": "Aşağıda {grup} dersi hakkında çoktan seçmeli sorular ve doğru cevapları verilmiştir.",
            "ornek": orn, "test": test, "gruplu": True}


def _belebele(dil):
    d = _jl(K / f"belebele/data/{'tur' if dil == 'tr' else 'eng'}_Latn.jsonl")
    out = [{"id": f"{x['link']}#{x['question_number']}", "grup": "",
            "soru": x["flores_passage"] + ("\nSoru: " if dil == "tr" else "\nQuestion: ") + x["question"],
            "secenekler": [x[f"mc_answer{i}"] for i in range(1, 5)],
            "dogru": int(x["correct_answer_num"]) - 1} for x in d]
    b = ("Aşağıda birer metin, metinle ilgili sorular ve doğru cevapları verilmiştir." if dil == "tr"
         else "The following are passages, questions about them, and the correct answers.")
    return {"baslik": b, "ornek": out[:5], "test": out[5:], "dil": dil, "soru_etiketi": "Metin" if dil == "tr" else "Passage"}


def belebele_tr():
    return _belebele("tr")


def belebele_en():
    return _belebele("en")


def xcopa_tr():
    import pandas as pd

    def c(r, on):
        s = r["premise"] + (" Bunun nedeni nedir?" if r["question"] == "cause" else " Bunun sonucu nedir?")
        return {"id": f"{on}{r['idx']}", "grup": r["question"], "soru": s,
                "secenekler": [r["choice1"], r["choice2"]], "dogru": int(r["label"])}
    v = pd.read_parquet(K / "xcopa/tr/validation-00000-of-00001.parquet")
    t = pd.read_parquet(K / "xcopa/tr/test-00000-of-00001.parquet")
    return {"baslik": "Aşağıda birer durum, durumla ilgili sorular ve doğru cevapları verilmiştir.",
            "ornek": [c(r, "v") for _, r in v.head(5).iterrows()],
            "test": [c(r, "t") for _, r in t.iterrows()]}


GOREVLER = {f.__name__: f for f in [kultur, atasozu, arc_tr, hellaswag_tr, piqa_tr, tmmlu,
                                    belebele_tr, xcopa_tr, arc_en, belebele_en]}
