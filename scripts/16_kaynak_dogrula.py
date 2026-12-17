"""Makale kaynaklarini arXiv ve Crossref uzerinden dogrular, paper/refs_dogrulama.json yazar.
Kaynakca elle yazilmaz: paper/refs.bib bu dosyadaki dogrulanmis kayitlardan uretilir.
Kullanim: python scripts/16_kaynak_dogrula.py
"""
import json, re, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
UA = {"User-Agent": "ref-check/1.0"}
# anahtar: (arXiv kimligi ya da None, beklenen baslik, beklenen ilk yazar soyadi)
ARXIV = {
    "gemma2": ("2408.00118", "Gemma 2: Improving Open Language Models at a Practical Size", None),
    "qwen3": ("2505.09388", "Qwen3 Technical Report", "Yang"),
    "belebele": ("2308.16884", "The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants", "Bandarkar"),
    "xcopa": ("2005.00333", "XCOPA: A Multilingual Dataset for Causal Commonsense Reasoning", "Ponti"),
    "turkishmmlu": ("2407.12402", "TurkishMMLU: Measuring Massive Multitask Language Understanding in Turkish", "Yüksel"),
    "arc": ("1803.05457", "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge", "Clark"),
    "piqa": ("1911.11641", "PIQA: Reasoning about Physical Commonsense in Natural Language", "Bisk"),
    "hellaswag": ("1905.07830", "HellaSwag: Can a Machine Really Finish Your Sentence?", "Zellers"),
    "blimp": ("1912.00582", "BLiMP: The Benchmark of Linguistic Minimal Pairs for English", "Warstadt"),
    "zheng": ("2309.03882", "Large Language Models Are Not Robust Multiple Choice Selectors", "Zheng"),
    "kumar": ("2305.18404", "Conformal Prediction with Large Language Models for Multi-Choice Question Answering", "Kumar"),
    "guo": ("1706.04599", "On Calibration of Modern Neural Networks", "Guo"),
    "marchisio": ("2407.03211", "How Does Quantization Affect Multilingual LLMs?", "Marchisio"),
    "turblimp": (None, "TurBLiMP: A Turkish Benchmark of Linguistic Minimal Pairs", None),
    "cetvel": (None, "Cetvel: A Unified Benchmark for Evaluating Language Understanding, Generation and Cultural Capacity of LLMs for Turkish", None),
    "pezeshkpour": (None, "Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions", "Pezeshkpour"),
    "hu_levy": (None, "Prompting is not a substitute for probability measurements in large language models", "Hu"),
    "hu_frank": (None, "Auxiliary task demands mask the capabilities of smaller language models", "Hu"),
    "angelopoulos": ("2107.07511", "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification", "Angelopoulos"),
}
DOI = {
    "sadinle": ("10.1080/01621459.2017.1395341", "Least Ambiguous Set-Valued Classifiers with Bounded Error Levels"),
    "wilson": ("10.1080/01621459.1927.10502953", "Probable Inference, the Law of Succession, and Statistical Inference"),
    "mcnemar": ("10.1007/BF02295996", "Note on the sampling error of the difference between correlated proportions or percentages"),
}
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}


def al(url):
    for d in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40).read()
        except Exception as e:
            time.sleep(4 + 4 * d); son = e
    raise son


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def arxiv_oku(xml):
    out = []
    for e in ET.fromstring(xml).findall("a:entry", NS):
        out.append({"id": re.sub(r"v\d+$", "", e.find("a:id", NS).text.split("/abs/")[-1]),
                    "baslik": " ".join(e.find("a:title", NS).text.split()),
                    "yazar": [a.find("a:name", NS).text for a in e.findall("a:author", NS)],
                    "yil": e.find("a:published", NS).text[:4],
                    "ozet": " ".join(e.find("a:summary", NS).text.split()),
                    "yorum": (" ".join(e.find("x:comment", NS).text.split()) if e.find("x:comment", NS) is not None else None),
                    "kategori": e.find("x:primary_category", NS).attrib["term"] if e.find("x:primary_category", NS) is not None else None,
                    "doi": (e.find("x:doi", NS).text if e.find("x:doi", NS) is not None else None),
                    "dergi": (e.find("x:journal_ref", NS).text if e.find("x:journal_ref", NS) is not None else None)})
    return out


def crossref_baslik(baslik):
    """Ayni baslikla yayimlanmis (on baski olmayan) surumu arar."""
    u = "https://api.crossref.org/works?rows=6&query.bibliographic=" + urllib.parse.quote(baslik)
    try:
        items = json.loads(al(u))["message"]["items"]
    except Exception as e:
        return {"hata": str(e)}
    for it in items:
        if it.get("type") == "posted-content" or not it.get("title"): continue
        if norm(it["title"][0]) == norm(baslik):
            return {"doi": it["DOI"], "tur": it["type"], "yer": (it.get("container-title") or [None])[0],
                    "yil": (it.get("issued", {}).get("date-parts") or [[None]])[0][0], "sayfa": it.get("page"),
                    "cilt": it.get("volume"), "sayi": it.get("issue"), "yayinci": it.get("publisher"),
                    "yazar": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in it.get("author", [])]}
    return None


sonuc = {}
idler = [v[0] for v in ARXIV.values() if v[0]]
kayit = {r["id"]: r for r in arxiv_oku(al("http://export.arxiv.org/api/query?max_results=50&id_list=" + ",".join(idler)))}
for k, (aid, baslik, soyad) in ARXIV.items():
    if aid:
        r = kayit.get(aid)
    else:
        time.sleep(3.2)
        q = urllib.parse.quote('ti:"' + baslik.split(":")[0] + '"')
        aday = arxiv_oku(al("http://export.arxiv.org/api/query?max_results=8&search_query=" + q))
        r = next((a for a in aday if norm(a["baslik"]) == norm(baslik)), None)
        if r is None: r = {"aday": [(a["id"], a["baslik"]) for a in aday]}
    ok = bool(r and "baslik" in r and norm(r["baslik"]) == norm(baslik) and (soyad is None or soyad.lower() in r["yazar"][0].lower()))
    sonuc[k] = {"beklenen": baslik, "arxiv": r, "eslesti": ok}
    if ok:
        time.sleep(1.0); sonuc[k]["yayim"] = crossref_baslik(r["baslik"])
    print(k, "OK" if ok else "ESLESMEDI", (sonuc[k].get("yayim") or {}).get("doi") if ok else r)
for k, (doi, baslik) in DOI.items():
    m = json.loads(al("https://api.crossref.org/works/" + urllib.parse.quote(doi)))["message"]
    ok = norm(m["title"][0]) == norm(baslik)
    sonuc[k] = {"beklenen": baslik, "eslesti": ok, "yayim": {"doi": m["DOI"], "baslik": m["title"][0], "tur": m["type"],
                "yer": m["container-title"][0], "yil": m["issued"]["date-parts"][0][0], "sayfa": m.get("page"), "cilt": m.get("volume"),
                "sayi": m.get("issue"), "yazar": [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in m.get("author", [])]}}
    print(k, "OK" if ok else "ESLESMEDI: " + m["title"][0], m.get("page"), m["issued"]["date-parts"][0])
(KOK / "paper" / "refs_dogrulama.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))
