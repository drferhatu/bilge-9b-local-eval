"""arXiv makalesinin malzemesini sonuc dosyalarindan uretir (model yuklemez).
Cikti: paper/tables/*.tex, paper/figures/*.pdf, paper/refs.bib, paper/sayilar.txt (metindeki sayilarin dokumu)
Kullanim: python scripts/17_makale_malzeme.py
"""
import json, math, re
from math import comb
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

KOK = Path(__file__).resolve().parent.parent
R = KOK / "results"; PAP = KOK / "paper"; TAB = PAP / "tables"; FIG = PAP / "figures"
for d in (TAB, FIG): d.mkdir(parents=True, exist_ok=True)
MODEL = {"bilge": "Bilge-9B", "gemma": "Gemma-2-9b", "qwen": "Qwen3-8B"}
RENK = {"bilge": "#C8102E", "gemma": "#2F6FB5", "qwen": "#8A8F98"}
GOREV = [("kultur", "Culture (ours)"), ("atasozu", "Proverbs (ours)"), ("arc_tr", "ARC-TR"), ("piqa_tr", "PIQA-TR"),
         ("xcopa_tr", "XCOPA-tr"), ("belebele_tr", "Belebele-tr"), ("hellaswag_tr", "HellaSwag-TR"),
         ("tmmlu", "TurkishMMLU"), ("arc_en", "ARC (English)"), ("belebele_en", "Belebele (English)")]
KAT = {"dil ve söz varlığı": "Language and vocabulary", "edebiyat": "Literature",
       "el sanatları, mimari ve müzeler": "Handicrafts, architecture, museums",
       "gelenek, görenek ve gündelik hayat": "Customs and daily life",
       "halk müziği, çalgılar ve halk oyunları": "Folk music, instruments, dances",
       "mutfak ve yöresel yemekler": "Cuisine and regional dishes", "sinema, tiyatro ve televizyon": "Cinema, theatre, television",
       "spor, oyun ve eğlence": "Sports and games", "tarih ve kültür tarihi": "History and cultural history",
       "yöresel bilgi": "Regional knowledge"}
DOK = []


def f(x, n=1): return f"{x:.{n}f}"
def oku(ad): return json.loads((R / ad).read_text())
def yaz(ad, sat): (TAB / ad).write_text("\n".join(sat) + "\n"); print("yazildi", ad)
def kalin(v, eb, m): return r"\textbf{" + m + "}" if abs(v - eb) < 1e-9 else m


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def csm(model, gorev):
    fp = R / f"csm_{model}_{gorev}.json"
    if not fp.exists(): return None
    k = json.loads(fp.read_text())["kayit"]; n = len(k); K = max(len(r["p"]) for r in k)
    p = np.zeros((n, K))
    for i, r in enumerate(k): p[i, :len(r["p"])] = r["p"]
    y = np.array([r["dogru"] for r in k]); ham = int((p.argmax(1) == y).sum())
    q = p / p.mean(0, keepdims=True); kal = int((q.argmax(1) == y).sum())
    return {"n": n, "K": K, "ham": 100 * ham / n, "ga": wilson(ham, n), "kal": 100 * kal / n,
            "yig": 100 * np.bincount(p.argmax(1), minlength=K).max() / n, "harf": "ABCDE"[np.bincount(p.argmax(1), minlength=K).argmax()], "kayit": k}


S = {(m, g): csm(m, g) for m in list(MODEL) + ["bilge-8bit", "bilge-4bit", "gemma-4bit", "qwen-4bit"] for g, _ in GOREV}

# ---- Table: main ----
sat = []
for g, ad in GOREV:
    v = {m: S[(m, g)] for m in MODEL}; eb = max(x["ham"] for x in v.values())
    h = [ad, str(v["bilge"]["n"]), str(v["bilge"]["K"])]
    for m in MODEL:
        a, b = v[m]["ga"]; h.append(kalin(v[m]["ham"], eb, f(v[m]["ham"])) + r" {\scriptsize[" + f(a) + ", " + f(b) + "]}")
    sat.append(" & ".join(h) + r" \\")
    if g in ("atasozu", "tmmlu"): sat.append(r"\addlinespace")
    DOK.append(f"main {g}: n={v['bilge']['n']} K={v['bilge']['K']} " + " ".join(f"{m}={v[m]['ham']:.1f}/deb{v[m]['kal']:.1f}" for m in MODEL))
yaz("main.tex", sat)

# ---- Table: quantization ----
sat = []
for g, ad in GOREV:
    h = [ad]
    for m in MODEL:
        a, b = S[(m, g)], S[(m + "-4bit", g)]
        h += [f(a["ham"]), f(b["ham"]), f(a["kal"]), f(b["kal"])]
        DOK.append(f"quant {g} {m}: raw {a['ham']:.1f}->{b['ham']:.1f} ({b['ham']-a['ham']:+.1f}) deb {a['kal']:.1f}->{b['kal']:.1f} ({b['kal']-a['kal']:+.1f})")
    sat.append(" & ".join(h) + r" \\")
yaz("quant.tex", sat)
for g in ("kultur", "atasozu"): DOK.append(f"8bit {g}: {S[('bilge-8bit', g)]['ham']:.1f}")

# ---- Table: letter concentration ----
sat = []
for g, ad in [("piqa_tr", "PIQA-TR"), ("xcopa_tr", "XCOPA-tr"), ("hellaswag_tr", "HellaSwag-TR")]:
    for m, mad in [("bilge", "Bilge-9B"), ("bilge-4bit", "Bilge-9B, 4-bit"), ("gemma", "Gemma-2-9b"), ("qwen", "Qwen3-8B")]:
        x = S[(m, g)]; sat.append(f"{ad} & {mad} & {x['harf']} & {f(x['yig'])} & {f(x['ham'])} & {f(x['kal'])} \\\\")
        DOK.append(f"letter {g} {m}: {x['harf']} {x['yig']:.1f} raw {x['ham']:.1f} deb {x['kal']:.1f}")
    sat.append(r"\addlinespace")
yaz("letter.tex", sat[:-1])
degisen = [g for g, _ in GOREV if sorted(MODEL, key=lambda m: -S[(m, g)]["ham"]) != sorted(MODEL, key=lambda m: -S[(m, g)]["kal"])]
DOK.append(f"rank changes under debiasing: {degisen}")

# ---- Table: language ----
A1 = oku("A1_belirtecleyici.json"); a1 = {"bilge": "Bilge-9B", "gemma": "gemma-2-9b", "qwen": "Qwen3-8B"}
dil = {}
for m in list(MODEL) + [x + "-4bit" for x in MODEL]:
    tb = oku(f"A3_turblimp_{m}.json")["ozet"]; bp = oku(f"A2_bpc_{m}.json"); t = m.split("-")[0]
    dil[m] = {"tb": 100 * tb["dogruluk"], "olgu": tb["olgu"], "taze": bp["taze"]["bit_karakter"], "edebi": bp["edebi"]["bit_karakter"],
              "bk": A1[a1[t]]["tr_taze"]["belirtec_kelime"], "tren": A1[a1[t]]["tr_en_orani"], "ek": 100 * oku(f"A3_dilbilgisi_{m}.json")["ozet"]["dogruluk"]}
    DOK.append(f"lang {m}: turblimp {dil[m]['tb']:.1f} fresh {dil[m]['taze']:.3f} lit {dil[m]['edebi']:.3f} tok/word {dil[m]['bk']:.2f} tr/en {dil[m]['tren']:.2f} own-grammar {dil[m]['ek']:.1f}")
for o in dil["bilge"]["olgu"]: DOK.append(f"turblimp {o}: " + " ".join(f"{m}={100*dil[m]['olgu'][o]:.0f}" for m in MODEL))
for ad in ["tiktoken o200k_base", "tiktoken cl100k_base"]: DOK.append(f"{ad}: tok/word {A1[ad]['tr_taze']['belirtec_kelime']:.2f} tr/en {A1[ad]['tr_en_orani']:.2f}")
DOK.append("tokenizer corpora: " + json.dumps({k: {kk: A1['Bilge-9B'][k][kk] for kk in ('kelime', 'karakter')} for k in A1['Bilge-9B'] if isinstance(A1['Bilge-9B'][k], dict)}))
def satir(ad, an, n, buyuk):
    v = {m: dil[m][an] for m in MODEL}; eb = max(v.values()) if buyuk else min(v.values())
    return ad + " & " + " & ".join(kalin(v[m], eb, f(v[m], n)) for m in MODEL) + r" \\"
yaz("lang.tex", [satir(r"TurBLiMP accuracy (\%, $n=2{,}400$) $\uparrow$", "tb", 1, True), r"\addlinespace",
                 satir(r"Recent Wikipedia text (bits per character) $\downarrow$", "taze", 3, False),
                 satir(r"Literary text (bits per character) $\downarrow$", "edebi", 3, False), r"\addlinespace",
                 satir(r"Tokens per Turkish word $\downarrow$", "bk", 2, False),
                 satir(r"Turkish-to-English token ratio on parallel text $\downarrow$", "tren", 2, False)])

# ---- Table: speed ----
D1 = oku("D1_hiz_bellek.json"); sat = []
for m, ad in [("bilge", "Bilge-9B, bf16"), ("bilge-8bit", "Bilge-9B, 8-bit"), ("bilge-4bit", "Bilge-9B, 4-bit"), ("gemma", "Gemma-2-9b, bf16"),
              ("gemma-4bit", "Gemma-2-9b, 4-bit"), ("qwen", "Qwen3-8B, bf16"), ("qwen-4bit", "Qwen3-8B, 4-bit")]:
    d = D1[m]; sat.append(f"{ad} & {f(d['disk_gb'])} & {f(d['tepe_bellek_gb'])} & {f(d['token_sn'])} \\\\")
    if m in ("bilge-4bit", "gemma-4bit"): sat.append(r"\addlinespace")
    DOK.append(f"speed {m}: disk {d['disk_gb']:.1f} mem {d['tepe_bellek_gb']:.1f} tok/s {d['token_sn']:.1f}")
yaz("speed.tex", sat)

# ---- Table: culture categories ----
def grup(model, gorev):
    c = {}
    for r in S[(model, gorev)]["kayit"]:
        c.setdefault(r["grup"], [0, 0]); c[r["grup"]][1] += 1; c[r["grup"]][0] += int(r["tahmin"] == r["dogru"])
    return c
kg = {m: grup(m, "kultur") for m in MODEL}; ag = {m: grup(m, "atasozu") for m in MODEL}; sat = []
for k in kg["bilge"]:
    v = {m: kg[m][k][0] for m in MODEL}; eb = max(v.values()); assert kg["bilge"][k][1] == 10
    sat.append(KAT[k] + " & " + " & ".join(kalin(v[m], eb, str(v[m])) for m in MODEL) + r" \\")
sat.append(r"\midrule")
for k, ad in [("tamamlama", "Proverb completion (30)"), ("anlam", "Proverb meaning (30)")]:
    v = {m: ag[m][k][0] for m in MODEL}; eb = max(v.values())
    sat.append(ad + " & " + " & ".join(kalin(v[m], eb, str(v[m])) for m in MODEL) + r" \\")
yaz("culture.tex", sat)
tg = {m: grup(m, "tmmlu") for m in MODEL}
for k in tg["bilge"]: DOK.append(f"tmmlu {k}: " + " ".join(f"{m}={tg[m][k][0]}/{tg[m][k][1]}" for m in MODEL))

# ---- Table: conformal ----
oz = {(r["model"], r["gorev"]): r for r in oku("OZET_csm.json")}; sat = []
for g, ad in GOREV:
    h = [ad]
    for m in MODEL:
        r = oz[(m, g)]; h += [f(100 * r["ece"]), f(100 * r["kapsama"]), f(r["kume_boyu"], 2)]
    sat.append(" & ".join(h) + r" \\")
yaz("conformal.tex", sat)
DOK.append("conformal coverage min/max: %.1f %.1f" % (min(100 * oz[(m, g)]["kapsama"] for m in MODEL for g, _ in GOREV), max(100 * oz[(m, g)]["kapsama"] for m in MODEL for g, _ in GOREV)))

# ---- Table: McNemar ----
def mcn(a, b):
    x = sum(a[i] and not b[i] for i in a); y = sum(b[i] and not a[i] for i in a); n = x + y
    return x, y, min(1.0, 2 * sum(comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n)
sat = []
for g, ad in GOREV:
    a = {r["id"]: r["tahmin"] == r["dogru"] for r in S[("bilge", g)]["kayit"]}; b = {r["id"]: r["tahmin"] == r["dogru"] for r in S[("gemma", g)]["kayit"]}
    x, y, p = mcn(a, b); sat.append(f"{ad} & {x} & {y} & " + ("$<$0.001" if p < 0.001 else f(p, 3)) + r" \\")
ta = {(r["olgu"], r["id"]): r["basari"] for r in oku("A3_turblimp_bilge.json")["kayit"]}; tb = {(r["olgu"], r["id"]): r["basari"] for r in oku("A3_turblimp_gemma.json")["kayit"]}
x, y, p = mcn(ta, tb); sat += [r"\addlinespace", f"TurBLiMP & {x} & {y} & " + ("$<$0.001" if p < 0.001 else f(p, 3)) + r" \\"]
yaz("mcnemar.tex", sat)
E1 = oku("E1_agirlik_benzerligi.json")["ozet"]; DOK.append("E1: " + json.dumps({k: E1[k] for k in ("tensor", "mutlak_kosinus_ort", "en_buyuk", "taban_farkli_katman_ort")}))

# ---- Figures ----
plt.rcParams.update({"font.family": "Times New Roman", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(6.6, 6.0)); y0 = np.arange(len(GOREV))[::-1]
for i, m in enumerate(MODEL):
    v = [S[(m, g)]["ham"] for g, _ in GOREV]
    hata = [[S[(m, g)]["ham"] - S[(m, g)]["ga"][0] for g, _ in GOREV], [S[(m, g)]["ga"][1] - S[(m, g)]["ham"] for g, _ in GOREV]]
    y = y0 + (1 - i) * 0.26
    ax.barh(y, v, height=0.24, color=RENK[m], label=MODEL[m], xerr=hata, error_kw={"lw": 0.7, "ecolor": "#333333"})
    for yy, vv, hh in zip(y, v, hata[1]): ax.text(vv + hh + 1, yy, f(vv), va="center", fontsize=8)
ax.set_yticks(y0); ax.set_yticklabels([a for _, a in GOREV], fontsize=10); ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100])
ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
for h in (1.5, 7.5): ax.axhline(h, color="#999999", lw=0.6, ls=(0, (3, 3)))
ax.set_xlabel("Accuracy (%)", fontsize=10); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "accuracy.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 3.3)); tg_ = [g for g in GOREV if g[0] not in ("kultur", "atasozu")]; x0 = np.arange(len(tg_))
for i, m in enumerate(MODEL):
    ax.bar(x0 + (i - 1) * 0.27, [S[(m + "-4bit", g)]["kal"] - S[(m, g)]["kal"] for g, _ in tg_], width=0.25, color=RENK[m], label=MODEL[m])
ax.axhline(0, color="#333333", lw=0.8); ax.set_xticks(x0); ax.set_xticklabels([a for _, a in tg_], fontsize=9, rotation=25, ha="right")
ax.set_ylabel("4-bit minus bf16 (points)", fontsize=10); ax.grid(axis="y", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(FIG / "quantization.pdf"); plt.close(fig)

# block diagram
fig, ax = plt.subplots(figsize=(7.4, 3.4)); ax.set_xlim(0, 118); ax.set_ylim(0, 50); ax.axis("off")
def kutu(x, y, w, h, baslik, satirlar, renk="#F3F4F6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=renk, ec="#374151", lw=0.9))
    ax.text(x + w / 2, y + h - 3.4, baslik, ha="center", va="center", fontsize=10, fontweight="bold")
    for i, s in enumerate(satirlar): ax.text(x + w / 2, y + h - 8.0 - i * 3.9, s, ha="center", va="center", fontsize=8.4)
def ok(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#374151", lw=1.1))
kutu(1, 11, 23, 29, "Base models", ["Bilge-9B", "Gemma-2-9b", "Qwen3-8B", "", "bf16 and 4-bit", "(Bilge-9B also 8-bit)"])
kutu(30, 15, 25, 21, "One laptop", ["Apple M3 Max", "64 GB unified memory", "MLX, one model", "in memory at a time"], "#FDECEE")
kutu(61, 1, 28, 48, "Measurements", ["10 multiple-choice tasks", "(9,071 items):", "letter probability", "", "TurBLiMP (2,400 pairs):", "sentence log-probability", "",
                                     "Bits per character", "Tokenizer efficiency", "Speed and memory", "Weight similarity"])
kutu(95, 9, 22, 32, "Analysis", ["Wilson intervals", "Exact McNemar test", "Letter-prior", "correction", "Calibration (ECE)", "Conformal sets"])
ok(24.6, 25.5, 29.4, 25.5); ok(55.6, 25.5, 60.4, 25.5); ok(89.6, 25, 94.4, 25)
fig.savefig(FIG / "pipeline.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)
print("yazildi figures")

# ---- turetilmis sayilar (metinde kullanilir) ----
for m in ("bilge", "gemma", "qwen"):
    for ek in ("", "-4bit"):
        DOK.append(f"words/s {m}{ek}: {D1[m + ek]['token_sn'] / dil[m]['bk']:.1f}  (= tok/s {D1[m + ek]['token_sn']:.1f} / tok/word {dil[m]['bk']:.2f})")
    DOK.append(f"bpc fresh 4bit change {m}: {100 * (dil[m + '-4bit']['taze'] / dil[m]['taze'] - 1):+.1f}%")
    for tr, en in (("arc_tr", "arc_en"), ("belebele_tr", "belebele_en")):
        DOK.append(f"en->tr {tr} {m}: raw {S[(m, tr)]['ham'] - S[(m, en)]['ham']:+.1f} deb {S[(m, tr)]['kal'] - S[(m, en)]['kal']:+.1f}")

# ---- refs.bib (yalnizca dogrulanmis kayitlar) ----
V = json.loads((PAP / "refs_dogrulama.json").read_text()); bib = []
YER = {"zheng": "ICLR 2024", "hu_frank": "Published at the 1st Conference on Language Modeling (COLM 2024)"}  # arXiv kaydindaki yazar notundan; asagida kayitla karsilastirilir
KISA = {"gemma2": ["{Gemma Team}"], "qwen3": ["An Yang", "others"]}
assert V["qwen3"]["arxiv"]["yazar"][0] == "An Yang" and "Gemma Team" in V["gemma2"]["arxiv"]["yazar"][0]
def yz(liste): return " and ".join(liste)
for k, r in V.items():
    assert r["eslesti"], k
    y = r.get("yayim"); a = r.get("arxiv")
    baslik = a["baslik"] if a else y["baslik"]
    if k in KISA: a = dict(a, yazar=KISA[k])  # cok uzun yazar listeleri: ilk yazar + others (ilk yazar arXiv kaydindan)
    if k == "sadinle": y = dict(y, yil=2019)  # Crossref: published-print 2019-01-02 (cilt 114, sayi 525); "issued" cevrimici tarihi (2018) verir
    if k == "hu_frank": y = None  # Crossref kaydi COLM 2025 diyor, arXiv yorumu (yazarlar) COLM 2024: celiski oldugu icin arXiv surumu ve yazarlarin notu verilir
    if y and y.get("doi"):
        tur = "article" if y["tur"] == "journal-article" else "inproceedings"
        alan = [f"  author = {{{yz(y['yazar'])}}}", f"  title = {{{{{baslik}}}}}", ("  journal" if tur == "article" else "  booktitle") + f" = {{{y['yer']}}}", f"  year = {{{y['yil']}}}"]
        for an, ad in (("cilt", "volume"), ("sayi", "number"), ("sayfa", "pages")):
            if y.get(an): alan.append(f"  {ad} = {{{y[an].replace('-', '--')}}}")
        alan.append(f"  doi = {{{y['doi']}}}")
    else:
        tur = "misc"
        alan = [f"  author = {{{yz(a['yazar'])}}}", f"  title = {{{{{baslik}}}}}", f"  year = {{{a['yil']}}}", f"  eprint = {{{a['id']}}}", "  archiveprefix = {arXiv}",
                f"  primaryclass = {{{a['kategori']}}}", f"  note = {{arXiv:{a['id']}" + (". " + YER[k] if k in YER else "") + "}"]
        if k in YER: assert YER[k].split(" (")[0].replace("Published at the ", "") in (a.get("yorum") or "") or YER[k] in (a.get("yorum") or ""), (k, a.get("yorum"))
    bib.append("@" + tur + "{" + k + ",\n" + ",\n".join(alan) + "\n}")
bib.append("@misc{bilge,\n  author = {{T\\\"UB\\.ITAK B\\.ILGEM}},\n  title = {{Bilge: open-weight Turkish language models}},\n  year = {2026},\n  howpublished = {\\url{https://www.bilge.gov.tr}},\n  note = {Model card and license of Bilge-9B-Base, accessed December 2026}\n}")
bib.append("@misc{mlx,\n  author = {Hannun, Awni and Digani, Jagrit and Katharopoulos, Angelos and Collobert, Ronan},\n  title = {{MLX: Efficient and flexible machine learning on Apple silicon}},\n  year = {2023},\n  howpublished = {\\url{https://github.com/ml-explore}},\n  note = {Software}\n}")
(PAP / "refs.bib").write_text("\n\n".join(bib) + "\n"); print("yazildi refs.bib", len(bib))
(PAP / "sayilar.txt").write_text("\n".join(DOK) + "\n")
