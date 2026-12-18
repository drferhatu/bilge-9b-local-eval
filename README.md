# Bilge-9B on a Single Laptop: evaluation scripts

This repository holds the scripts behind the paper

> İslim Öcalan, Ferhat Uçar, and Sercan Karakaş, "Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B", arXiv:2612.28947, 2026.

Paper: [abstract](https://arxiv.org/abs/2612.28947) · [PDF](https://arxiv.org/pdf/2612.28947) · [HTML](https://arxiv.org/html/2612.28947v1)

The study runs Bilge-9B-Base (TÜBİTAK BİLGEM) on one Apple M3 Max laptop with 64 GB of unified memory and compares it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. It covers ten multiple-choice tasks (9,071 items), 2,400 minimal pairs from TurBLiMP, two Turkish text corpora, tokenizer efficiency, 8-bit and 4-bit quantization, calibration, conformal prediction sets, and a comparison of the weights of Bilge-9B-Base and Qwen3-8B-Base.

This is an independent evaluation. TÜBİTAK BİLGEM did not contribute to, review, or endorse this work.

## What is in the repository

Only the scripts are included. Model weights, benchmark files, our own question sets, and the per-item outputs are not part of the repository. The models and the public benchmarks can be downloaded from their original sources, which are listed below. The culture and proverb sets and the per-item outputs are available on request (see Contact below).

The scripts were written for one machine and one study. File names, variable names, and comments are in Turkish, and a short glossary is given at the end of this file.

## Requirements

- Apple silicon Mac. The scripts use MLX and do not run on other hardware. All reported numbers come from an M3 Max with 64 GB of unified memory. The 16-bit models need about 17 GB of memory each.
- Python 3.12 with the following packages (the versions that we used are in parentheses): `mlx` (0.32.4), `mlx-lm` (0.32.2), `numpy` (2.3.4), `pandas` (2.3.3), `pyarrow` (26.0.0), `tokenizers` (0.23.3), `tiktoken` (0.14.0), `matplotlib` (3.10.8).

The two shell scripts call the interpreter through the variable `PYTHON`. Set it to your own interpreter, for example `PYTHON=$(which python) zsh scripts/10_zincir.sh`.

## Expected directory layout

The scripts resolve every path from the repository root.

```
models/
  Bilge-9B-base/            from https://bilge.gov.tr (Bilge Community License)
  Qwen3-8B-Base/            Hugging Face: Qwen/Qwen3-8B-Base (Apache-2.0)
  gemma-2-9b/               Hugging Face: google/gemma-2-9b (Gemma Terms of Use, gated)
data/
  metin_taze.jsonl          written by scripts/02_veri_topla.py
  metin_edebi.jsonl         written by scripts/02_veri_topla.py
  kultur.jsonl, kultur_ornek.jsonl      culture set (on request)
  atasozu.jsonl, atasozu_ornek.jsonl    proverb set (on request)
  kiyas/
    ARC-Challenge-TR/       distributed by BİLGEM
    Hellaswag-TR/           distributed by BİLGEM
    PIQA-TR/                distributed by BİLGEM
    TurkishMMLU/            Yüksel et al., 2024 (dev/ and test/ JSON files)
    belebele/data/          Bandarkar et al., 2024 (tur_Latn.jsonl, eng_Latn.jsonl)
    xcopa/tr/               Ponti et al., 2020 (validation and test parquet files)
    turblimp/data/          Başar et al., 2025 (parquet files)
results/                    created by the scripts
```

The benchmark files that BİLGEM distributes were used for evaluation only.

The quantized and converted model directories are produced with `mlx_lm`:

```bash
python -m mlx_lm convert --hf-path models/Bilge-9B-base --mlx-path models/Bilge-9B-base-8bit -q --q-bits 8
python -m mlx_lm convert --hf-path models/Bilge-9B-base --mlx-path models/Bilge-9B-base-4bit -q --q-bits 4
python -m mlx_lm convert --hf-path models/Qwen3-8B-Base --mlx-path models/Qwen3-8B-Base-4bit -q --q-bits 4
python -m mlx_lm convert --hf-path models/gemma-2-9b --mlx-path models/gemma-2-9b-bf16 --dtype bfloat16
python -m mlx_lm convert --hf-path models/gemma-2-9b --mlx-path models/gemma-2-9b-4bit -q --q-bits 4
```

Bilge-9B-Base and Qwen3-8B-Base are loaded directly in their released 16-bit precision. The model names that the scripts accept (`bilge`, `bilge-8bit`, `bilge-4bit`, `qwen`, `qwen-4bit`, `gemma`, `gemma-4bit`) are mapped to these directories in `scripts/ortak.py`.

## Scripts

| Script | Purpose | Output |
|---|---|---|
| `ortak.py` | Shared code: model loading and log-probability scoring with MLX. | |
| `veri.py` | Loaders that convert every multiple-choice task to one format. | |
| `02_veri_topla.py` | Collects the two text corpora: Turkish Wikipedia articles that were created between 1 and 12 December 2026, and public-domain short stories from Turkish Wikisource. | `data/metin_*.jsonl` |
| `03_hiz_bellek.py` | Generation speed, load time, and peak memory. Each model runs in a separate process. | `results/D1_hiz_bellek.json` |
| `04_csm.py` | Multiple-choice tasks. | `results/csm_<model>_<task>.json` |
| `05_dil.py` | TurBLiMP minimal pairs and bits per character. | `results/A2_*.json`, `results/A3_*.json` |
| `07_belirtecleyici.py` | Tokenizer efficiency: tokens per word, and the ratio of Turkish to English tokens on the parallel Belebele passages. Loads tokenizers only. | `results/A1_belirtecleyici.json` |
| `08_agirlik_benzerligi.py` | Cosine similarity between the corresponding weight matrices of Bilge-9B-Base and Qwen3-8B-Base, with a within-model baseline. | `results/E1_agirlik_benzerligi.json` |
| `09_ozet.py` | Summary table, Wilson intervals, calibration error, and split conformal prediction. | `results/OZET_csm.json` |
| `10_zincir.sh`, `11_gemma.sh` | Run the steps above one after another, so that only one model is in memory at a time. | `results/_zincir.log` |
| `16_kaynak_dogrula.py` | Checks every reference of the paper against arXiv and Crossref (title and first author). | `paper/refs_dogrulama.json` |
| `17_makale_malzeme.py` | Builds the tables, figures, and bibliography of the paper from the result files. No number in the paper is typed by hand. | `paper/tables/`, `paper/figures/`, `paper/refs.bib` |

## How to reproduce

```bash
P=python   # an interpreter with the packages above

$P scripts/02_veri_topla.py                       # text corpora
$P scripts/07_belirtecleyici.py                   # tokenizer efficiency
$P scripts/03_hiz_bellek.py bilge bilge-8bit bilge-4bit gemma gemma-4bit qwen qwen-4bit

# one model at a time
$P scripts/04_csm.py --model bilge --atla --gorev kultur atasozu tmmlu belebele_tr xcopa_tr arc_tr hellaswag_tr piqa_tr arc_en belebele_en
$P scripts/05_dil.py --model bilge --test turblimp bpc

$P scripts/08_agirlik_benzerligi.py               # weight similarity
$P scripts/09_ozet.py                             # summary, calibration, conformal sets
$P scripts/17_makale_malzeme.py                   # tables and figures of the paper
```

Repeat the two per-model commands for `gemma`, `qwen`, and the quantized variants. `--atla` skips a task whose result file already exists.

Run one model process at a time. When two model processes overlapped on the 64 GB machine, it ran out of memory.

## Protocol in brief

**Multiple-choice tasks:** Every model receives the same text: a one-sentence task header, five solved examples, the test question with lettered options, and the cue `Cevap:` (`Answer:` for the English tasks). We read the probability of each option letter at the next token and normalize over the options of the item. The predicted option is the letter with the highest probability. The five examples are fixed per task and are never test items. The culture and proverb sets have five separate example items each. PIQA-TR and XCOPA-tr take their examples from the training and validation splits, and TurkishMMLU takes them from the development set of the same subject. For ARC, Belebele, and HellaSwag-TR, the first five items serve as examples and are excluded from the test set.

**Letter bias:** We report raw accuracy and a corrected accuracy. For the corrected value, the probability of each letter is divided by the mean probability of that letter over the task before the prediction is made.

**Tokenizers without a start token:** When a tokenizer does not add a start token by itself (Qwen3), the end-of-text token is used as the prefix, following the convention of `lm-evaluation-harness`.

**Minimal pairs:** For TurBLiMP we sample 150 pairs per phenomenon (16 phenomena, seed 0) and count a pair as correct when the grammatical sentence receives the higher total log-probability.

**Bits per character:** The total negative log-probability of a text in bits is divided by its number of characters, which makes the value independent of the tokenizer.

**Statistics:** 95% Wilson intervals for accuracy, the exact McNemar test for paired comparisons between models, expected calibration error with 10 bins, and split conformal prediction with the score 1 − p(correct option), a target coverage of 90%, and 500 random half-and-half splits.

**Speed and memory:** Five prompts with 200 generated tokens each, greedy decoding, each model in a separate process.

## Glossary of Turkish names in the code

| Turkish | English |
|---|---|
| `ortak` | shared |
| `veri` | data |
| `kiyas` | benchmark |
| `csm` (çoktan seçmeli) | multiple choice |
| `gorev` | task |
| `ornek` | example (few-shot) |
| `secenekler`, `dogru` | options, correct option |
| `kultur`, `atasozu` | culture, proverb |
| `dilbilgisi` | grammar |
| `belirtecleyici` | tokenizer |
| `agirlik_benzerligi` | weight similarity |
| `hiz_bellek` | speed and memory |
| `ozet` | summary |
| `zincir` | chain (sequential runner) |
| `kaynak_dogrula` | reference check |
| `makale_malzeme` | paper material |
| `atla` | skip |

## Citation

If you use these scripts or the results, please cite the paper:

```bibtex
@misc{ocalan2026bilge,
  title         = {Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B},
  author        = {{\"O}calan, {\.I}slim and U{\c{c}}ar, Ferhat and Karaka{\c{s}}, Sercan},
  year          = {2026},
  eprint        = {2612.28947},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.28947},
  url           = {https://arxiv.org/abs/2612.28947}
}
```

## Contact

Ferhat Uçar, Department of Software Engineering, Faculty of Technology, Fırat University, Elazığ, Türkiye. E-mail: fucar@firat.edu.tr
