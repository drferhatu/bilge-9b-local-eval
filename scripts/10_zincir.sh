#!/bin/zsh
# Deney zinciri: adimlar SIRAYLA kosar (ayni anda tek model sureci kurali).
# Kullanim: zsh scripts/10_zincir.sh   -> gunluk: results/_zincir.log
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-/opt/miniconda3/envs/ferhat_ml/bin/python}
LOG=results/_zincir.log
TUM=(kultur atasozu tmmlu belebele_tr xcopa_tr arc_tr hellaswag_tr piqa_tr arc_en belebele_en)
BUYUK=(tmmlu belebele_tr xcopa_tr arc_tr hellaswag_tr piqa_tr arc_en belebele_en)

adim() {
  echo "=== $(date '+%H:%M:%S') BASLA: $*" >> $LOG
  "$@" >> $LOG 2>&1
  echo "=== $(date '+%H:%M:%S') BITTI (cikis $?): $1 $2 $3 $4" >> $LOG
}

# 1) Bilge bf16 eksikleri
adim $P scripts/04_csm.py --model bilge --atla --gorev piqa_tr arc_en belebele_en
adim $P scripts/05_dil.py --model bilge --test bpc

# 2) Qwen bf16 turu
adim $P scripts/04_csm.py --model qwen --atla --gorev $TUM
adim $P scripts/05_dil.py --model qwen --test dilbilgisi turblimp bpc
adim $P scripts/03_hiz_bellek.py qwen

# 3) Agirlik benzerligi (iki modeli birden yukler, ~32 GB)
adim $P scripts/08_agirlik_benzerligi.py

# 4) Qwen 4-bit donusumu
[ -d models/Qwen3-8B-Base-4bit ] || adim $P -m mlx_lm convert --hf-path models/Qwen3-8B-Base --mlx-path models/Qwen3-8B-Base-4bit -q --q-bits 4

# 5) 4-bit turlari (nicemleme bedeli)
adim $P scripts/04_csm.py --model bilge-4bit --atla --gorev $BUYUK
adim $P scripts/05_dil.py --model bilge-4bit --test bpc
adim $P scripts/04_csm.py --model qwen-4bit --atla --gorev $TUM
adim $P scripts/05_dil.py --model qwen-4bit --test dilbilgisi turblimp bpc
adim $P scripts/03_hiz_bellek.py qwen-4bit

# 6) Ozet
adim $P scripts/09_ozet.py
echo "=== $(date '+%H:%M:%S') ZINCIR TAMAM" >> $LOG
