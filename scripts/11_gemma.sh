#!/bin/zsh
# Gemma turu. 10_zincir.sh bitene kadar bekler (ayni anda tek model sureci kurali), sonra SIRAYLA kosar.
# Kullanim: zsh scripts/11_gemma.sh   -> gunluk: results/_zincir.log
cd "$(dirname "$0")/.." || exit 1
P=${PYTHON:-/opt/miniconda3/envs/ferhat_ml/bin/python}
LOG=results/_zincir.log
TUM=(kultur atasozu tmmlu belebele_tr xcopa_tr arc_tr hellaswag_tr piqa_tr arc_en belebele_en)

# Zincir ve baska model sureci bitene kadar bekle
while pgrep -f "scripts/10_zincir.sh" > /dev/null || pgrep -f "scripts/0[3458]_|mlx_lm" > /dev/null; do sleep 30; done

adim() {
  echo "=== $(date '+%H:%M:%S') BASLA: $*" >> $LOG
  "$@" >> $LOG 2>&1
  echo "=== $(date '+%H:%M:%S') BITTI (cikis $?): $1 $2 $3 $4" >> $LOG
}

[ -d models/gemma-2-9b-bf16 ] || adim $P -m mlx_lm convert --hf-path models/gemma-2-9b --mlx-path models/gemma-2-9b-bf16 --dtype bfloat16
adim $P scripts/04_csm.py --model gemma --atla --gorev $TUM
adim $P scripts/05_dil.py --model gemma --test dilbilgisi turblimp bpc
adim $P scripts/03_hiz_bellek.py gemma

[ -d models/gemma-2-9b-4bit ] || adim $P -m mlx_lm convert --hf-path models/gemma-2-9b --mlx-path models/gemma-2-9b-4bit -q --q-bits 4
adim $P scripts/04_csm.py --model gemma-4bit --atla --gorev $TUM
adim $P scripts/05_dil.py --model gemma-4bit --test dilbilgisi turblimp bpc
adim $P scripts/03_hiz_bellek.py gemma-4bit

adim $P scripts/09_ozet.py
echo "=== $(date '+%H:%M:%S') GEMMA TURU TAMAM" >> $LOG
