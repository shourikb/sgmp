#!/bin/bash
set -u
: "${DATA:?set DATA}" "${IMAGENET_C:?set IMAGENET_C to the extracted ImageNet-C root}"
cd "$(dirname "$0")"
OUT=runs/imagenet_c; mkdir -p "$OUT" logs
C=(python imagenet_c.py eval --data "$DATA" --root "$IMAGENET_C")
QUEUED=$(squeue -u "$USER" -h -o '%j')

submit() {
  local name=$1 f="$OUT/$1.jsonl"; shift
  if [ -n "${ONLY:-}" ] && ! [[ $name =~ $ONLY ]]; then return; fi
  local n=0; [ -f "$f" ] && n=$(wc -l < "$f")
  if [ "$n" -ge 75 ]; then echo "done    $f"; return; fi
  if grep -qx "imc-$name" <<< "$QUEUED"; then echo "queued  $f ($n/75)"; return; fi
  echo "submit  $f ($n/75)"
  [ -n "${DRY:-}" ] || sbatch -J "imc-$name" --gres=gpu:a100:1 -o "logs/imc-%j.out" job.sbatch \
    "${C[@]}" "$@" --out "$f"
}

submit fp32 --ckpt runs/fp32/best.pt
for r in runs/qat/u4_s0 runs/qat/sgmp4_s0 runs/qat/4bit-results/* runs/qat/6bit-results/*; do
  [ -d "$r" ] || continue
  if [ -f "$r/best.pt" ] && [ -f "$r/args.json" ]; then
    submit "$(echo "${r#runs/qat/}" | tr / _)" --qat_run "$r"
  else
    echo "skip    $r (needs best.pt and args.json)"
  fi
done
