#!/bin/sh
# Re-check every Lean proof in this repository with Lean 4.36.0 and write a log next to each file.
# Usage:  ./verify_all.sh            (uses `lean` from PATH)
#         LEAN=/path/to/lean ./verify_all.sh
LEAN="${LEAN:-lean}"
"$LEAN" --version || { echo "Lean not found; install Lean 4.36.0 (see README)"; exit 1; }
status=0
for f in oeis-partition-chains/PartitionChains.lean \
         bmv-refined-lower-bound/lean/BMVCert.lean \
         bmv-refined-lower-bound/lean/BMVCert9to15.lean \
         bmv-refined-lower-bound/lean/BMVCert44.lean \
         bmv-refined-lower-bound/lean/BMVCert4n_5.lean \
         bmv-refined-lower-bound/lean/BMVCert4n_6.lean \
         bmv-refined-lower-bound/lean/BMVCert4n_7.lean \
         bmv-refined-lower-bound/lean/BMVCert4n_8.lean \
         bmv-refined-lower-bound/lean/BMVCert33d4.lean; do
  log="${f%.lean}.log"
  start=$(date +%s)
  if (cd "$(dirname "$f")" && "$LEAN" "$(basename "$f")") > "$log" 2>&1 && ! grep -q "sorryAx\|error" "$log"; then
    result=OK
  else
    result=FAILED; status=1
  fi
  echo "$result  $f  ($(( $(date +%s) - start ))s)"
done
exit $status
