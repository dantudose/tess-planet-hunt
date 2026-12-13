#!/bin/zsh
# Vet threshold-crossing events as the scan produces them.
#  - while the scan / injection test run: 2 vetting processes (CPU is shared)
#  - afterwards: 7 vetting processes, repeated until every TCE has a result.json
cd "$(dirname "$0")/.."
SECTOR=${1:-108}
LOG=results/scans/vet_S${SECTOR}.log
FILTER="warn\|nanquantile\|Archive down\|^\"\|^\s*$\|^<\|svg\|base64"
pending() {
  .venv/bin/python -I -c "
import csv, os
rows = [r for r in csv.DictReader(open('results/scans/scan_S${SECTOR}.csv')) if r.get('tce') == 'True']
print(sum(not os.path.exists(f'results/S${SECTOR}/TIC{r[\"tic\"]}/result.json') for r in {r['tic']: r for r in rows}.values()))"
}
while true; do
  busy=$(pgrep -f "scan_sector.py (scan|inject) $SECTOR" | wc -l | tr -d ' ')
  if [[ "$busy" == "0" ]]; then N=7; else N=2; fi
  echo "=== vet pass $(date) with $N processes, pending $(pending)" >> $LOG
  for i in $(seq 0 $((N-1))); do
    .venv/bin/python -I scripts/scan_sector.py vet $SECTOR --shard $i --nshards $N 2>&1 \
      | grep --line-buffered -v -i "$FILTER" >> $LOG &
  done
  wait
  left=$(pending)
  if [[ "$busy" == "0" && "$left" == "0" ]]; then echo "=== final vetting pass complete $(date)" >> $LOG; break; fi
  # a pass that leaves only crashed targets would loop forever: stop after 3 passes with no progress
  if [[ "$left" == "$prev_left" ]]; then stall=$((stall+1)); else stall=0; fi
  prev_left=$left
  if [[ "$busy" == "0" && $stall -ge 3 ]]; then echo "=== stopping: $left TCEs still fail to vet $(date)" >> $LOG; break; fi
  [[ "$busy" != "0" ]] && sleep 600
done
