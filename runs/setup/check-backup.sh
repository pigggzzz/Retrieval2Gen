set -eo pipefail
base=$PWD
tmp=$(mktemp -d)
echo "$tmp"
export GIT_INDEX_FILE="$tmp/index"
git read-tree HEAD
git add -f runs/main runs/pilot runs/main-* runs/pilot-*
git checkout-index -a --prefix="$tmp/"
cd "$tmp"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_HOME="$tmp/hf" MPLBACKEND=Agg
for split in pilot main; do
 test -d runs/$split/reports
 diff -qr "$base/runs/$split/" "runs/$split/"
 sha256sum runs/$split/tables/*.csv > $split.sha
 for op in evaluate report validate; do "$base/.venv/bin/python" -m pipeline $op --run runs/$split --offline >$split-$op.log; done
 sha256sum -c $split.sha
done
"$base/.venv/bin/python" -m pipeline audit --run runs/main --export >audit.log
du -sh runs/*; find runs -type f -printf '%s %p\n' |sort -rn|head -4
