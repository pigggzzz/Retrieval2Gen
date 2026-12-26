set -euo pipefail
cd /root/projects/Retrieval2Gen
exec 9>runs/setup/queue.lock
flock -n 9
trap 'echo "$(date -Is) failed at line $LINENO"' ERR
export UV_HTTP_TIMEOUT=900 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
source .venv/bin/activate
echo "$(date -Is) Installing dependencies"
NO_PROXY=mirrors.aliyun.com uv pip install --index-url https://mirrors.aliyun.com/pypi/simple -r requirements.lock || uv pip install -r requirements.lock
uv pip install --no-build-isolation --no-deps -e .
uv pip check
python -m pipeline doctor --cuda-visible-devices 0
python -m pytest -q
echo "$(date -Is) Checking data"
while kill -0 4197 2>/dev/null; do sleep 10; done
for k in examples products; do
 f=data/raw/shopping_queries_dataset_$k.parquet
 hash=$(grep "官方 $k 表" RUN_STATUS.md | grep -oE '[a-f0-9]{64}')
 if [[ ! -e $f ]]; then
 if ! echo "$hash  $f.part" | sha256sum -c -; then
 curl -fsSL --retry 5 -C - -o "$f.part" "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/${f##*/}"
 echo "$hash  $f.part" | sha256sum -c -
 fi
 mv "$f.part" "$f"
 fi
 echo "$hash  $f" | sha256sum -c -
done
python -m pipeline fetch --data-only
echo "$(date -Is) Waiting for verified weights"
until test -f runs/setup/models.ok; do sleep 15; done
python -m pipeline doctor --cuda-visible-devices 0
R2G_VISIBLE=0 R2G_SMOKE=1 python -m pytest -q -s tests/smoke
for split in pilot main; do
 echo "$(date -Is) Starting $split"
 python -m pipeline run --split "$split" --resume --cuda-visible-devices 0 --tracking-mode disabled
 python -m pipeline validate --run runs/$split
done
python -m pipeline report --run runs/main --offline
python -m pipeline validate --run runs/main
python -m pipeline audit --run runs/main --export
echo "$(date -Is) Completed"
