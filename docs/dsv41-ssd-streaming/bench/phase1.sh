#!/usr/bin/env bash
set -uo pipefail

BIN=/opt/llama.cpp/build-cuda/bin
DIR=/opt/models/DeepSeek-V4.1-Flash-1017/UD-Q4_K_XL
M="$DIR/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf"
STAMP=$(date +%Y%m%d-%H%M)
RES=/opt/bench/results/$STAMP
PORT=${PORT:-8080}
mkdir -p "$RES"

MOE_MIB=${MOE_MIB:-4096}
COMMON=(-ngl 99 -cmoe -ot 'ffn_exp_embd=CPU' -c 49152 --cache-ram 8192
        --slot-prompt-similarity 0.5 --moe-cache-mib "$MOE_MIB" --moe-cache-cpu-share 4)

say() { printf '\n========== %s ==========\n' "$*" | tee -a "$RES/log.txt"; }

say "0. shard inventory"
ls -la "$DIR"/*.gguf 2>&1 | tee -a "$RES/log.txt"
echo "count: $(ls "$DIR"/*.gguf 2>/dev/null | wc -l) of 9" | tee -a "$RES/log.txt"

say "1. load smoke, 16 tokens (AC 1 and AC 6)"
timeout 3600 "$BIN/llama-cli" -m "$M" "${COMMON[@]}" \
  -p "The first sign of a failing deployment is" -n 16 --no-warmup --verbose \
  > "$RES/load.log" 2>&1
echo "exit=$?" | tee -a "$RES/log.txt"
grep -E "engram|ffn_exp_embd|_exps|buffer size|model buffer" "$RES/load.log" \
  | tail -25 | tee -a "$RES/log.txt"
tail -8 "$RES/load.log" | tee -a "$RES/log.txt"

say "2. server up, one load serves both stream counts"
"$BIN/llama-server" -m "$M" "${COMMON[@]}" -np 3 \
  --host 127.0.0.1 --port "$PORT" > "$RES/server.log" 2>&1 &
SPID=$!
UP=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then UP=1; break; fi
  kill -0 $SPID 2>/dev/null || break
  sleep 5
done
echo "server_up=$UP" | tee -a "$RES/log.txt"
tail -5 "$RES/server.log" | tee -a "$RES/log.txt"

if [ "$UP" = "1" ]; then
  say "3. single stream (AC 2)"
  python3 /opt/bench/bench.py --port "$PORT" --sessions 1 --turns 2 --max-tokens 128 \
    --out "$RES/single.jsonl" | tee -a "$RES/log.txt"

  say "4. three streams over the defined workload (AC 3 and AC 4)"
  python3 /opt/bench/bench.py --port "$PORT" --sessions 3 --turns 4 --max-tokens 256 \
    --out "$RES/three.jsonl" | tee -a "$RES/log.txt"

  say "5. peak state"
  free -g | tee -a "$RES/log.txt"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv | tee -a "$RES/log.txt"
  grep -iE "cache|hit rate|moe" "$RES/server.log" | tail -12 | tee -a "$RES/log.txt"
fi

kill $SPID 2>/dev/null
wait $SPID 2>/dev/null
say "done, results in $RES"
