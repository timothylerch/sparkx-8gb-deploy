#!/usr/bin/env bash
# spark_watchdog.sh — detect silent KV/layer CPU-offload on a llama-server unit (Linux).
# This is the guard against the nastiest failure mode on an 8 GB card: llama.cpp's
# memory fitter keeps KV/compute buffers in host RAM even though the server reports
# healthy — decode collapses ~4x with no error anywhere.
#
# Checks, in order of severity:
#   1) systemd unit MainPID == 0                  -> CRIT (not running)
#   2) journal "offloaded X/Y to GPU" with X<Y    -> CRIT (CPU layers = spill)
#   3) journal "exceeds physical memory"/try_allocate -> CRIT (forced fit)
#      (2/3 scan only the unit's CURRENT run — SINCE logic below — so a transient
#       spill from an earlier auto-restarted startup can't false-fire alerts)
#   4) nvidia-smi used MiB < MIN_VRAM_MIB         -> CRIT (weights/KV migrated to RAM)
#   5) /health != ok                              -> CRIT
#   6) unit's cgroup swap > 100 MiB               -> WARN (host RAM pressure)
#
# Appends every check to $LOG (default ~/.local/state/spark_watchdog/ — override with
# LOG=...); prints an alert line to stdout ONLY on state-change to CRIT/WARN (empty
# stdout = nothing to report, which is what a cron/watchdog job should deliver).
#
# Configure via env:
#   UNIT            systemd --user unit name          (default: spark160k.service)
#   PORT            llama-server port                 (default: 1235)
#   MIN_VRAM_MIB    residency floor                   (default: 7200 = measured idle
#                   full load 7629 MiB on RTX 3070 minus ~400 headroom. On other
#                   cards, start the server, record `nvidia-smi --query-gpu=
#                   memory.used --format=csv,noheader,nounits` at idle, and set the
#                   floor ~10% below that number.)
set -uo pipefail

LOG="${LOG:-$HOME/.local/state/spark_watchdog/spark_watchdog.log}"
STATE="${STATE:-$HOME/.local/state/spark_watchdog/spark_watchdog.state}"
UNIT=${UNIT:-spark160k.service}
PORT=${PORT:-1235}
MIN_VRAM_MIB=${MIN_VRAM_MIB:-7200}
mkdir -p "$(dirname "$LOG")"
ts() { date '+%F %T'; }
log() { echo "[$(ts)] $*" >> "$LOG"; }

ALERT=""
LEVEL=OK

# 1) alive
MAINPID=$(systemctl --user show "$UNIT" -p MainPID --value 2>/dev/null)
if [ "${MAINPID:-0}" -eq 0 ]; then
  LEVEL=CRIT; ALERT="$UNIT is not running"
else
  # 2/3) layer-offload + exceeds-physical signatures, scoped to the CURRENT run
  # (since the unit's ActiveEnterTimestamp): with Restart=on-failure, a transient
  # spill from an earlier, auto-restarted startup would otherwise false-fire CRIT.
  SINCE=$(systemctl --user show "$UNIT" -p ActiveEnterTimestamp --value 2>/dev/null)
  if [ -n "$SINCE" ]; then
    JLOG=$(journalctl --user -u "$UNIT" --since "$SINCE" --no-pager 2>/dev/null)
  else
    JLOG=$(journalctl --user -u "$UNIT" --since "-2 days" --no-pager 2>/dev/null)
  fi
  OFFLOAD=$(printf '%s\n' "$JLOG" | grep -oE 'offloaded [0-9]+/[0-9]+ to GPU' | tail -1)
  OVERFLOW=$(printf '%s\n' "$JLOG" | grep -E 'exceeds physical memory|try_allocate|does not fit' | tail -1)
  if [ -n "$OFFLOAD" ]; then
    n=${OFFLOAD##*offloaded }; tot=${n#*/}; n=${n%%/*}
    if [ "$n" -lt "$tot" ]; then LEVEL=CRIT; ALERT="LAYER SPILL: llama.cpp offloaded $n/$tot layers to system RAM"; fi
    log "offload line: $OFFLOAD"
  fi
  if [ -n "$OVERFLOW" ]; then LEVEL=CRIT; ALERT="SPILL SIGNATURE in log: ${OVERFLOW:0:160}"; fi
  # 4) VRAM residency — the primary silent-offload detector
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${USED:-0}" -lt "$MIN_VRAM_MIB" ]; then
    LEVEL=CRIT; ALERT="GPU under-resident: only ${USED} MiB used (floor ${MIN_VRAM_MIB}) — weights/KV likely migrated to RAM"
  fi
  # 5) health
  H=$(curl -s -m 5 "http://127.0.0.1:$PORT/health" 2>/dev/null)
  echo "$H" | grep -q ok || { LEVEL=CRIT; ALERT="$UNIT pid=$MAINPID but /health not ok: ${H:-no response}"; }
  # 6) swap pressure on this unit
  SW=$(systemctl --user show "$UNIT" -p MemorySwapCurrent --value 2>/dev/null); SW=${SW:-0}
  if [ "$SW" -gt 104857600 ] && [ "$LEVEL" = OK ]; then LEVEL=WARN; ALERT="$UNIT holding $((SW/1048576)) MiB in swap — RAM pressure"; fi
  log "OK-check pid=$MAINPID vram_used=${USED}MiB health=$H swap=$((SW/1048576))MiB"
fi

# Report only on state CHANGE to a bad level (watchdog pattern: silent when fine)
PREV=$(cat "$STATE" 2>/dev/null || echo OK)
if [ "$LEVEL" != OK ] && [ "$LEVEL" != "$PREV" ]; then
  echo "⚠️ $UNIT watchdog [$LEVEL]: $ALERT"
fi
echo "$LEVEL" > "$STATE"
