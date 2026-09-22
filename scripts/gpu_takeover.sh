#!/usr/bin/env bash
# gpu_takeover.sh — aggressive VRAM reclaim before AI workloads (Linux, proprietary NVIDIA driver).
# Kills every non-allowlisted process holding the NVIDIA GPU, drops page cache,
# restarts swap (pumps spilled pages back to RAM), and waits until the card is clear.
# Logs to $LOG (default ~/.local/state/gpu_takeover/gpu_takeover.log — override with
# LOG=/path/to/file). Exit 0 = GPU clear, 1 = still busy after timeout.
#
# Tunables (env): TARGET_FREE_MIB (default 7500 — set to ~90% of card VRAM),
#                 TIMEOUT (default 90s), ALLOWLIST_REGEX (display keepers).
# Runs WITHOUT sudo if your user can already read /dev/nvidia* (fuser or the
# /proc fd-scan fallback below) and the cache/swap steps are skipped gracefully;
# with `sudo -n` (NOPASSWD) or root, everything works. If nothing else uses the
# GPU on this box, the script is a no-op and can be skipped.
set -uo pipefail

# Default log dir is ~/.local/state/gpu_takeover/ so the script stays usable on
# machines without Hermes (override with LOG=/path/to/file).
LOG="${LOG:-${GPU_TAKEOVER_STATE_DIR:-$HOME/.local/state/gpu_takeover}/gpu_takeover.log}"
mkdir -p "$(dirname "$LOG")"
TARGET_FREE_MIB=${TARGET_FREE_MIB:-7500}   # require this much free on GPU 0
TIMEOUT=${TIMEOUT:-90}                     # seconds to wait for reclaim
# Never kill these (display manager / compositor keepers) and never ourselves.
ALLOWLIST_REGEX=${ALLOWLIST_REGEX:-'^(Xorg|Xwayland|gdm-waylandsession|gdm-session|gdm-x-session|pipewire|Xorg.wrap)$'}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1; }

log "=== takeover start (target free: ${TARGET_FREE_MIB} MiB) — used=$(gpu_used) free=$(gpu_free) ==="

# 1) Enumerate every PID with the nvidia devices open (fuser sees what nvidia-smi's
#    compute-apps table can miss: unified-memory contexts, graphics contexts).
#    Prefer fuser (sudo -n when available); fall back to a /proc fd-scan that runs
#    without any privileges beyond what the caller already has.
GPU_PIDS=()
if command -v fuser >/dev/null 2>&1; then
  if sudo -n fuser /dev/nvidia* 2>/dev/null | grep -q .; then
    mapfile -t GPU_PIDS < <(sudo -n fuser /dev/nvidia* 2>/dev/null | tr -cs '0-9' '\n' | grep -E '^[0-9]+$' | sort -u)
  else
    mapfile -t GPU_PIDS < <(fuser /dev/nvidia* 2>/dev/null | tr -cs '0-9' '\n' | grep -E '^[0-9]+$' | sort -u)
  fi
  log "enumerated via fuser"
fi
if [ "${#GPU_PIDS[@]}" -eq 0 ] && [ -d /dev ] && [ -e /proc/self/fd ]; then
  # /proc/*/fd fallback (no extra privileges needed; unreadable fd dirs are just skipped)
  for fdlink in /proc/[0-9]*/fd/*; do
    tgt=$(readlink "$fdlink" 2>/dev/null) || continue
    case "$tgt" in
      /dev/nvidia*) pid=${fdlink#/proc/}; pid=${pid%%/*}; GPU_PIDS+=("$pid");;
    esac
  done
  [ "${#GPU_PIDS[@]}" -gt 0 ] && log "enumerated via /proc fd-scan fallback"
  GPU_PIDS=($(printf '%s\n' "${GPU_PIDS[@]}" | sort -un))
fi
log "GPU device holders: ${GPU_PIDS[*]:-none}"

killed=0
for pid in "${GPU_PIDS[@]:-}"; do
  [ -z "$pid" ] && continue
  [ "$pid" = "$$" ] && continue
  comm=$(cat /proc/$pid/comm 2>/dev/null || echo "?")
  user=$(stat -c %U /proc/$pid 2>/dev/null || echo "?")
  if [[ "$comm" =~ $ALLOWLIST_REGEX ]]; then
    log "SKIP (allowlist): pid=$pid comm=$comm"
    continue
  fi
  if [ "$user" != "$(id -un)" ] && [ "$user" != "root" ]; then
    log "SKIP (other user, not touching): pid=$pid comm=$comm user=$user"
    continue
  fi
  log "RECLAIM: TERM pid=$pid comm=$comm user=$user"
  kill -TERM "$pid" 2>/dev/null || sudo -n kill -TERM "$pid" 2>/dev/null
  killed=$((killed+1))
done

# Grace period, then escalate to KILL.
if [ "$killed" -gt 0 ]; then
  sleep 5
  for pid in "${GPU_PIDS[@]:-}"; do
    kill -0 "$pid" 2>/dev/null || continue
    comm=$(cat /proc/$pid/comm 2>/dev/null || echo "?")
    [[ "$comm" =~ $ALLOWLIST_REGEX ]] && continue
    log "RECLAIM: KILL pid=$pid comm=$comm (ignored TERM)"
    kill -KILL "$pid" 2>/dev/null || sudo -n kill -KILL "$pid" 2>/dev/null
  done
fi

# 2) Host-side pressure relief: sync dirty pages, drop reclaimable cache, and
#    cycle swap so pages swapped OUT return to RAM before the server touches
#    GPU pages. Each privileged step degrades gracefully without sudo -n.
sync 2>/dev/null || true
if echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then
  log "dropped page cache"
elif [ "$(id -u)" = "0" ] && echo 3 > /proc/sys/vm/drop_caches 2>/dev/null; then
  log "dropped page cache"
else
  log "note: page-cache drop skipped (needs sudo -n or root)"
fi
if swapon --show --noheadings 2>/dev/null | grep -q .; then
  if sudo -n swapoff -a 2>/dev/null && sudo -n swapon -a 2>/dev/null; then
    log "cycled swap (spilled pages restored to RAM)"
  else
    log "note: swap cycle skipped (needs sudo -n or root)"
  fi
fi

# 3) Wait for the card to actually be clear (driver can take a beat after KILL).
end=$((SECONDS + TIMEOUT))
while [ $SECONDS -lt $end ]; do
  free_mib=$(gpu_free)
  used_mib=$(gpu_used)
  [ "${free_mib:-0}" -ge "$TARGET_FREE_MIB" ] && { log "=== GPU clear: used=${used_mib} free=${free_mib} MiB ==="; exit 0; }
  sleep 2
done

log "=== FAILED: GPU still busy after ${TIMEOUT}s — used=$(gpu_used) free=$(gpu_free) ==="
nvidia-smi 2>&1 | tee -a "$LOG"
exit 1
