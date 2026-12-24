#!/usr/bin/env bash
# Status of the jobs started with toaster/run_toaster.sh on the GPU server (its registry) and of the GPUs.
#   bash toaster/status_toaster.sh            all jobs of the last 7 days + GPU table
#   bash toaster/status_toaster.sh <id>       one job: registry entry, last 30 lines of .out and .err
#   bash toaster/status_toaster.sh --all      every job in the registry
set -uo pipefail
REG=${PAMWSL_TOASTER_REGISTRY:-$HOME/.pamwsl_gpu_jobs}

val() { sed -n "s/^$1=//p" "$2"; }

if [[ $# -ge 1 && "$1" != --all ]]; then
  f="$REG/$1.env"
  [[ -f "$f" ]] || { echo "no job $1 in $REG" >&2; exit 2; }
  cat "$f"
  s=$(val session "$f")
  if tmux has-session -t "=$s" 2>/dev/null; then echo "state=RUNNING (tmux session $s)"
  elif [[ -f "$(val rc_file "$f")" ]]; then echo "state=FINISHED rc=$(cat "$(val rc_file "$f")")"
  else echo "state=GONE (no tmux session, no rc file: killed before python ended?)"; fi
  echo "---- tail .out"; tail -n 30 "$(val out "$f")" 2>/dev/null
  echo "---- tail .err"; tail -n 30 "$(val err "$f")" 2>/dev/null
  exit 0
fi

echo "== GPUs ($(date '+%F %T'))"
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "== processes on GPUs (all users)"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | while IFS=', ' read -r uuid pid mem _; do
  idx=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u="$uuid" '$2==u{print $1}')
  echo "gpu=$idx pid=$pid user=$(ps -o user= -p "$pid" 2>/dev/null) mem=$mem"
done
echo "== jobs of toaster/run_toaster.sh"
printf '%-16s %-28s %-9s %-6s %-5s %s\n' id session state rc gpus runs
find "$REG" -maxdepth 1 -name '*.env' $([[ "${1:-}" == --all ]] || echo -mtime -7) 2>/dev/null | sort | while read -r f; do
  s=$(val session "$f"); rcf=$(val rc_file "$f"); rc=-
  if tmux has-session -t "=$s" 2>/dev/null; then st=RUNNING
  elif [[ -f "$rcf" ]]; then st=FINISHED; rc=$(cat "$rcf")
  else st=GONE; fi
  printf '%-16s %-28s %-9s %-6s %-5s %s\n' "$(val id "$f")" "$s" "$st" "$rc" "$(val gpus "$f")" "$(val runs "$f")"
done
