#!/usr/bin/env bash
# Pull the latest upstream code of every vendored subtree into this repository.
#
# Usage:
#   ./update_upstreams.sh              # pull all upstreams
#   ./update_upstreams.sh atomic mamad # pull selected upstreams only
#   ./update_upstreams.sh --dry-run    # print the git subtree commands without running
#
# Requires a clean tracked working tree and network access to github.com.
set -euo pipefail
export GIT_MERGE_AUTOEDIT=no

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# key|prefix|repo|branch
UPSTREAMS=(
  "magi2|MAGI-2|SandAI-org/MAGI-2|main"
  "comfyui|ComfyUI|Comfy-Org/ComfyUI|master"
  "alisson|ComfyUI/custom_nodes/MAGI-2-ComfyUI|alisson-anjos/MAGI-2-ComfyUI|main"
  "wf|ComfyUI/custom_nodes/WF-MAGI2|Work-Fisher/WF-MAGI2|main"
  "mamad|ComfyUI/custom_nodes/ComfyUI-MAGI2-Mamad|mamad8c/ComfyUI-MAGI2-Mamad|main"
  "atomic|ComfyUI/custom_nodes/ComfyUI-MAGI2-Atomic|AtomicBot-ai/ComfyUI-MAGI2-Atomic|main"
  "feihou|ComfyUI/custom_nodes/ComfyUI-FeiHou-Easy-MAGI2|FX-FeiHou/ComfyUI-FeiHou-Easy-MAGI2|main"
  "hmai|ComfyUI/custom_nodes/Magi2-ComfyUI-HmAI|Hearmeman24/Magi2-ComfyUI-HmAI|main"
  "wrapper|ComfyUI/custom_nodes/ComfyUI-MAGI2Wrapper|mesmerlord/ComfyUI-MAGI2Wrapper|main"
)

usage() {
  echo "Usage: $0 [-n|--dry-run] [key ...]"
  echo
  echo "Pull latest upstream code via git subtree into this repository."
  echo "Keys (default: all):"
  for entry in "${UPSTREAMS[@]}"; do
    IFS='|' read -r key prefix repo branch <<< "$entry"
    printf '  %-8s %-50s <- %s (%s)\n' "$key" "$prefix" "$repo" "$branch"
  done
  echo
  echo "Options:"
  echo "  -n, --dry-run   print the commands without executing them"
  echo "  -h, --help      show this help"
}

DRY_RUN=0
SELECTED=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -n|--dry-run) DRY_RUN=1; shift ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) SELECTED+=("$1"); shift ;;
  esac
done

if [[ ${#SELECTED[@]} -gt 0 ]]; then
  for name in "${SELECTED[@]}"; do
    found=0
    for entry in "${UPSTREAMS[@]}"; do
      IFS='|' read -r key _ _ _ <<< "$entry"
      if [[ "$key" == "$name" ]]; then found=1; break; fi
    done
    if [[ "$found" -eq 0 ]]; then
      echo "Unknown upstream key: $name" >&2
      usage >&2
      exit 2
    fi
  done
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Working tree has uncommitted tracked changes; commit or stash them first." >&2
    git status --short --untracked-files=no >&2
    exit 1
  fi
fi

pulled=()
failed=0
for entry in "${UPSTREAMS[@]}"; do
  IFS='|' read -r key prefix repo branch <<< "$entry"
  if [[ ${#SELECTED[@]} -gt 0 ]]; then
    match=0
    for name in "${SELECTED[@]}"; do
      if [[ "$name" == "$key" ]]; then match=1; break; fi
    done
    if [[ "$match" -eq 0 ]]; then continue; fi
  fi

  cmd=(git subtree pull --prefix="$prefix" "https://github.com/$repo.git" "$branch" --squash)
  echo "==> [$key] $prefix <- $repo ($branch)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '    '; printf '%q ' "${cmd[@]}"; echo
    continue
  fi
  if "${cmd[@]}"; then
    pulled+=("$key")
    echo "    OK"
  else
    echo "    FAILED: $key ($prefix <- $repo $branch)" >&2
    failed=1
    break
  fi
done

if [[ "$DRY_RUN" -eq 1 ]]; then
  exit 0
fi
if [[ "$failed" -ne 0 ]]; then
  echo "Stopped on failure. Fix the conflict/network error and rerun." >&2
  exit 1
fi

echo
echo "Done: ${pulled[*]:-nothing}"
echo "Next: run ./python/python.exe -m unittest discover -s tests -q"
echo "Note: for every updated upstream, review CLI compatibility and refresh its commit reference in README."
