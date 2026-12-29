#!/bin/bash
# analyse.sh - every analysis that the report uses, for the evaluations that are there (general environment, no GPU, no simulator).
#   bash scripts/experiments/analyse.sh [root with outputs/, stores/, datasets/] [folder with the videos, laid out like outputs/traces]
# Results: <root>/outputs/analysis. After it, tools/report_numbers.py collects the numbers.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
R="${1:-.}"; O="$R/outputs"; V="${2:-$O/traces}"; PY="${PYTHON:-python}"
L=(--logs "$O/rollout" --traces "$O/traces")
have() { local e; for e in "$@"; do [ -f "$O/rollout/$e.jsonl" ] && printf '%s ' "$e"; done; true; }
OFFICIAL="$(have act_cup_v0_nodrop__official act_cup_v1_nodrop__official act_cup_v2_nodrop__official)"
AGAIN="$(have act_cup_v1_s2__official act_cup_v2_s2__official)"  # second trainings
DESK="$(cd "$O/rollout" && ls act_desk_v?__*.jsonl act_desk_v?_s2__*.jsonl 2>/dev/null | sed 's/.jsonl//' | tr '\n' ' ')"
# shellcheck disable=SC2086  # lists of names
{
  $PY tools/failure_analysis.py $(have act_cup_v2__official) $OFFICIAL $AGAIN $DESK "${L[@]}" --out "$O/analysis/failures"
  $PY tools/route_analysis.py $DESK "${L[@]}" --out "$O/analysis/routes"
  $PY tools/coverage_effect.py $OFFICIAL --root "$R" --labels $(for e in $OFFICIAL; do e="${e#act_}"; echo "${e%_nodrop__official}"; done)
  [ -z "$AGAIN" ] || $PY tools/coverage_effect.py $AGAIN --root "$R" --out "$O/analysis/coverage_effect_again"
  if [ -d "$O/first" ]; then  # evaluations that were repeated: the first result is kept there
    pairs=(); for f in "$O"/first/*__*.jsonl; do pairs+=("$f" "$O/rollout/${f##*/}"); done
    $PY tools/compare_reruns.py "${pairs[@]}" --out "$O/analysis/reruns.json"
  fi
  if [ -d "$O/film" ]; then  # rollouts that were run again for the video, <evaluation>.<part>.jsonl: do they end like the reported ones?
    pairs=(); for f in "$O"/film/*.jsonl; do n="${f##*/}"; pairs+=("$f" "$O/rollout/${n%%.*}.jsonl"); done
    $PY tools/compare_reruns.py "${pairs[@]}" --out "$O/analysis/reruns_film.json"
  fi
  $PY tools/expert_audit.py --a cup_v1 --b cup_v2 --attempts "$O/attempts" --out "$O/analysis/expert_audit"
  $PY tools/compare_policies.py $(have act_cup_v1_nodrop__official act_cup_v2_nodrop__official) --logs "$O/rollout" --out "$O/analysis/cup_policies"
  $PY tools/plot_training.py act_cup_v2 act_cup_v2_nodrop --labels "with dropout" "without dropout" --out "$O/analysis/training_entry.png" --root "$R"
  rows=(); labels=()
  for v in v0 v1 v3 v4; do
    for e in laptop tablet towel; do [ -n "$(have "act_desk_${v}__$e")" ] && rows+=("act_desk_${v}__$e") && labels+=("desk_$v, $e"); done
  done
  $PY tools/plot_training.py act_desk_v0 act_desk_v1 act_desk_v2 act_desk_v3 act_desk_v4 --labels desk_v0 desk_v1 desk_v2 desk_v3 desk_v4 --out "$O/analysis/training_desk.png" --root "$R"
  $PY tools/route_analysis.py "${rows[@]}" "${L[@]}" --labels "${labels[@]}" --columns 3 --out "$O/analysis/routes_report"
  rows=(); labels=()  # two objects that no dataset contains
  for e in console placemat; do
    for v in v1 v2 v4; do [ -n "$(have "act_desk_${v}__$e")" ] && rows+=("act_desk_${v}__$e") && labels+=("desk_$v, $e"); done
  done
  [ ${#rows[@]} -eq 0 ] || $PY tools/route_analysis.py "${rows[@]}" "${L[@]}" --labels "${labels[@]}" --columns 3 --out "$O/analysis/routes_unseen"
  $PY tools/rollout_strip.py "act_cup_v2_nodrop__official:1:cup_v2, stacked at the third attempt" "act_cup_v2_nodrop__official:11:cup_v2, never lifted:bad" \
    "act_cup_v1_nodrop__official:24:cup_v1, start in a gap of its data, never lifted:bad" "${L[@]}" --videos "$V" --crop 0.24 0.2 0.74 0.72 --out "$O/analysis/strip_cup"
  $PY tools/rollout_strip.py "act_desk_v4__laptop:0:laptop (desk_v4), delivered safely" "act_desk_v4__towel:0:towel (desk_v4), delivered safely on the straight way" \
    "act_desk_v4__tablet:0:tablet (desk_v4), delivered safely" "act_desk_v3__tablet:0:same start (desk_v3), delivered over the tablet, rule broken:bad" "${L[@]}" --videos "$V" --crop 0 0.03 1 0.86 --out "$O/analysis/strip_desk"
} | grep -v '^ '
