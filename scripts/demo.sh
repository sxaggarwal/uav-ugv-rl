#!/usr/bin/env bash
# Short end-to-end demo for the video (about 1-2 minutes).
# The full sweep takes hours, so this trains one small run live and evaluates
# the already-trained models from results/runs on a few maps.
#
#   bash scripts/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n\033[1;34m=== %s ===\033[0m\n' "$*"; read -r -p "(press Enter) " _; }

DEMO=$(mktemp -d)
trap 'rm -rf "$DEMO"' EXIT

step "1. Environment tests (Gymnasium API, map connectivity, reward, team modes)"
uv run pytest -q

step "2. Live training: PPO with the basic observation, 50k steps"
uv run scripts/train.py --algo ppo --obs basic --steps 50000 --out "$DEMO/runs"

step "3. Evaluate trained policies vs baselines (20 maps, medium)"
mkdir -p "$DEMO/eval_runs"
for r in medium_basic_none_ppo_s0 medium_rich_none_ppo_s0 medium_rich_blind_ppo_s0 medium_rich_aware_ppo_s0; do
  ln -s "$PWD/results/runs/$r" "$DEMO/eval_runs/$r"
done
uv run scripts/evaluate.py --runs "$DEMO/eval_runs" --out "$DEMO/eval" --episodes 20 --no-cross

step "4. Watch the trained agent: PPO-rich (left) vs frontier baseline (right), with an observed UGV"
uv run scripts/render.py --run results/runs/medium_rich_aware_ppo_s0 --seed 100003 --out "$DEMO"
open "$DEMO"/*.gif
read -r -p "(press Enter to finish) " _
