# ModelRepair

ModelRepair uses reinforcement learning (RL) to update a building energy model (BEM) when the building information model (BIM) changes. The agent uses a weighted BIM–BEM alignment score to choose graph edits.

Companion code for *Automated Strategy Generation for Updating BEM based on BIM-Domain Changes Using Reinforcement Learning Guided by Quantifying Alignment between BIM and BEM*.

> The manuscript is currently under review. Code and datasets will be available when the paper is published.

## Setup

Run the commands from the repository root using Python 3.13.

```bash
python -m pip install numpy scipy networkx matplotlib torch torch-geometric ifcopenshell
```

## Optimize alignment weights

Search `dataset/total/` in steps of 0.01. Each row prints the objective design, λ, and optimal weights for semantic, local topological, and global topological similarity, in that order.

```bash
python - <<'PY'
from contextlib import redirect_stdout
import find_weights as f

for design, search in enumerate([f.find_weights_1, f.find_weights_2, f.find_weights_3, f.find_weights_4], 1):
    for i in range(1, 30):
        with redirect_stdout(None):
            rows, _ = search(i / 10)
        best = max(row for row in rows if round(row[3], 2) >= 0)
        print(design, i / 10, [round(w, 2) for w in best[1:]])
PY
```

Training reads [selected_weights.json](selected_weights.json), which includes 20 weight sets. The search leaves this file unchanged.

## Train and test

```bash
python retrain.py
python retest.py
```

Training uses `dataset/train/` for 200 episodes per weight set and saves checkpoints every 10 episodes under `trained_model/final/`. Testing evaluates all checkpoints on `dataset/test/` and writes normalized graph recovery rates and plots to `figures/retrain_v6/`.

## Reproduce Figure 5 Success Rate

After testing, run partition beam search for the weight sets with the fewest wrong cases in each design.

```bash
python compare_retrained_checkpoints.py \
  --run trained_model/final/correspondence-bim-v9_all_e200_s42_steps30_ckpt10 \
  --output figures \
  --partition-beam --minimum-only --normalized-only
```
