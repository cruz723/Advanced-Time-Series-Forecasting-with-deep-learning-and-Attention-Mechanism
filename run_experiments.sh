#!/bin/bash
set -e

# Run full pipeline: HP search, final train, evaluate, visualize
echo "Running hyperparameter search (Optuna)..."
python hp_search.py --trials 20 --quick  # increase trials / remove --quick for full run

echo "Training final model with best config..."
python - <<PY
import json, subprocess
with open('results/best_config.json') as f:
    cfg = json.load(f)['best_params']
cmd = [
    'python', 'train.py',
    '--epochs', '10',
    '--hidden', str(cfg.get('hidden', 64)),
    '--input_len', str(cfg.get('input_len', 48)),
    '--output_len', str(cfg.get('output_len', 10)),
    '--batch', str(cfg.get('batch', 64)),
    '--lr', str(cfg.get('lr', 0.001))
]
print('Running:', ' '.join(cmd))
subprocess.check_call(cmd)
PY

echo "Evaluating..."
python evaluate.py

echo "Visualizing attention..."
python visualize_attention.py

echo "Done. Check results/ directory for outputs:"
echo "- results/metrics_table.csv"
echo "- results/attention_examples/*.png"
