"""
main.py
--------
Runs the full SkyCity profit-modeling pipeline end to end:
  1. Train & evaluate models, save best model           -> models/, outputs/metrics.json
  2. Generate EDA + diagnostic plots                     -> outputs/plots/
  3. Run a sample scenario simulation + optimization demo -> console

Usage:
    python main.py
"""

import subprocess
import sys
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def run(script):
    print(f"\n{'='*70}\nRunning {script}\n{'='*70}")
    result = subprocess.run([sys.executable, os.path.join(ROOT, script)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(result.returncode)


if __name__ == "__main__":
    run("src/train_models.py")
    run("src/generate_plots.py")
    run("src/scenario_simulation.py")
    run("src/optimize.py")
    print("\nPipeline complete. Next step:")
    print("  streamlit run app/streamlit_app.py")
