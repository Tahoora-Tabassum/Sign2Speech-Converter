"""
Re-runs training using the cached Kaggle dataset.
Kaggle data is already cached so this runs much faster than the first time.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Fix Windows console encoding so special chars don't crash
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Run the main training function
from scripts.train_model import main
main()
