# src/make_requirements.py
# Purpose: Write requirements.txt using the versions installed in THIS venv.

from importlib.metadata import version
from pathlib import Path

# Sirf wo libraries jo app aur training ke liye zaroori hain
PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "streamlit"]

# Notebooks ke liye extra (EDA ke plots)
NOTEBOOK_PACKAGES = ["matplotlib", "seaborn"]

ROOT = Path(__file__).resolve().parent.parent

lines = [f"{pkg}=={version(pkg)}" for pkg in PACKAGES + NOTEBOOK_PACKAGES]
(ROOT / "requirements.txt").write_text("\n".join(lines) + "\n")

print("requirements.txt written:")
print("\n".join(lines))