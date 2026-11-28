# check_setup.py
# Purpose: Verify that all required libraries are installed correctly.

import sys

import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
import sklearn
import joblib
import streamlit

print("Python version      :", sys.version.split()[0])
print("NumPy version       :", np.__version__)
print("Pandas version      :", pd.__version__)
print("Matplotlib version  :", matplotlib.__version__)
print("Seaborn version     :", sns.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("Joblib version      :", joblib.__version__)
print("Streamlit version   :", streamlit.__version__)

# Tiny sanity test: create a small DataFrame
df = pd.DataFrame({"size_sqft": [500, 800, 1000], "price_lakh": [25, 40, 50]})
print("\nSample DataFrame:")
print(df)

print("\nSetup successful! You are ready for Phase 3.")