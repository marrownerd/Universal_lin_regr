# Файл: run_test.py
import numpy as np
from sklearn.datasets import fetch_california_housing

from my_model import LinearRegression

if __name__ == "__main__":
    model = LinearRegression(lr=0.01)
