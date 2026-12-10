from pathlib import Path
import csv, json, hashlib, itertools
from datetime import datetime
import numpy as np
P = Path(__file__).resolve().parents[1]
models = 'DLinear TimeXer iTransformer NBEATSx PatchTST CrossLinear'.split()
markets = 'NP PJM BE FR DE'.split()
