"""python read_example.py ../assets/CASE__train.npz"""
import sys
from pathlib import Path
import numpy as np
p=Path(sys.argv[1])
with np.load(p,allow_pickle=False) as data:
    for key in data.files:
        print(key, data[key].shape, data[key].dtype)
    print("trajectory",int(data["trajectory_ids"][0]),"time",data["times"][[0,-1]])
