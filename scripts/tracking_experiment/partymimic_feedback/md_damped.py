"""Reduce the velocity and second-difference component of the learned correction."""

import json

import numpy as np
from md_fit import V, export

cfg = json.loads((V / "md_feedback/calibration.json").read_text())
cfg["attenuation"] = [0.80, 0.52, 0.72, 0.38]
cfg["gains"] = np.arctanh(np.tanh(np.asarray(cfg["gains"])) * cfg["attenuation"]).tolist()
cfg["smooth"] = 0.235
export("md_damped", cfg)
