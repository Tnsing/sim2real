"""Collect paired transition data from independent LAFAN1 motion excerpts only."""

import gc
import os
import random
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from any4hdmi.core.format import save_motion, write_manifest
from any4hdmi.utils.mjcf import qpos_names_from_model, resolve_mjcf_path
from loguru import logger
from scipy.spatial.transform import Rotation
from sim2real.sim_env.integrated_sim2sim import IntegratedSim2Sim, IntegratedSim2SimArgs

V = Path(os.environ["FEEDBACK_DIR"])


def sources():
    src = V / "lafan1_g1"
    out = V / "train_lafan"
    ref = "hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml"
    model = mujoco.MjModel.from_xml_path(str(resolve_mjcf_path(ref)))
    names = qpos_names_from_model(model)
    assert len(names) == 36
    files = []
    # 36 training excerpts and four reserved for the first calibration check.
    for j, p in enumerate(sorted(src.glob("*.csv"))):
        dest = out / "motions" / (p.stem + ".npz")
        if not dest.exists():
            raw = np.loadtxt(p, delimiter=",")
            offset = (len(raw) - 480) * (0.1 + 0.8 * ((17 * j) % 41) / 41)
            data = raw[int(offset) : int(offset) + 480]
            qpos = data[:, [0, 1, 2, 6, 3, 4, 5] + list(range(7, 36))]
            save_motion(dest, qpos)
        files.append(dest)
    assert len(files) == 40
    write_manifest(
        out,
        dataset_name="independent-lafan-train",
        mjcf=ref,
        timestep=1 / 30,
        qpos_names=names,
        num_motions=40,
        source={"dataset": "LAFAN1 G1"},
        total_hours=len(files) * 16 / 3600,
    )
    return files


def vector(data):
    q = data.qpos.copy()
    v = data.qvel.copy()
    v[3:6] = Rotation.from_quat(q[[4, 5, 6, 3]]).apply(v[3:6])
    return np.r_[q[:7], v[:6], q[7:], v[6:]].astype(np.float32)


def collect(p, policy, dest):
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    args = IntegratedSim2SimArgs(
        policy_config=str(policy),
        motion_path=str(p),
        headless=True,
        run_once=True,
        initial_pause_s=0.0,
        seed=0,
        inference_backend="onnx-cpu",
    )
    sim = IntegratedSim2Sim(args)
    old = sim.policy.policy
    records = []

    def wrapped(d):
        action, target, d = old(d)
        # Raw views of the actor inputs. Preserve the history fields before the next call.
        rec = dict(
            s=vector(sim.sim.mj_data), a=action.copy().reshape(-1), f=int(sim.state_processor.motion_t[0])
        )
        for k in ("ref_joint_pos", "ref_root", "proprio", "root_quat_hist"):
            arr = np.asarray(d[k], dtype=np.float32).reshape(-1).copy()
            if k == "proprio":
                arr = arr[-93:]
            if k == "root_quat_hist":
                arr = arr[-8:]
            rec[k] = arr
        records.append(rec)
        return action, target, d

    sim.policy.policy = wrapped
    sim.run()
    assert len(records) > 20, (len(records), list(sim.policy.state_dict))
    rows = {k: np.stack([r[k] for r in records]) for k in records[0]}
    print(
        "collected", p.stem, len(records), rows["f"][:4], rows["f"][-2:], np.mean(rows["s"][:, 2]), flush=True
    )
    np.savez(dest, **rows)
    sim.policy.policy = old


if __name__ == "__main__":
    torch.set_num_threads(1)
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    tag = sys.argv[1] if len(sys.argv) > 1 else "md_orig"
    base = V / tag
    spool = base / "lafan"
    spool.mkdir(exist_ok=True, parents=True)
    for j, p in enumerate(sources()):
        if len(sys.argv) > 2 and j % 10 != 0:
            continue
        dest = spool / p.name
        if dest.exists():
            continue
        collect(p, base / "policy.yaml", dest)
        gc.collect()
