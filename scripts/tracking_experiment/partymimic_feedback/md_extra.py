"""Non-overlapping clips from LAFAN1. Parent time calibration is immutable."""

import gc
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import torch
from loguru import logger
from md_collect import (
    V,
    collect,
    qpos_names_from_model,
    resolve_mjcf_path,
    save_motion,
    write_manifest,
)


def preparation():
    root = V / "train_lafan_extra"
    clips = []
    mjcf = "hf://elijahgalahad/g1_xmls@main/g1-mode_13_15.xml"
    names = qpos_names_from_model(mujoco.MjModel.from_xml_path(str(resolve_mjcf_path(mjcf))))
    for j, p in enumerate(sorted((V / "lafan1_g1").glob("*.csv"))):
        old = np.load(V / "train_lafan/motions" / f"{p.stem}.npz")["qpos"]
        raw = np.loadtxt(p, delimiter=",")
        q = raw[:, [0, 1, 2, 6, 3, 4, 5] + list(range(7, 36))].astype("float32")
        offset = int((len(raw) - 480) * (0.1 + 0.8 * ((17 * j) % 41) / 41))
        assert np.array_equal(q[offset : offset + 480], old)
        beg = len(q) - 360 if offset < len(q) / 2 else 0
        assert beg >= offset + 480 or beg + 360 <= offset
        dest = root / "motions" / f"{p.stem}.npz"
        if not dest.exists():
            save_motion(dest, q[beg : beg + 360])
        clips.append(dest)
    assert len(clips) == 40
    write_manifest(
        root,
        dataset_name="lafan-extra",
        mjcf=mjcf,
        timestep=1 / 30,
        qpos_names=names,
        num_motions=40,
        source={"dataset": "LAFAN1 G1"},
        total_hours=40 * 12 / 3600,
    )
    return clips


def do(p):
    dest = V / tag / "extra" / p.name
    if not dest.exists():
        collect(p, V / tag / "policy.yaml", dest)
        gc.collect()


if __name__ == "__main__":
    tag = sys.argv[1]
    torch.set_num_threads(1)
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    (V / tag / "extra").mkdir(exist_ok=True, parents=True)
    paths = preparation()
    if tag != "md_smooth":
        paths = paths[::5]
    with ProcessPoolExecutor(int(sys.argv[2]), mp_context=multiprocessing.get_context("fork")) as pool:
        list(pool.map(do, paths))
