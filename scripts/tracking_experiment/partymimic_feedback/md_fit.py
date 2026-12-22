"""Fit a low-dimensional preview correction on executed training trajectories and export one ONNX."""

import hashlib
import json
import os
import sys
from pathlib import Path

import export_deploy_onnx as ex
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import yaml
from partymimic.kinematics import Kinematics
from partymimic.motion import sparse5_bodies
from scipy.spatial.transform import Rotation
from torch.nn import functional as F

V = Path(os.environ["FEEDBACK_DIR"])


def fit():
    # i=0 is the root; the two sides use the same temporal parameters.
    groups = torch.tensor([*range(1, 7), *range(1, 7), 7, 8, 9, *range(10, 17), *range(10, 17)])
    samples = []
    files = sorted((V / "md_orig/lafan").glob("*.npz"))
    assert len(files) == 40
    for i, p in enumerate(files):
        if i % 10 == 0:
            continue
        with np.load(p) as x:
            s = x["s"]
            r = x["ref_root"].reshape(-1, 12, 7)
            jp = x["ref_joint_pos"].reshape(-1, 12, 29)

            # Absolute xy/yaw are not observable; fit height, root tilt and all joints.
            def feat(q, rot):
                R = Rotation.from_quat(rot[:, [4, 5, 6, 3]]).as_matrix()
                return np.c_[rot[:, 2] * 3, R[:, 2, :2], q]

            y = feat(s[:, 13:42], s[:, :7])
            target = feat(jp[:, 1], r[:, 1])
            valid = np.abs(y[:, 0] - target[:, 0]) < 0.42
            valid[:15] = False
            valid[-9:] = False
            # First-order sensitivity to advancing the physically executed trajectory,
            # plus local acceleration sensitivity. Avoid assuming a precise inverse model.
            dy = np.roll(y, -1, axis=0) - y
            dd = np.roll(y, -2, axis=0) - 2 * y + np.roll(y, 2, axis=0)
            samples.append(np.stack([y - target, dy, dd], -1)[valid])
    data = torch.from_numpy(np.concatenate(samples)).float()
    g = torch.cat([torch.zeros(3, dtype=torch.long), groups])
    param = torch.zeros(2, 17, requires_grad=True)
    opt = torch.optim.Adam([param], lr=0.065)
    # Time advance is estimated in frames. Regularize joint differences from the body average.
    for i in range(180):
        opt.zero_grad()
        lead, curv = param[0, g], param[1, g]
        err = data[:, :, 0] + lead * data[:, :, 1] + curv * data[:, :, 2]
        cost = (err.square() + 0.000036).sqrt().mean()
        loss = cost + 0.0010 * (lead - lead.mean()).square().mean() + 0.003 * curv.square().mean()
        loss.backward()
        opt.step()
        if i in (0, 179):
            print("robust error", i, cost.item())
    lead = param.detach()[0].clamp(0.0, 1.32)
    curv = param.detach()[1].clamp(-0.38, 0.2)
    return dict(
        lead=lead[groups].tolist(),
        root=float(lead[0]),
        curvature=curv[groups].tolist(),
        samples=len(data),
        train=[f.name for i, f in enumerate(files) if i % 10],
        calibration=[f.name for i, f in enumerate(files) if i % 10 == 0],
    )


class Preview(nn.Module):
    def __init__(self, core, adapt):
        super().__init__()
        self.core = core
        self.register_buffer("shift", torch.tensor(adapt["lead"]))
        self.register_buffer("bend", torch.tensor(adapt["curvature"]))
        self.smooth = adapt.get("smooth", 0.0)
        self.t = adapt["root"]

    def quat(self, a, b):
        b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
        return F.normalize(a + self.t * (b - a), dim=-1)

    def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
        h = root_quat_hist.view(10, 8)
        r = ref_root.view(13, 7)
        j = ref_joint_pos.view(13, 29)
        dh = torch.cat([h[1:, 4:], r[1:2, 3:]], 0)
        hist = torch.cat((h[:, :4], self.quat(h[:, 4:], dh)), 1)
        roots = torch.cat(
            (r[:-1, :3] + self.t * (r[1:, :3] - r[:-1, :3]), self.quat(r[:-1, 3:], r[1:, 3:])), 1
        )
        dd = j[4:] - 2 * j[2:-2] + j[:-4]
        dd = torch.cat([dd[:1], dd[:1], dd, dd[-1:]], 0)
        jp = j[:-1] + self.shift * (j[1:] - j[:-1]) + torch.clamp(self.bend * dd, -0.035, 0.035)
        if self.smooth:
            d2 = j[2:] - 2 * j[1:-1] + j[:-2]
            jp = jp + self.smooth * torch.cat([d2, d2[-1:]], 0)
        return self.core(proprio, hist.reshape(-1), jp.reshape(-1), roots.reshape(-1))


def export(tag, adapt):
    out = V / tag
    out.mkdir(exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(adapt, indent=2))
    pi, args = ex.load(str(V / "weights/g1_mlp.pt"))
    spec = ex.SPEC
    kin = Kinematics(spec, "cpu")
    core = ex.DeployBlink(
        pi, 10, 10, 29, "kp", kin, sparse5_bodies(spec.tracked_bodies), spec.default_joint_pos_list()
    )
    mod = Preview(core, adapt).eval()
    if "gains" in adapt:
        from md_feedback import WithFeedback

        mod = WithFeedback(mod, adapt).eval()
    names = ["proprio", "root_quat_hist", "ref_joint_pos", "ref_root"]

    def inp(x, i):
        values = [x[n][i - 9 : i + 1].flatten() for n in names[:2]]
        for n, j in zip(names[2:], [29, 7]):
            values.append(np.r_[x[n][i], x[n][i + 1, -j:]])
        return tuple(torch.from_numpy(z).float() for z in values)

    with np.load(V / "md_orig/lafan" / adapt["train"][0]) as x:
        inputs = inp(x, 30)
    model = out / "policy.onnx"
    torch.onnx.export(
        mod, inputs, str(model), input_names=names, output_names=["action"], opset_version=17, dynamo=False
    )
    np.savez(
        model.with_suffix(".check.npz"),
        **{n: x.numpy() for n, x in zip(names, inputs)},
        action=mod(*inputs).detach().numpy(),
    )
    cfg = ex.build_blink(model.name, 11)
    model.with_suffix(".yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model), sess_options=so, providers=["CPUExecutionProvider"])
    peaks = []
    with torch.no_grad():
        for p in adapt["train"][:4]:
            with np.load(V / "md_orig/lafan" / p) as x:
                for i in [20, 124, 260, 500]:
                    ins = inp(x, i)
                    ans = sess.run(None, {n: a.numpy() for n, a in zip(names, ins)})[0]
                    peaks.append(float(abs(mod(*ins).numpy() - ans).max()))
    assert max(peaks) < 1e-3
    print("ONNX parity", max(peaks))
    (out / "parity.json").write_text(
        json.dumps(
            dict(max_error=max(peaks), n=len(peaks), sha256=hashlib.sha256(model.read_bytes()).hexdigest())
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    adapt = fit()
    print("parameters", adapt["root"], adapt["lead"], adapt["curvature"])
    if "smooth" in sys.argv:
        adapt["lead"] = [0.70 * adapt["root"] + 0.30 * x for x in adapt["lead"]]
        adapt["curvature"] = [0.12 * x for x in adapt["curvature"]]
        adapt["smooth"] = 0.20
        export("md_smooth", adapt)
    else:
        export("md_preview", adapt)
