"""Learn bilateral, bounded feedback gains from anchored differentiable PartyMimic rollouts.
Only the public proprioceptive inputs and reference positions are used at inference.
"""

import json
import time

import md_fit
import numpy as np
import torch
import torch.nn as nn
from md_fit import Kinematics, V, ex, sparse5_bodies
from partymimic.networks import WorldModel
from partymimic.rotations import (
    mat_to_6d,
    mm3,
    mv3,
    quat_to_mat,
    quat_to_rotvec,
    so3_log,
    yaw_mat,
)
from torch.nn import functional as F

D = "cuda:0"


class Feedback(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.register_buffer(
            "groups", torch.tensor([*range(6), *range(6), 6, 7, 8, *range(9, 16), *range(9, 16)])
        )
        self.register_buffer("units", torch.tensor([0.9, 0.7, 0.45, 0.4]))
        self.register_buffer("alpha", torch.tensor(spec.action_scale_list()))
        self.register_buffer(
            "cap", torch.tensor([0.038] * 12 + [0.031] * 3 + ([0.074] * 4 + [0.045, 0.009, 0.009]) * 2)
        )
        self.gain = nn.Parameter(torch.zeros(16, 4))

    def forward(self, q, qd, j):
        vel = (j[..., 2, :] - j[..., 0, :]) * 0.5
        x = torch.stack(
            [j[..., 1, :] - q, vel - 0.02 * qd, vel, j[..., 2, :] + j[..., 0, :] - 2 * j[..., 1, :]], -1
        )
        w = torch.tanh(self.gain)[self.groups] * self.units
        a = (x * w).sum(-1)
        return torch.tanh(a / self.cap) * (self.cap / self.alpha)


class WithFeedback(nn.Module):
    def __init__(self, base, adapt):
        super().__init__()
        self.base = base
        self.correct = Feedback(ex.SPEC)
        self.correct.gain.data.copy_(torch.tensor(adapt["gains"]))

    def forward(self, proprio, root_quat_hist, ref_joint_pos, ref_root):
        a = self.base(proprio, root_quat_hist, ref_joint_pos, ref_root)
        row = proprio.view(10, 93)[-1]
        return a + self.correct(row[:29] + self.base.core.q0, row[29:58], ref_joint_pos.view(13, 29))


def load_trajectories():
    paths = sorted((V / "md_smooth/extra").glob("*.npz"))
    assert len(paths) == 40
    train = [p for n, p in enumerate(paths) if n % 5]
    data = []
    for p in train:
        with np.load(p) as row:
            data.append(
                {k: row[k] for k in ["s", "a", "proprio", "root_quat_hist", "ref_root", "ref_joint_pos"]}
            )
    assert len({len(d["s"]) for d in data}) == 1
    return (
        {k: torch.tensor(np.concatenate([d[k] for d in data]), device=D) for k in data[0]},
        len(data[0]["s"]),
        paths,
    )


def shift(r, j, a):
    theta = a["root"]
    Rq = r[:, :, 3:]
    mixed = F.normalize(
        (1 - theta) * Rq[:, :-1]
        + theta * Rq[:, 1:] * torch.where((Rq[:, 1:] * Rq[:, :-1]).sum(-1, keepdim=True) < 0, -1.0, 1.0),
        dim=-1,
    )
    rp = r[:, :-1, :3] + theta * (r[:, 1:, :3] - r[:, :-1, :3])
    c = torch.tensor(a["curvature"], device=D)
    t = torch.tensor(a["lead"], device=D)
    dd = j[:, 4:] - 2 * j[:, 2:-2] + j[:, :-4]
    dd = torch.cat([dd[:, :1], dd[:, :1], dd, dd[:, -1:]], 1)
    d2 = j[:, 2:] - 2 * j[:, 1:-1] + j[:, :-2]
    jp = (
        j[:, :-1]
        + t * (j[:, 1:] - j[:, :-1])
        + torch.clamp(c * dd, -0.035, 0.035)
        + a["smooth"] * torch.cat([d2, d2[:, -1:]], 1)
    )
    R = quat_to_mat(mixed)
    Rt = R[:, 1:-1].transpose(-1, -2)
    Ht = yaw_mat(R[:, 0]).transpose(-1, -2).unsqueeze(1)
    v = (rp[:, 2:] - rp[:, :-2]) / 0.04
    w = (
        quat_to_rotvec(
            ex._qmul(mixed[:, 2:], mixed[:, :-2] * torch.tensor([1.0, -1.0, -1.0, -1.0], device=D))
        )
        / 0.04
    )
    goal = torch.cat(
        [
            mv3(Ht, rp[:, 1:-1] - rp[:, :1]),
            mat_to_6d(mm3(Ht, R[:, 1:-1])),
            mv3(Rt, v),
            mv3(Rt, w),
            jp[:, 1:-1],
            (jp[:, 2:] - jp[:, :-2]) * 2.5,
        ],
        -1,
    )
    return goal.flatten(1), jp[:, 0], R[:, 0]


def learn():
    begin = time.time()
    torch.manual_seed(81)
    torch.backends.cuda.matmul.allow_tf32 = True
    a = json.loads((V / "md_smooth/calibration.json").read_text())
    pi, args = ex.load(str(V / "weights/g1_mlp.pt"))
    pi = pi.to(D).eval().requires_grad_(False)
    spec = ex.SPEC
    kin = Kinematics(spec, D)
    kp = sparse5_bodies(spec.tracked_bodies)[1:]
    corr = Feedback(spec).to(D)
    ck = torch.load(V / "weights/g1_mlp.pt", weights_only=True, map_location=D)
    zdim = ck["wm"]["in_norm.mean"].numel() - 100
    print("context dimensions", zdim)
    assert zdim >= 33
    wm = WorldModel(
        29, zdim, False, hidden=tuple(int(x) for x in args["wm_hidden"].split(",")), structured=True
    ).to(D)
    wm.load_state_dict(ck["wm"])
    wm.eval().requires_grad_(False)
    data, L, paths = load_trajectories()
    s, u, prop, h = data["s"], data["a"], data["proprio"], data["root_quat_hist"]
    print("recordings", len(s), L)
    j = data["ref_joint_pos"].view(-1, 13, 29)
    r = data["ref_root"].view(-1, 13, 7)
    goal, jref, Rref = shift(r, j, a)
    z = pi.encode(goal)
    q0 = torch.tensor(spec.default_joint_pos_list(), device=D)
    assert torch.max((prop[:, :29] + q0 - s[:, 13:42]).abs()) < 0.001
    hist0 = torch.cat([prop, mat_to_6d(mm3(quat_to_mat(h[:, :4]).transpose(-1, -2), Rref))], -1)
    xi = s.new_zeros(len(s), zdim)
    xi[:, 0] = (1.0 - 0.75) / 0.45
    R = quat_to_mat(s[:, 3:7])
    state = (s[:, :3], R, s[:, 7:10], s[:, 10:13], s[:, 13:42], s[:, 42:])
    offset = mm3(quat_to_mat(h[:, :4]), R.transpose(-1, -2))

    def local_rot(rot):
        return mm3(yaw_mat(rot).transpose(-1, -2), rot)

    rp, rR = kin.pose(local_rot(Rref), jref, kp)

    def obs(S, ap, idx):
        p, rot, v, w, q, qd = S
        body_rot = mm3(offset[idx], rot)
        rel = mat_to_6d(mm3(body_rot.transpose(-1, -2), Rref[idx]))
        o = torch.cat((q - q0, qd, mv3(rot.transpose(-1, -2), w), -rot[:, 2, :], ap, rel), -1)
        bp, bR = kin.pose(local_rot(body_rot), q, kp)
        er = so3_log(mm3(rR[idx].transpose(-1, -2), bR))
        e = torch.cat([(bp - rp[idx])[:, 1:].flatten(1), er[:, 1:].flatten(1), er[:, 0]], -1)
        return o, e

    def actor(hist, e, idx):
        return pi(torch.cat([hist, e[:, None, :].expand(-1, 10, -1)], -1), goal[idx], z[idx])

    H, B = 9, 256
    ix = torch.arange(len(s), device=D)
    use = ix[((ix % L) > 15) & ((ix % L) < L - H - 5) & ((s[:, 2] - r[:, 1, 2]).abs() < 0.14)]
    # Ensure the Torch replay reproduces actual ONNX controls on samples used for fitting.
    hist_range = torch.arange(-9, 1, device=D)
    chosen = use[::30]
    o, e = obs(tuple(x[chosen] for x in state), prop[chosen, -29:], chosen)
    hist = hist0[chosen[:, None] + hist_range]
    mae = (actor(hist, e, chosen) - u[chosen]).abs().mean().item()
    print("action replay mae", mae)
    assert mae < 0.005
    measured = wm.step(state, u, prop[:, -29:], xi)
    anchor = [x.roll(-1, 0) - y for x, y in zip(state, measured)]
    body_names = ["pelvis", "torso_link"] + [
        side + "_" + link + "_link"
        for side in ("left", "right")
        for link in ("hip_yaw", "knee", "ankle_roll", "shoulder_yaw", "elbow", "wrist_yaw")
    ]
    kin_loss = Kinematics(spec, D)
    up = s.new_tensor([0.0, 0.0, 1.0])
    kin_loss.tracked_idx = [kin.body_names.index(n) for n in body_names]
    toes = torch.tensor(
        [[0.1, 0.0, -0.02] if "ankle" in n else [0.0, 0.0, 0.0] for n in body_names], device=D
    )

    def local(p, R, q):
        bp, bR = kin_loss.pose(local_rot(R), q, list(range(len(body_names))))
        return bp + mv3(bR, toes) + p[:, None, :] * up

    target = local(r[:, 1, :3], quat_to_mat(r[:, 1, 3:]), j[:, 1])
    steps = torch.arange(H, device=D)
    opt = torch.optim.Adam([corr.gain], lr=0.014, fused=True, capturable=True)

    def update():
        opt.zero_grad(set_to_none=True)
        idx = use[torch.randint(len(use), (B,), device=D)]
        seq = idx[None] + steps[:, None]
        hist = hist0[idx[:, None] + hist_range]
        S = tuple(x[idx] for x in state)
        ap = prop[idx, -29:]
        out = []
        changes = []
        rates = []
        for t in range(H):
            i = seq[t]
            o, e = obs(S, ap, i)
            hist = torch.cat([hist[:, 1:], o[:, None]], 1) if t else hist
            delta = corr(S[4], S[5], j[i])
            act = actor(hist, e, i) + delta
            pred = wm.step(S, act, ap, xi[i])
            S = tuple(x + c[i] for x, c in zip(pred, anchor))
            out.append(S)
            changes.append(delta)
            rates.append(act - ap)
            ap = act
        p, R_, v, w, q, qd = [torch.cat(y) for y in zip(*out)]
        i = seq.flatten() + 1
        err = local(p, R_, q) - target[i]
        mm = (err.square().sum(-1) + 4e-6).sqrt().mean() * 1000.0
        rate = torch.cat(rates).square().sum(-1).mean()
        delta = torch.cat(changes).square().mean()
        pose = ((q - j[i, 1]).square() + 1.0e-5).sqrt().mean()
        vel = (qd - state[5][i]).square().mean()
        preserve = (v - state[2][i]).square().mean() + (w - state[3][i]).square().mean() * 0.25
        cost = mm + 1.15 * rate + 115.0 * delta + 8.0 * pose + 0.18 * vel + 20 * preserve
        cost.backward()
        norm = torch.nn.utils.clip_grad_norm_(corr.parameters(), 1.0)
        opt.step()
        return torch.stack((cost.detach(), mm.detach(), rate.detach(), delta.detach().sqrt(), norm))

    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(5):
            print("warmup", update().tolist())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=st):
            vals = update()
        trace = []
        for t in range(395):
            graph.replay()
            trace.append(vals.clone())
            if (t + 1) % 75 == 0:
                print(t + 6, torch.stack(trace[-50:]).mean(0).tolist())
    torch.cuda.current_stream().wait_stream(st)
    assert torch.isfinite(corr.gain).all()
    print("gains", corr.gain.detach().cpu().tanh())
    a.update(
        gains=corr.gain.detach().cpu().tolist(),
        seconds=time.time() - begin,
        replay_error=mae,
        steps=400,
        batch=B,
        horizon=H,
        trajectories=[p.name for i, p in enumerate(paths) if i % 5],
        heldout=[p.name for p in paths[::5]],
    )
    (V / "feedback_log.json").write_text(json.dumps(dict(stats=torch.stack(trace).tolist(), parameters=a)))
    return a


if __name__ == "__main__":
    torch.set_num_threads(1)
    cfg = learn()
    md_fit.export("md_feedback", cfg)
