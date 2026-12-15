"""Evaluate reach_policy.pt"""

import argparse
import collections
import ctypes
import io
import os
import pickle
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOF = 7
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], np.float32)
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], np.float32)
HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], np.float32)


class IKLib:
    """ctypes wrapper around libik_cpu_ref.so. Arrays are float32 [rows, N]."""

    def __init__(self, path, threads):
        self.lib = ctypes.CDLL(path)
        i, f, u, p = ctypes.c_int, ctypes.c_float, ctypes.c_uint, ctypes.c_void_p
        self.lib.ik_ref_fk.argtypes = [i, p, p]
        self.lib.ik_ref_solve.argtypes = [i, p, p, p, p, i, f, f, f, f, f, i, u]
        self.lib.ik_ref_set_threads.argtypes = [i]
        self.lib.ik_ref_init()
        self.lib.ik_ref_set_threads(threads)

    def fk(self, q):
        pose = np.empty((7, q.shape[1]), np.float32)
        self.lib.ik_ref_fk(q.shape[1], q.ctypes.data, pose.ctypes.data)
        return pose

    def solve(self, target, q, max_iters=20):
        n = q.shape[1]
        err = np.empty((2, n), np.float32)
        iters = np.empty(n, np.int32)
        args = (max_iters, 1e-4, 1e-3, 1e-2, 0.5, 0.5, 0, 0)
        self.lib.ik_ref_solve(
            n, target.ctypes.data, q.ctypes.data, err.ctypes.data, iters.ctypes.data, *args
        )
        return err


def load_state_dict(path):
    """Read a PyTorch state dict as numpy arrays (PyTorch not required)."""
    try:
        import torch

        return {k: v.numpy() for k, v in torch.load(path, map_location="cpu").items()}
    except ImportError:
        pass

    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split("/")[0]

    class Unpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "OrderedDict":
                return collections.OrderedDict
            if name == "_rebuild_tensor_v2":
                return lambda st, off, size, stride, *_: np.array(
                    np.lib.stride_tricks.as_strided(
                        st[off:], size, [s * st.itemsize for s in stride]
                    )
                )
            if name == "FloatStorage":
                return np.float32
            raise pickle.UnpicklingError(f"unsupported {mod}.{name}")

        def persistent_load(self, pid):
            dtype, key = pid[1], pid[2]
            return np.frombuffer(zf.read(f"{prefix}/data/{key}"), dtype=dtype)

    return Unpickler(io.BytesIO(zf.read(f"{prefix}/data.pkl"))).load()


class Policy:
    """Mean action of the actor network."""

    def __init__(self, sd):
        self.layers = [(sd[f"actor.{i}.weight"], sd[f"actor.{i}.bias"]) for i in (0, 2, 4)]
        self.std = np.exp(sd["log_std"])

    def __call__(self, x):
        for k, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if k < 2:
                x = np.tanh(x)
        return x


class CpuReachEnv:
    """Same task as GpuReachEnv in ik_rl.py."""

    def __init__(self, ik, n, rng, goal_range, max_steps=64, max_delta=0.03):
        self.ik, self.N, self.rng = ik, n, rng
        self.goal_range, self.max_steps, self.max_delta = goal_range, max_steps, max_delta
        home_pose = ik.fk(np.ascontiguousarray(HOME[:, None]))
        self.home_pos, self.home_quat = home_pose[:3, 0], home_pose[3:, 0]
        self.reset()

    def reset(self):
        r = self.rng.random
        q = HOME[:, None] + 0.1 * (r((DOF, self.N), dtype=np.float32) * 2 - 1)
        self.q = np.ascontiguousarray(np.clip(q, Q_MIN[:, None], Q_MAX[:, None]))
        offset = (r((self.N, 3), dtype=np.float32) * 2 - 1) * self.goal_range
        self.goal = (self.home_pos + offset).astype(np.float32)
        self.t = 0
        self.pose = self.ik.fk(self.q)

    def obs(self):
        pos = self.pose[:3].T
        t = np.full((self.N, 1), self.t / self.max_steps, np.float32)
        return np.concatenate([self.q.T, pos, self.goal, self.goal - pos, t], axis=1)

    def step(self, action):
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        target = np.empty((7, self.N), np.float32)
        target[:3] = self.pose[:3] + a.T * self.max_delta
        target[3:] = self.home_quat[:, None]
        err = self.ik.solve(target, self.q)
        self.pose = self.ik.fk(self.q)
        dist = np.linalg.norm(self.pose[:3].T - self.goal, axis=1)
        ik_fail = err[0] > 1e-3
        reward = -5.0 * dist - 0.01 * (a**2).sum(1) - 0.1 * ik_fail + (dist < 0.02)
        self.t += 1
        return dist, ik_fail, reward


def evaluate(env, act, episodes):
    init, final, first_hit, fails, returns = [], [], [], [], []
    for _ in range(episodes):
        env.reset()
        init.append(np.linalg.norm(env.pose[:3].T - env.goal, axis=1))
        hit_step = np.full(env.N, -1)
        ret = np.zeros(env.N)
        for t in range(env.max_steps):
            dist, fail, rew = env.step(act(env.obs()))
            ret += rew
            fails.append(fail.mean())
            hit_step[(dist < 0.02) & (hit_step < 0)] = t + 1
        final.append(dist)
        first_hit.append(hit_step)
        returns.append(ret)
    final, hits = np.concatenate(final), np.concatenate(first_hit)
    return {
        "initial dist (m)": np.concatenate(init).mean(),
        "final dist (m)": final.mean(),
        "median final dist (m)": np.median(final),
        "success @ end (%)": 100 * (final < 0.02).mean(),
        "reached goal ever (%)": 100 * (hits > 0).mean(),
        "mean first-hit step": hits[hits > 0].mean() if (hits > 0).any() else float("nan"),
        "IK fail rate (%)": 100 * np.mean(fails),
        "episode return": np.concatenate(returns).mean(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=os.path.join(ROOT, "reach_policy.pt"))
    p.add_argument("--lib", default=os.path.join(ROOT, "build", "libik_cpu_ref.so"))
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--threads", type=int, default=0, help="0 = all cores")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--goal-range", type=float, default=0.12)
    args = p.parse_args()

    ik = IKLib(args.lib, args.threads)
    policy = Policy(load_state_dict(args.policy))
    print(f"policy: {args.policy}  (exploration std = {np.round(policy.std, 3).tolist()})")
    print(
        f"envs={args.envs} x episodes={args.episodes}, 64 steps each, "
        f"goal range +/-{args.goal_range} m, CPU reference IK\n"
    )

    act_rng = np.random.default_rng(args.seed + 1)
    controllers = {
        "trained policy (mean action)": policy,
        "zero action": lambda o: np.zeros((len(o), 3), np.float32),
        "random action": lambda o: act_rng.uniform(-1, 1, (len(o), 3)).astype(np.float32),
    }
    rows = {}
    for name, act in controllers.items():
        rng = np.random.default_rng(args.seed)  # same goals for every controller
        env = CpuReachEnv(ik, args.envs, rng, args.goal_range)
        rows[name] = evaluate(env, act, args.episodes)

    keys = list(rows[name])
    w = max(map(len, keys))
    print(" " * (w + 2) + "".join(f"{n:>30s}" for n in rows))
    for k in keys:
        print(f"{k:<{w}}  " + "".join(f"{rows[n][k]:>30.4f}" for n in rows))


if __name__ == "__main__":
    main()
