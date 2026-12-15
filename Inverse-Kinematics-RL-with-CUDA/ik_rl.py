"""Batched reaching task + PPO on the GPU, using the CUDA IK solver.

Train:    python ik_rl.py --envs 4096 --iters 300
Evaluate: python ik_rl.py --eval reach_policy.pt
"""

import argparse
import os
import time

import torch
from torch import nn
from torch.utils.cpp_extension import load

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")  # RTX 4070 Ti SUPER
HERE = os.path.dirname(os.path.abspath(__file__))
ik = None

DOF = 7
Q_MIN = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973]
Q_MAX = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]


def load_ik(verbose=False):
    """Compile (first run only) and load the CUDA extension."""
    global ik
    if ik is None:
        ik = load(
            name="ik_ext",
            sources=[os.path.join(HERE, "ik_torch_ext.cu")],
            extra_cuda_cflags=["-O3"],
            extra_include_paths=[HERE],
            verbose=verbose,
        )
        ik.init()
    return ik


class GpuReachEnv:
    """Move the hand to a random goal near the home pose. q is [DOF, N]."""

    obs_dim = DOF + 3 + 3 + 3 + 1
    act_dim = 3

    def __init__(self, n, max_steps=64, max_delta=0.03, goal_range=0.12, ik_iters=20):
        self.N, self.max_steps, self.max_delta = n, max_steps, max_delta
        self.goal_range, self.ik_iters = goal_range, ik_iters
        f = self.f = {"device": "cuda", "dtype": torch.float32}
        self.qmin = torch.tensor(Q_MIN, **f)[:, None]
        self.qmax = torch.tensor(Q_MAX, **f)[:, None]
        self.home = torch.tensor(HOME, **f)[:, None].contiguous()
        home_pose = ik.fk(self.home)
        self.home_pos = home_pose[:3, 0].clone()
        self.home_quat = home_pose[3:, 0].clone()
        self.q = torch.zeros(DOF, n, **f)
        self.goal = torch.zeros(n, 3, **f)
        self.t = torch.zeros(n, dtype=torch.long, device="cuda")
        self.reset(torch.ones(n, dtype=torch.bool, device="cuda"))

    def reset(self, mask):
        q = self.home + 0.1 * (torch.rand(DOF, self.N, **self.f) * 2 - 1)
        q = torch.max(torch.min(q, self.qmax), self.qmin)
        self.q.copy_(torch.where(mask[None], q, self.q))  # keep the [7, N] layout
        goal = self.home_pos + (torch.rand(self.N, 3, **self.f) * 2 - 1) * self.goal_range
        self.goal = torch.where(mask[:, None], goal, self.goal)
        self.t = self.t.masked_fill(mask, 0)
        self.pose = ik.fk(self.q)

    def obs(self):
        pos = self.pose[:3].T
        t = (self.t.float() / self.max_steps)[:, None]
        return torch.cat([self.q.T, pos, self.goal, self.goal - pos, t], dim=1)

    def step(self, action):
        a = action.clamp(-1.0, 1.0)
        target = torch.empty(7, self.N, **self.f)
        target[:3] = self.pose[:3] + a.T * self.max_delta
        target[3:] = self.home_quat[:, None]
        err, _ = ik.solve(target, self.q, max_iters=self.ik_iters)  # updates q in place
        self.pose = ik.fk(self.q)

        dist = (self.pose[:3].T - self.goal).norm(dim=1)
        self.last_dist = dist  # before any reset
        hit = (dist < 0.02).float()
        ik_fail = (err[0] > 1e-3).float()
        reward = -5.0 * dist - 0.01 * (a**2).sum(1) - 0.1 * ik_fail + hit

        self.t += 1
        done = self.t >= self.max_steps
        info = torch.stack([dist.mean(), hit.mean(), ik_fail.mean()])  # stays on GPU
        if done.any():
            self.reset(done)
        return self.obs(), reward, done.float(), info


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()

        def mlp(out):
            return nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, out),
            )

        self.actor, self.critic = mlp(act_dim), mlp(1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def train(args):
    env = GpuReachEnv(args.envs)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr)
    H, N, B = args.horizon, args.envs, args.horizon * args.envs
    gamma, lam, clip = 0.99, 0.95, 0.2

    obs = env.obs()
    for it in range(args.iters):
        t0 = time.time()
        obs_b = torch.zeros(H, N, env.obs_dim, device="cuda")
        act_b = torch.zeros(H, N, env.act_dim, device="cuda")
        logp_b, val_b, rew_b, done_b = (torch.zeros(H, N, device="cuda") for _ in range(4))
        stats = torch.zeros(3, device="cuda")

        # Rollout
        for t in range(H):
            with torch.no_grad():
                d = ac.dist(obs)
                a = d.sample()
                logp_b[t], val_b[t] = d.log_prob(a).sum(-1), ac.value(obs)
            obs_b[t], act_b[t] = obs, a
            obs, rew_b[t], done_b[t], info = env.step(a)
            stats += info

        # Advantages (GAE)
        with torch.no_grad():
            next_v = ac.value(obs)
        adv = torch.zeros_like(rew_b)
        gae = 0
        for t in reversed(range(H)):
            nonterm = 1.0 - done_b[t]
            delta = rew_b[t] + gamma * next_v * nonterm - val_b[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
            next_v = val_b[t]
        ret = (adv + val_b).reshape(B)
        b_obs, b_act, b_logp = obs_b.reshape(B, -1), act_b.reshape(B, -1), logp_b.reshape(B)
        b_adv = adv.reshape(B)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # PPO update
        mb = B // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(B, device="cuda")
            for i in range(0, B, mb):
                idx = perm[i : i + mb]
                ratio = (ac.dist(b_obs[idx]).log_prob(b_act[idx]).sum(-1) - b_logp[idx]).exp()
                pg = -torch.min(
                    ratio * b_adv[idx], ratio.clamp(1 - clip, 1 + clip) * b_adv[idx]
                ).mean()
                vl = 0.5 * ((ac.value(b_obs[idx]) - ret[idx]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                (pg + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 1.0)
                opt.step()

        if it % 5 == 0 or it == args.iters - 1:
            torch.cuda.synchronize()
            sps = B / (time.time() - t0)
            dist_m, succ, fail = (stats / H).tolist()
            print(
                f"it {it:4d} | rew/step {rew_b.mean().item():7.3f} | dist {dist_m:.3f} m | "
                f"success {succ * 100:5.1f}% | ik_fail {fail * 100:4.1f}% | "
                f"{sps / 1e3:7.1f}k env-steps/s"
            )

    torch.save(ac.state_dict(), args.out)
    print(f"saved {args.out}")


@torch.no_grad()
def evaluate(args):
    """Run the policy's mean action for full episodes."""
    env = GpuReachEnv(args.envs, goal_range=args.goal_range)
    ac = ActorCritic(env.obs_dim, env.act_dim).cuda()
    ac.load_state_dict(torch.load(args.eval, map_location="cuda"))

    final, ever, fails = [], [], []
    t0 = time.time()
    for _ in range(args.episodes):
        env.reset(torch.ones(env.N, dtype=torch.bool, device="cuda"))
        obs = env.obs()
        reached = torch.zeros(env.N, dtype=torch.bool, device="cuda")
        for _ in range(env.max_steps):
            obs, _, _, info = env.step(ac.actor(obs))
            fails.append(info[2])
            reached |= env.last_dist < 0.02
        final.append(env.last_dist)
        ever.append(reached)
    torch.cuda.synchronize()
    sps = args.episodes * env.max_steps * env.N / (time.time() - t0)

    def pct(x):
        return x.float().mean().item() * 100

    fd = torch.cat(final)
    print(f"episodes: {args.episodes} x {env.N} envs, goal range +/-{args.goal_range} m")
    print(f"final dist  mean {fd.mean().item():.4f} m, median {fd.median().item():.4f} m")
    print(
        f"success at episode end {pct(fd < 0.02):.2f}%, "
        f"reached goal at any step {pct(torch.cat(ever)):.2f}%"
    )
    print(f"IK fail rate {pct(torch.stack(fails)):.2f}%, {sps / 1e3:.1f}k env-steps/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(HERE, "reach_policy.pt"))
    p.add_argument("--eval", metavar="POLICY", help="evaluate a saved policy")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--goal-range", type=float, default=0.12)
    p.add_argument("--verbose-build", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("ik_rl.py needs a CUDA GPU (use tools/eval_policy_cpu.py without one)")
    load_ik(args.verbose_build)
    torch.manual_seed(args.seed)
    if args.eval:
        evaluate(args)
    else:
        train(args)
