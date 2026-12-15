# GPU Inverse Kinematics for Reinforcement Learning

This project solves inverse kinematics (IK) for tens of thousands of robot arms at the same time on the GPU, and uses that solver as the action layer of a reinforcement learning (RL) agent.

* **Robot:** 7-joint Franka Panda arm (modified DH parameters, real joint limits).
* **Solver:** damped least squares / Levenberg–Marquardt on the full 6-D pose, with adaptive damping, step clamping, joint-limit clamping, warm starts and optional random restarts. **One CUDA thread solves one environment.**
* **RL:** a PPO agent picks a small Cartesian move (dx, dy, dz) for the end effector each step; the CUDA solver turns it into joint angles. Environment, IK, policy and PPO update all stay on the GPU.
* **CPU reference:** the *same* `ik_batch.cu` source is also compiled with g++ (through a small CUDA shim) for unit tests, a CPU speed baseline, and GPU-free evaluation of the trained policy.

Built and tuned for an RTX 4070 Ti SUPER (Ada, compute capability 8.9, `sm_89`, 66 SMs).

## Quick start

`assignment_config.yaml` follows the same format as [IntroToGPUAssignments](https://github.com/steve1442/IntroToGPUAssignments): `run_assignments.sh` reads it, runs `scripts/build.sh` once, then runs `scripts/run.sh` once per `run:` entry, passing each entry as arguments.

```bash
cd scripts
./build.sh --target default        # GPU benchmark + CPU reference + PyTorch extension (--target cpu: no GPU needed)
./run.sh test                      # CPU correctness tests of the kernel
./run.sh bench 65536 0.5 0         # GPU vs CPU: [envs] [goal spread rad] [restarts]
./run.sh sweep 16384               # convergence vs spread / iterations / restarts
./run.sh train 4096 300            # PPO: [envs] [iterations], then evaluates the new policy
./run.sh eval 0.12                 # evaluate reach_policy.pt: [goal box half-width m]
./run.sh                           # everything above with default arguments
```

Every mode prints `passed` on success and saves its logs under `results/` (`results/benchmark.csv` collects the speedups). `ARCH=sm_86 ./build.sh` targets a different GPU (also set `TORCH_CUDA_ARCH_LIST`, e.g. `8.6`, for the PyTorch extension).

## Files

| File | What it does |
|---|---|
| `ik_batch.cu` | CUDA IK solver (FK, Jacobian, 6×6 Cholesky, LM loop, restarts) and the standalone GPU benchmark |
| `ik_torch_ext.cu` | PyTorch binding: `ik.solve(target, q, ...)` and `ik.fk(q)` on GPU tensors |
| `ik_rl.py` | Batched reaching environment + PPO training, and `--eval` for a saved policy |
| `reach_policy.pt` | Trained policy (300 PPO iterations, 4096 envs) |
| `cpu_ref/ik_cpu_ref.cpp` | CPU build of the kernel: tests, CPU benchmark, convergence sweep, C API |
| `cpu_ref/host_shim/cuda_runtime.h` | Minimal stand-in for the CUDA headers so g++ can compile the kernel |
| `tools/eval_policy_cpu.py` | Evaluate `reach_policy.pt` with numpy + the CPU reference (no GPU, no PyTorch needed) |
| `assignment_config.yaml`, `scripts/build.sh`, `scripts/run.sh`, `Makefile` | Submission config and build / run scripts |

## Requirements

* NVIDIA GPU and driver, CUDA Toolkit (`nvcc`) matching your PyTorch build
* `g++` with OpenMP, GNU `make`
* Python 3 with `numpy`; a **CUDA build** of `torch` and `ninja` for RL training (`requirements.txt`; `./run.sh train` explains what is missing if CUDA PyTorch is not found)

## Individual commands

```bash
make                       # GPU benchmark + CPU reference
make test                  # correctness tests (no GPU needed)
./build/ik_batch 65536 0.5 0      # [num_envs] [goal spread rad] [restarts]
./build/ik_cpu_ref bench 65536 0.5 1 0   # CPU: [num_envs] [spread] [threads] [restarts]
./build/ik_cpu_ref sweep 16384           # convergence vs spread / iterations / restarts (CSV)
make regs                  # registers and spills per kernel (ptxas -v)
python ik_rl.py --envs 4096 --iters 300  # train (first run compiles the extension, ~1 min)
python ik_rl.py --eval reach_policy.pt --goal-range 0.2
python tools/eval_policy_cpu.py --goal-range 0.2
```

*Goal spread* is how far (in radians per joint) the random goal configuration is from the start. Small values (≤0.5) look like RL steps; large values (2–3) are hard global IK problems where restarts help.

## Results (measured with the CPU reference of the kernel)

Correctness tests: FK matches the published Panda flange position at the ready pose to 0.12 mm; the analytic Jacobian matches finite differences to 1.6e-4; every converged solution is re-checked with FK and stays inside the joint limits.

| Goal spread (rad) | Converged, 40 iters | + 4 restarts | + 16 restarts | Mean iters (no restarts) |
|---|---|---|---|---|
| 0.1 | 100% | 100% | 100% | 2.0 |
| 0.5 | 100% | 100% | 100% | 3.5 |
| 1.0 | 87.6% | 93.1% | 98.1% | 9.8 |
| 2.0 | 39.2% | 65.6% | 86.4% | 28.5 |
| 3.0 | 27.8% | 54.2% | 78.5% | 32.4 |

Trained policy (`reach_policy.pt`, mean action, 8192 episodes of 64 steps):

| Goal box (± m) | Success at episode end (< 2 cm) | Final distance (mean) | Steps to first reach | IK failure rate |
|---|---|---|---|---|
| 0.12 (training) | 100.0% | 4.5 mm | 3.1 | 0.0% |
| 0.20 | 99.9% | 5.3 mm | 5.0 | 0.6% |
| 0.30 | 89.3% | 13.3 mm | 7.4 | 10.3% |

GPU vs CPU on an RTX 4070 Ti SUPER (65,536 problems per batch, same kernel source, identical inputs; CPU = 16 threads of the host, `./run.sh bench`):

| Goal spread | Restarts | Mean iters | GPU time / batch | GPU M solves/s | CPU 1 thread M/s | CPU 16 threads M/s | Speedup vs 1 / 16 threads |
|---|---|---|---|---|---|---|---|
| 0.5 rad (RL-sized) | 0 | 3.45 | 0.035 ms | 1,850.6 | 1.35 | 14.13 | 1,370× / 131× |
| 2.0 rad | 0 | 28.36 | 0.216 ms | 304.0 | 0.187 | 1.97 | 1,625× / 155× |
| 2.0 rad | 16 | 199.76 | 3.668 ms | 17.9 | 0.026 | 0.271 | 698× / 66× |

16 restarts do 7.0× more iterations; that costs the CPU 7.3× more time but the GPU 17.0×, because a warp keeps running until its slowest lane converges. Divergence therefore halves the speedup.

## Using the solver from PyTorch

```python
import ik_rl
ik = ik_rl.load_ik()
err, iters = ik.solve(target, q, max_iters=20, restarts=0)  # target [7,N], q [7,N] float32 CUDA, q updated in place
pose = ik.fk(q)                                             # [7,N]: x y z qw qx qy qz
```

Tensors use the solver's structure-of-arrays layout (`[7, N]`), so every warp reads consecutive addresses.

## Code style

C++/CUDA is formatted with `clang-format` (`.clang-format`), Python with `black` and checked with `ruff` (`pyproject.toml`):

```bash
clang-format -i ik_batch.cu ik_torch_ext.cu cpu_ref/*.cpp cpu_ref/host_shim/*.h
black ik_rl.py tools/eval_policy_cpu.py && ruff check .
```
