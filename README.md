# GPU Inverse Kinematics for Reinforcement Learning

This project solves inverse kinematics (IK) for tens of thousands of robot arms at the same time on the GPU, and uses that solver as the action layer of a reinforcement learning (RL) agent.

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
* Needed only to run the Python RL portion 
  * Python 3 with `numpy`; a **CUDA build** of `torch` and `ninja` for RL training (`requirements.txt`; `./run.sh train` explains what is missing if CUDA PyTorch is not found)

## Exactly the steps I used to run my code 
### (Note python dependencies except pyyaml are needed for the RL training and isnt really part of the actual GPU code)
```
python3 -m venv .venv
source .venv/bin/activate
pip install pyyaml
python3 -m pip install ninja numpy
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu126
./run_assignments.sh assignment_config.yaml
```
