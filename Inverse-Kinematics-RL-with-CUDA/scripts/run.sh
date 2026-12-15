#!/usr/bin/env bash
# Usage: ./run.sh <mode> [args]   (logs go to results/)
#   test                        CPU correctness tests
#   bench <envs> <spread> <restarts>  GPU vs CPU benchmark
#   sweep <envs>                convergence sweep
#   train <envs> <iters>        train and evaluate the policy
#   eval <goal_range>           evaluate the policy
#   all                         everything (default)
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
MODE="${1:-all}"
THREADS="$(nproc)"
POLICY=reach_policy.pt
[ -f results/reach_policy.pt ] && POLICY=results/reach_policy.pt

cuda_torch() {
    python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null
}

# Pull "X M IK solves/s" out of a log
rate() {
    grep -o '[0-9.]* M IK solves/s' "$1" | cut -d' ' -f1
}

case "$MODE" in
test)
    echo "Running IK Correctness Tests"
    ./build/ik_cpu_ref test | tee results/tests.txt
    ;;
bench)
    N="${2:-65536}"
    S="${3:-0.5}"
    R="${4:-0}"
    echo "Running IK Benchmark"
    echo "   Config: Envs=$N, Spread=$S rad, Restarts=$R"
    ./build/ik_batch "$N" "$S" "$R" | tee results/gpu.txt
    ./build/ik_cpu_ref bench "$N" "$S" 1 "$R" | tee results/cpu1.txt
    ./build/ik_cpu_ref bench "$N" "$S" "$THREADS" "$R" | tee results/cpuN.txt
    g=$(rate results/gpu.txt)
    c1=$(rate results/cpu1.txt)
    cn=$(rate results/cpuN.txt)
    sp1=$(awk "BEGIN{printf \"%.1f\", $g/$c1}")
    spn=$(awk "BEGIN{printf \"%.1f\", $g/$cn}")
    echo "   Speedup: ${sp1}x vs 1 CPU thread, ${spn}x vs $THREADS CPU threads"
    csv=results/benchmark.csv
    [ -f $csv ] || echo "envs,spread,restarts,gpu_M_s,cpu1_M_s,cpuN_M_s,speedup1,speedupN" >$csv
    echo "$N,$S,$R,$g,$c1,$cn,$sp1,$spn" >>$csv
    ;;
sweep)
    echo "Running Convergence Sweep"
    echo "   Config: Envs=${2:-16384}, Threads=$THREADS"
    ./build/ik_cpu_ref sweep "${2:-16384}" "$THREADS" | tee results/convergence_sweep.csv
    ;;
train)
    echo "Running PPO Training"
    echo "   Config: Envs=${2:-4096}, Iterations=${3:-300}"
    if ! cuda_torch; then
        echo "PyTorch with CUDA not found. Install a CUDA build, for example:"
        echo "    pip install torch --index-url https://download.pytorch.org/whl/cu126"
        exit 1
    fi
    python3 ik_rl.py --envs "${2:-4096}" --iters "${3:-300}" --out results/reach_policy.pt
    python3 ik_rl.py --eval results/reach_policy.pt
    ;;
eval)
    G="${2:-0.12}"
    echo "Running Policy Evaluation"
    echo "   Config: Policy=$POLICY, Goal range=+/-$G m"
    if cuda_torch; then
        python3 ik_rl.py --eval "$POLICY" --goal-range "$G"
    fi
    python3 tools/eval_policy_cpu.py --policy "$POLICY" --envs 4096 --goal-range "$G"
    ;;
all)
    "$0" test
    for cfg in "65536 0.5 0" "65536 2.0 0" "65536 2.0 16"; do
        "$0" bench $cfg
    done
    "$0" sweep
    "$0" train
    "$0" eval 0.12
    "$0" eval 0.3
    ;;
*)
    echo "Unknown mode '$MODE'"
    exit 2
    ;;
esac
echo "passed"
