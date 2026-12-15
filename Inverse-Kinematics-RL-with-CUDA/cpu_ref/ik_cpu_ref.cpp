// CPU build of ik_batch.cu: tests, CPU benchmark, sweep, and a C API for Python.
// Usage: ik_cpu_ref test
//        ik_cpu_ref bench [envs] [spread_rad] [threads] [restarts]
//        ik_cpu_ref sweep [envs] [threads]

#define IK_HOST_EMULATION
#define IK_NO_MAIN
#include "../ik_batch.cu"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <string>

// Run a kernel once per env, like a CUDA grid
template <class F>
static void host_launch(int N, F&& kernel) {
#pragma omp parallel for schedule(static)
    for (int env = 0; env < N; ++env) {
        blockIdx.x = env;
        blockDim.x = 1;
        threadIdx.x = 0;
        kernel();
    }
}

extern "C" {

void ik_ref_init() {
    ik_init_robot();
}

void ik_ref_set_threads(int n) {
    if (n > 0) {
        omp_set_num_threads(n);
    }
}

void ik_ref_fk(int N, const float* q, float* pose) {
    host_launch(N, [&] { fk_pose_kernel(N, q, pose); });
}

void ik_ref_solve(int N, const float* target, float* q, float* err, int* iters, int max_iters,
                  float pos_tol, float ori_tol, float lambda0, float max_step, float ori_w,
                  int restarts, unsigned seed) {
    const IKParams P{max_iters, pos_tol, ori_tol, lambda0, max_step, ori_w, restarts, seed};
    host_launch(N, [&] { ik_kernel(N, target, q, err, iters, P); });
}
}

#ifndef IK_REF_NO_MAIN

static const float kHome[DOF] = {0.f, -0.785f, 0.f, -2.356f, 0.f, 1.571f, 0.785f};

struct Problem {
    int N;
    std::vector<float> q0, q, target, err;
    std::vector<int> iters;
};

static Problem make_problem(int N, float spread, uint32_t seed) {
    Problem p{N,
              std::vector<float>(DOF * N),
              {},
              std::vector<float>(7 * N),
              std::vector<float>(2 * N),
              std::vector<int>(N)};
    host_launch(N,
                [&] { gen_problem_kernel(N, seed, spread, kHome, p.q0.data(), p.target.data()); });
    p.q = p.q0;
    return p;
}

struct Stats {
    double ms, conv_pct, mean_iters, mean_pos_err;
};

// Solve from q0 (best time of reps runs) and summarize
static Stats solve(Problem& p, const IKParams& P, int reps = 1) {
    double best_ms = 1e30;
    for (int r = 0; r < reps; ++r) {
        p.q = p.q0;
        const auto t0 = std::chrono::steady_clock::now();
        host_launch(p.N, [&] {
            ik_kernel(p.N, p.target.data(), p.q.data(), p.err.data(), p.iters.data(), P);
        });
        const auto t1 = std::chrono::steady_clock::now();
        best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    int ok = 0;
    double it = 0, pe = 0;
    for (int i = 0; i < p.N; ++i) {
        const bool s = p.err[i] < P.pos_tol && p.err[p.N + i] < P.ori_tol;
        ok += s;
        it += p.iters[i];
        pe += s ? p.err[i] : 0.0;
    }
    return {best_ms, 100.0 * ok / p.N, it / p.N, ok ? pe / ok : 0.0};
}

static Pose fk(const float (&q)[DOF]) {
    Pose p;
    float J[TASK][DOF];
    fk_jac(q, p, J);
    return p;
}

static int g_fail = 0;

static void check(bool ok, const char* fmt, double a, double b = 0, double c = 0) {
    printf(ok ? "  PASS  " : "  FAIL  ");
    printf(fmt, a, b, c);
    printf("\n");
    g_fail += !ok;
}

static int run_tests() {
    printf("[1] Forward kinematics at the Panda home pose\n");
    {
        float q[DOF];
        std::copy(kHome, kHome + DOF, q);
        const Pose p = fk(q);
        const float ref[3] = {0.3069f, 0.0f, 0.5903f};
        const double d = std::hypot(p.p[0] - ref[0], p.p[1] - ref[1], p.p[2] - ref[2]);
        printf("  flange = (%.4f, %.4f, %.4f) m\n", p.p[0], p.p[1], p.p[2]);
        check(d < 2e-3, "|diff| to reference = %.2e m", d);
        const float* R = p.R;
        const double det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) +
                           R[2] * (R[3] * R[7] - R[4] * R[6]);
        check(std::fabs(det - 1) < 1e-4, "det(R) = %.6f", det);
    }

    printf("[2] Analytic Jacobian vs central finite differences (1000 random q)\n");
    {
        double worst_p = 0, worst_o = 0;
        const float h = 1e-3f;
        for (int s = 0; s < 1000; ++s) {
            float q[DOF];
            for (int j = 0; j < DOF; ++j) {
                q[j] = 0.9f * (c_qmin[j] + rand01(99u, s, j) * (c_qmax[j] - c_qmin[j]));
            }
            Pose p0;
            float J[TASK][DOF];
            fk_jac(q, p0, J);
            for (int c = 0; c < DOF; ++c) {
                float qp[DOF], qm[DOF];
                std::copy(q, q + DOF, qp);
                std::copy(q, q + DOF, qm);
                qp[c] += h;
                qm[c] -= h;
                const Pose pp = fk(qp), pm = fk(qm);
                for (int r = 0; r < 3; ++r) {
                    const double fd = (pp.p[r] - pm.p[r]) / (2 * h);
                    worst_p = std::max(worst_p, std::fabs(fd - J[r][c]));
                }
                // Angular velocity from S = dR * R^T
                float S[9];
                for (int a = 0; a < 3; ++a) {
                    for (int b = 0; b < 3; ++b) {
                        S[a * 3 + b] = 0;
                        for (int k = 0; k < 3; ++k) {
                            const float dR = (pp.R[a * 3 + k] - pm.R[a * 3 + k]) / (2 * h);
                            S[a * 3 + b] += dR * p0.R[b * 3 + k];
                        }
                    }
                }
                const float wv[3] = {S[7], S[2], S[3]};
                for (int r = 0; r < 3; ++r) {
                    worst_o = std::max(worst_o, (double)std::fabs(wv[r] - J[3 + r][c]));
                }
            }
        }
        check(worst_p < 2e-3, "max |J_pos - FD| = %.2e", worst_p);
        check(worst_o < 2e-3, "max |J_rot - FD| = %.2e", worst_o);
    }

    printf("[3] Quaternion round trip rot -> quat -> rot (1000 random poses)\n");
    {
        double worst = 0;
        for (int s = 0; s < 1000; ++s) {
            float q[DOF], quat[4], R2[9];
            for (int j = 0; j < DOF; ++j) {
                q[j] = c_qmin[j] + rand01(7u, s, j) * (c_qmax[j] - c_qmin[j]);
            }
            const Pose p = fk(q);
            rot_to_quat(p.R, quat);
            quat_to_rot(quat[0], quat[1], quat[2], quat[3], R2);
            for (int k = 0; k < 9; ++k) {
                worst = std::max(worst, (double)std::fabs(R2[k] - p.R[k]));
            }
        }
        check(worst < 1e-5, "max |R - R'| = %.2e", worst);
    }

    printf("[4] IK solves reachable targets (spread 0.5 rad, 4096 problems)\n");
    {
        Problem p = make_problem(4096, 0.5f, 1234u);
        const IKParams P;
        const Stats st = solve(p, P);
        check(st.conv_pct > 95, "converged %.2f%%, mean iters %.2f", st.conv_pct, st.mean_iters);
        double worst = 0;
        int violations = 0;
        for (int i = 0; i < p.N; ++i) {
            float q[DOF];
            for (int j = 0; j < DOF; ++j) {
                q[j] = p.q[j * p.N + i];
                violations += q[j] < c_qmin[j] - 1e-6f || q[j] > c_qmax[j] + 1e-6f;
            }
            if (p.err[i] < P.pos_tol && p.err[p.N + i] < P.ori_tol) {
                const Pose f = fk(q);
                for (int k = 0; k < 3; ++k) {
                    worst = std::max(worst, (double)std::fabs(f.p[k] - p.target[k * p.N + i]));
                }
            }
        }
        check(worst < 2e-4, "FK(solution) matches target position, max err %.2e m", worst);
        check(violations == 0, "all solutions within joint limits (%.0f violations)", violations);
    }

    printf("[5] Warm start: re-solving an already solved batch takes ~0 iterations\n");
    {
        Problem p = make_problem(2048, 0.3f, 42u);
        solve(p, IKParams());
        p.q0 = p.q;
        const Stats st = solve(p, IKParams());
        check(st.mean_iters < 0.5, "mean iters on warm start = %.3f", st.mean_iters);
    }

    printf("[6] Random restarts raise convergence on hard goals (spread 2.0 rad)\n");
    {
        Problem p = make_problem(4096, 2.0f, 1234u);
        IKParams P1;
        P1.restarts = 8;
        P1.seed = 777u;
        const double c0 = solve(p, IKParams()).conv_pct;
        const double c1 = solve(p, P1).conv_pct;
        check(c1 > c0 + 20, "converged %.1f%% -> %.1f%% with 8 restarts", c0, c1);
    }

    printf(g_fail ? "\n%d test(s) FAILED\n" : "\nAll tests passed\n", g_fail);
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    ik_init_robot();
    const std::string mode = argc > 1 ? argv[1] : "test";
    const int N = argc > 2 ? atoi(argv[2]) : 16384;

    if (mode == "test") {
        return run_tests();
    }
    if (mode == "bench") {
        const float spread = argc > 3 ? atof(argv[3]) : 0.5f;
        const int threads = argc > 4 ? atoi(argv[4]) : 1;
        IKParams P;
        P.restarts = argc > 5 ? atoi(argv[5]) : 0;
        P.seed = 777u;
        ik_ref_set_threads(threads);
        Problem p = make_problem(N, spread, 1234u);
        const Stats st = solve(p, P, 3);
        printf("CPU reference: envs=%d, goal spread=%.2f rad, threads=%d, restarts=%d\n", N, spread,
               threads, P.restarts);
        printf("Solve time: %.3f ms per batch  (%.4f M IK solves/s)\n", st.ms,
               N / (st.ms * 1e-3) / 1e6);
        printf("Converged: %.2f%%, mean iters: %.2f, mean pos err (converged): %.2e m\n",
               st.conv_pct, st.mean_iters, st.mean_pos_err);
        return 0;
    }
    if (mode == "sweep") {
        ik_ref_set_threads(argc > 3 ? atoi(argv[3]) : 1);
        printf(
            "spread_rad,max_iters,restarts,converged_pct,mean_iters,ms_per_batch,solves_per_s\n");
        // Restarts are measured at the default 40 iterations
        const int configs[5][2] = {{20, 0}, {40, 0}, {40, 4}, {40, 16}, {100, 0}};
        for (float s : {0.05f, 0.1f, 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f}) {
            for (const auto& c : configs) {
                IKParams P;
                P.max_iters = c[0];
                P.restarts = c[1];
                P.seed = 777u;
                Problem p = make_problem(N, s, 1234u);
                const Stats st = solve(p, P);
                printf("%.2f,%d,%d,%.2f,%.2f,%.2f,%.0f\n", s, c[0], c[1], st.conv_pct,
                       st.mean_iters, st.ms, N / (st.ms * 1e-3));
            }
        }
        return 0;
    }
    fprintf(stderr,
            "usage: %s test | bench [N] [spread] [threads] [restarts] | sweep [N] [threads]\n",
            argv[0]);
    return 2;
}
#endif
