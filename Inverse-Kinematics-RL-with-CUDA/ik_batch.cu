// Batched inverse kinematics for a Franka Panda arm

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(x)                                                                       \
    do {                                                                                    \
        cudaError_t err_ = (x);                                                             \
        if (err_ != cudaSuccess) {                                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                    __LINE__);                                                              \
            exit(1);                                                                        \
        }                                                                                   \
    } while (0)

constexpr int DOF = 7;   // joints
constexpr int TASK = 6;  // pose error rows

// Robot model data shared by all threads
__constant__ float c_a[DOF], c_d[DOF];
__constant__ float c_sa[DOF], c_ca[DOF];  // sin and cos of alpha
__constant__ float c_qmin[DOF], c_qmax[DOF];
__constant__ float c_flange;

struct IKParams {
    int max_iters = 40;
    float pos_tol = 1e-4f;  // m
    float ori_tol = 1e-3f;  // rad
    float lambda0 = 1e-2f;  // initial damping
    float max_step = 0.5f;  // max joint step (rad)
    float ori_w = 0.5f;     // orientation weight
    int restarts = 0;       // random restarts (0 = off)
    uint32_t seed = 0u;
};

struct Pose {
    float p[3];
    float R[9];  // row-major
};

template <int n>
__device__ __forceinline__ void copy_n(float* dst, const float* src) {
#pragma unroll
    for (int i = 0; i < n; ++i) {
        dst[i] = src[i];
    }
}

// Forward kinematics and Jacobian at the flange
__device__ __forceinline__ void fk_jac(const float (&q)[DOF], Pose& out, float (&J)[TASK][DOF]) {
    float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float p[3] = {0, 0, 0};
    float zs[DOF][3], ps[DOF][3];

#pragma unroll
    for (int i = 0; i < DOF; ++i) {
        float st, ct;
        sincosf(q[i], &st, &ct);
        const float sa = c_sa[i], ca = c_ca[i];

        // Modified DH link transform
        const float L[9] = {ct, -st, 0.f, st * ca, ct * ca, -sa, st * sa, ct * sa, ca};
        const float lt[3] = {c_a[i], -sa * c_d[i], ca * c_d[i]};

        p[0] += R[0] * lt[0] + R[1] * lt[1] + R[2] * lt[2];
        p[1] += R[3] * lt[0] + R[4] * lt[1] + R[5] * lt[2];
        p[2] += R[6] * lt[0] + R[7] * lt[1] + R[8] * lt[2];

        float Rn[9];
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                Rn[r * 3 + c] = R[r * 3 + 0] * L[0 * 3 + c] + R[r * 3 + 1] * L[1 * 3 + c] +
                                R[r * 3 + 2] * L[2 * 3 + c];
            }
        }
        copy_n<9>(R, Rn);

        // Joint axis and origin
        zs[i][0] = R[2];
        zs[i][1] = R[5];
        zs[i][2] = R[8];
        copy_n<3>(ps[i], p);
    }

    // Flange offset along z
    p[0] += R[2] * c_flange;
    p[1] += R[5] * c_flange;
    p[2] += R[8] * c_flange;

#pragma unroll
    for (int i = 0; i < DOF; ++i) {
        const float rx = p[0] - ps[i][0];
        const float ry = p[1] - ps[i][1];
        const float rz = p[2] - ps[i][2];
        const float zx = zs[i][0], zy = zs[i][1], zz = zs[i][2];
        J[0][i] = zy * rz - zz * ry;
        J[1][i] = zz * rx - zx * rz;
        J[2][i] = zx * ry - zy * rx;
        J[3][i] = zx;
        J[4][i] = zy;
        J[5][i] = zz;
    }

    copy_n<3>(out.p, p);
    copy_n<9>(out.R, R);
}

// Position error and orientation error (axis cross products)
__device__ __forceinline__ void pose_error(const Pose& cur, const float (&tp)[3],
                                           const float (&tR)[9], float (&e)[TASK]) {
    e[0] = tp[0] - cur.p[0];
    e[1] = tp[1] - cur.p[1];
    e[2] = tp[2] - cur.p[2];
    float ox = 0.f, oy = 0.f, oz = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        const float ax = cur.R[0 + c], ay = cur.R[3 + c], az = cur.R[6 + c];
        const float bx = tR[0 + c], by = tR[3 + c], bz = tR[6 + c];
        ox += ay * bz - az * by;
        oy += az * bx - ax * bz;
        oz += ax * by - ay * bx;
    }
    e[3] = 0.5f * ox;
    e[4] = 0.5f * oy;
    e[5] = 0.5f * oz;
}

__device__ __forceinline__ void quat_to_rot(float w, float x, float y, float z, float (&R)[9]) {
    const float n = rsqrtf(w * w + x * x + y * y + z * z + 1e-20f);
    w *= n;
    x *= n;
    y *= n;
    z *= n;
    R[0] = 1.f - 2.f * (y * y + z * z);
    R[1] = 2.f * (x * y - z * w);
    R[2] = 2.f * (x * z + y * w);
    R[3] = 2.f * (x * y + z * w);
    R[4] = 1.f - 2.f * (x * x + z * z);
    R[5] = 2.f * (y * z - x * w);
    R[6] = 2.f * (x * z - y * w);
    R[7] = 2.f * (y * z + x * w);
    R[8] = 1.f - 2.f * (x * x + y * y);
}

// Rotation matrix to quaternion (w, x, y, z)
__device__ __forceinline__ void rot_to_quat(const float (&R)[9], float (&q)[4]) {
    const float tr = R[0] + R[4] + R[8];
    float s;
    if (tr > 0.f) {
        s = sqrtf(tr + 1.f) * 2.f;
        q[0] = 0.25f * s;
        q[1] = (R[7] - R[5]) / s;
        q[2] = (R[2] - R[6]) / s;
        q[3] = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        s = sqrtf(1.f + R[0] - R[4] - R[8]) * 2.f;
        q[0] = (R[7] - R[5]) / s;
        q[1] = 0.25f * s;
        q[2] = (R[1] + R[3]) / s;
        q[3] = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        s = sqrtf(1.f + R[4] - R[0] - R[8]) * 2.f;
        q[0] = (R[2] - R[6]) / s;
        q[1] = (R[1] + R[3]) / s;
        q[2] = 0.25f * s;
        q[3] = (R[5] + R[7]) / s;
    } else {
        s = sqrtf(1.f + R[8] - R[0] - R[4]) * 2.f;
        q[0] = (R[3] - R[1]) / s;
        q[1] = (R[2] + R[6]) / s;
        q[2] = (R[5] + R[7]) / s;
        q[3] = 0.25f * s;
    }
}

// Solve A x = b with Cholesky (A is 6x6 SPD, lower triangle used)
__device__ __forceinline__ bool solve_spd6(float (&A)[TASK][TASK], const float (&b)[TASK],
                                           float (&x)[TASK]) {
#pragma unroll
    for (int j = 0; j < TASK; ++j) {
        float s = A[j][j];
#pragma unroll
        for (int k = 0; k < j; ++k) {
            s -= A[j][k] * A[j][k];
        }
        if (s <= 1e-12f) {
            return false;
        }
        const float d = sqrtf(s);
        A[j][j] = d;
        const float inv = 1.f / d;
#pragma unroll
        for (int i = j + 1; i < TASK; ++i) {
            float t = A[i][j];
#pragma unroll
            for (int k = 0; k < j; ++k) {
                t -= A[i][k] * A[j][k];
            }
            A[i][j] = t * inv;
        }
    }
    float y[TASK];
#pragma unroll
    for (int i = 0; i < TASK; ++i) {
        float t = b[i];
#pragma unroll
        for (int k = 0; k < i; ++k) {
            t -= A[i][k] * y[k];
        }
        y[i] = t / A[i][i];
    }
#pragma unroll
    for (int i = TASK - 1; i >= 0; --i) {
        float t = y[i];
#pragma unroll
        for (int k = i + 1; k < TASK; ++k) {
            t -= A[k][i] * x[k];
        }
        x[i] = t / A[i][i];
    }
    return true;
}

// Stateless hash RNG in [0, 1)
__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float rand01(uint32_t seed, uint32_t idx, uint32_t k) {
    const uint32_t h = hash_u32(seed ^ hash_u32(idx * 747796405u + k * 2891336453u));
    return (h >> 8) * (1.0f / 16777216.0f);
}

// Write a pose as column env of a [7, N] array (x, y, z, qw, qx, qy, qz)
__device__ __forceinline__ void store_pose(const Pose& p, float* out, int N, int env) {
    float quat[4];
    rot_to_quat(p.R, quat);
    for (int k = 0; k < 3; ++k) {
        out[k * N + env] = p.p[k];
    }
    for (int k = 0; k < 4; ++k) {
        out[(3 + k) * N + env] = quat[k];
    }
}

// Damped least squares IK. one thread per arm
__global__ void __launch_bounds__(128)
    ik_kernel(int N, const float* __restrict__ target, float* __restrict__ q_io,
              float* __restrict__ err_out, int* __restrict__ iters_out, IKParams P) {
    const int env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env >= N) {
        return;
    }

    float q[DOF], tp[3], tR[9];
#pragma unroll
    for (int j = 0; j < DOF; ++j) {
        q[j] = q_io[j * N + env];
    }
    for (int k = 0; k < 3; ++k) {
        tp[k] = target[k * N + env];
    }
    quat_to_rot(target[3 * N + env], target[4 * N + env], target[5 * N + env], target[6 * N + env],
                tR);

    const float w[TASK] = {1.f, 1.f, 1.f, P.ori_w, P.ori_w, P.ori_w};
    auto cost_of = [&](const float(&ee)[TASK]) {
        float c = 0.f;
#pragma unroll
        for (int r = 0; r < TASK; ++r) {
            const float v = w[r] * ee[r];
            c += v * v;
        }
        return c;
    };
    auto converged = [&](const float(&ee)[TASK]) {
        const float pe = ee[0] * ee[0] + ee[1] * ee[1] + ee[2] * ee[2];
        const float oe = ee[3] * ee[3] + ee[4] * ee[4] + ee[5] * ee[5];
        return pe < P.pos_tol * P.pos_tol && oe < P.ori_tol * P.ori_tol;
    };

    Pose cur;
    float J[TASK][DOF], e[TASK];
    fk_jac(q, cur, J);
    pose_error(cur, tp, tR, e);
    float cost = cost_of(e);

    // Best result over all attempts
    float best_q[DOF], best_e[TASK], best_cost = cost;
    copy_n<DOF>(best_q, q);
    copy_n<TASK>(best_e, e);
    int total_it = 0;

    for (int attempt = 0; attempt <= P.restarts; ++attempt) {
        if (attempt > 0) {
            if (converged(best_e)) {
                break;
            }
            // Restart from random joint angles
#pragma unroll
            for (int c = 0; c < DOF; ++c) {
                const float u = rand01(P.seed, env, attempt * DOF + c);
                q[c] = c_qmin[c] + u * (c_qmax[c] - c_qmin[c]);
            }
            fk_jac(q, cur, J);
            pose_error(cur, tp, tR, e);
            cost = cost_of(e);
        }

        float lambda = P.lambda0;
        int it = 0;
        for (; it < P.max_iters; ++it) {
            if (converged(e)) {
                break;
            }

            // Weighted Jacobian and error
            float Jw[TASK][DOF], ew[TASK];
#pragma unroll
            for (int r = 0; r < TASK; ++r) {
                ew[r] = w[r] * e[r];
#pragma unroll
                for (int c = 0; c < DOF; ++c) {
                    Jw[r][c] = w[r] * J[r][c];
                }
            }

            // A = Jw Jw^T + lambda^2 I
            float A[TASK][TASK];
            const float l2 = lambda * lambda;
#pragma unroll
            for (int i = 0; i < TASK; ++i) {
#pragma unroll
                for (int j = 0; j <= i; ++j) {
                    float s = 0.f;
#pragma unroll
                    for (int k = 0; k < DOF; ++k) {
                        s += Jw[i][k] * Jw[j][k];
                    }
                    A[i][j] = s + (i == j ? l2 : 0.f);
                }
            }

            float y[TASK];
            if (!solve_spd6(A, ew, y)) {
                lambda = fminf(lambda * 10.f, 1e3f);
                continue;
            }

            // dq = Jw^T y, clamped
            float dq[DOF];
            float n2 = 0.f;
#pragma unroll
            for (int c = 0; c < DOF; ++c) {
                float s = 0.f;
#pragma unroll
                for (int r = 0; r < TASK; ++r) {
                    s += Jw[r][c] * y[r];
                }
                dq[c] = s;
                n2 += s * s;
            }
            if (n2 > P.max_step * P.max_step) {
                const float sc = P.max_step * rsqrtf(n2);
#pragma unroll
                for (int c = 0; c < DOF; ++c) {
                    dq[c] *= sc;
                }
            }

            // Trial step within joint limits
            float qn[DOF];
#pragma unroll
            for (int c = 0; c < DOF; ++c) {
                qn[c] = fminf(fmaxf(q[c] + dq[c], c_qmin[c]), c_qmax[c]);
            }
            Pose cur2;
            float J2[TASK][DOF], e2[TASK];
            fk_jac(qn, cur2, J2);
            pose_error(cur2, tp, tR, e2);
            const float cost2 = cost_of(e2);

            if (cost2 < cost) {
                // Accept and relax damping
                copy_n<DOF>(q, qn);
                copy_n<TASK>(e, e2);
                copy_n<TASK * DOF>(&J[0][0], &J2[0][0]);
                cost = cost2;
                lambda = fmaxf(lambda * 0.5f, 1e-6f);
            } else {
                // Reject and damp harder
                lambda = fminf(lambda * 4.f, 1e3f);
            }
        }
        total_it += it;

        if (attempt == 0 || converged(e) || (!converged(best_e) && cost < best_cost)) {
            copy_n<DOF>(best_q, q);
            copy_n<TASK>(best_e, e);
            best_cost = cost;
        }
    }

#pragma unroll
    for (int j = 0; j < DOF; ++j) {
        q_io[j * N + env] = best_q[j];
    }
    const float* be = best_e;
    err_out[0 * N + env] = sqrtf(be[0] * be[0] + be[1] * be[1] + be[2] * be[2]);
    err_out[1 * N + env] = sqrtf(be[3] * be[3] + be[4] * be[4] + be[5] * be[5]);
    iters_out[env] = total_it;
}

// Forward kinematics only. q [7, N] -> pose [7, N]
__global__ void fk_pose_kernel(int N, const float* __restrict__ q_in, float* __restrict__ pose) {
    const int env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env >= N) {
        return;
    }
    float q[DOF], J[TASK][DOF];
    for (int j = 0; j < DOF; ++j) {
        q[j] = q_in[j * N + env];
    }
    Pose p;
    fk_jac(q, p, J);
    store_pose(p, pose, N, env);
}

// Test problems. target = FK of a random nearby goal
__global__ void gen_problem_kernel(int N, uint32_t seed, float spread,
                                   const float* __restrict__ q_home, float* __restrict__ q_start,
                                   float* __restrict__ target) {
    const int env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env >= N) {
        return;
    }
    float qs[DOF], qg[DOF], J[TASK][DOF];
    for (int j = 0; j < DOF; ++j) {
        const float u0 = rand01(seed, env, 2 * j) * 2.f - 1.f;
        const float u1 = rand01(seed, env, 2 * j + 1) * 2.f - 1.f;
        qs[j] = fminf(fmaxf(q_home[j] + 0.1f * u0, c_qmin[j]), c_qmax[j]);
        qg[j] = fminf(fmaxf(qs[j] + spread * u1, c_qmin[j]), c_qmax[j]);
        q_start[j * N + env] = qs[j];
    }
    Pose goal;
    fk_jac(qg, goal, J);
    store_pose(goal, target, N, env);
}

// Upload the Franka Panda model (modified DH) to constant memory
extern "C" void ik_init_robot() {
    const float a[DOF] = {0, 0, 0, 0.0825f, -0.0825f, 0, 0.088f};
    const float d[DOF] = {0.333f, 0, 0.316f, 0, 0.384f, 0, 0};
    const float sa[DOF] = {0, -1, 1, 1, -1, 1, 1};
    const float ca[DOF] = {1, 0, 0, 0, 0, 0, 0};
    const float qmin[DOF] = {-2.8973f, -1.7628f, -2.8973f, -3.0718f, -2.8973f, -0.0175f, -2.8973f};
    const float qmax[DOF] = {2.8973f, 1.7628f, 2.8973f, -0.0698f, 2.8973f, 3.7525f, 2.8973f};
    const float flange = 0.107f;
    CUDA_CHECK(cudaMemcpyToSymbol(c_a, a, sizeof(a)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_d, d, sizeof(d)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_sa, sa, sizeof(sa)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_ca, ca, sizeof(ca)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_qmin, qmin, sizeof(qmin)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_qmax, qmax, sizeof(qmax)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_flange, &flange, sizeof(flange)));
}

// The CPU reference build (IK_HOST_EMULATION) has its own launcher
#ifndef IK_HOST_EMULATION
extern "C" void ik_solve_batch(int N, const float* target, float* q, float* err, int* iters,
                               IKParams params, cudaStream_t stream = 0) {
    ik_kernel<<<(N + 127) / 128, 128, 0, stream>>>(N, target, q, err, iters, params);
    CUDA_CHECK(cudaGetLastError());
}
#endif

#if !defined(IK_NO_MAIN) && !defined(IK_HOST_EMULATION)
int main(int argc, char** argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 65536;
    const float spread = argc > 2 ? (float)atof(argv[2]) : 0.5f;
    const int restarts = argc > 3 ? atoi(argv[3]) : 0;
    if (N <= 0 || restarts < 0) {
        fprintf(stderr, "usage: %s [num_envs>0] [spread_rad] [restarts>=0]\n", argv[0]);
        return 2;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d), envs=%d, goal spread=%.2f rad, restarts=%d\n", prop.name,
           prop.major, prop.minor, N, spread, restarts);
    ik_init_robot();

    const size_t qbytes = sizeof(float) * DOF * N;
    const float home[DOF] = {0.f, -0.785f, 0.f, -2.356f, 0.f, 1.571f, 0.785f};
    float *q, *q0, *target, *err, *d_home;
    int* iters;
    CUDA_CHECK(cudaMalloc(&q, qbytes));
    CUDA_CHECK(cudaMalloc(&q0, qbytes));
    CUDA_CHECK(cudaMalloc(&target, sizeof(float) * 7 * N));
    CUDA_CHECK(cudaMalloc(&err, sizeof(float) * 2 * N));
    CUDA_CHECK(cudaMalloc(&iters, sizeof(int) * N));
    CUDA_CHECK(cudaMalloc(&d_home, sizeof(home)));
    CUDA_CHECK(cudaMemcpy(d_home, home, sizeof(home), cudaMemcpyHostToDevice));

    gen_problem_kernel<<<(N + 127) / 128, 128>>>(N, 1234u, spread, d_home, q0, target);
    CUDA_CHECK(cudaGetLastError());

    IKParams params;
    params.restarts = restarts;
    params.seed = 777u;

    // Run 0 is a warm-up; runs 1..reps are timed
    const int reps = 20;
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    float total_ms = 0.f;
    for (int r = 0; r <= reps; ++r) {
        CUDA_CHECK(cudaMemcpy(q, q0, qbytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaEventRecord(t0));
        ik_solve_batch(N, target, q, err, iters, params);
        CUDA_CHECK(cudaEventRecord(t1));
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
        if (r > 0) {
            total_ms += ms;
        }
    }
    const float avg_ms = total_ms / reps;

    std::vector<float> h_err(2 * N);
    std::vector<int> h_iters(N);
    CUDA_CHECK(cudaMemcpy(h_err.data(), err, sizeof(float) * 2 * N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_iters.data(), iters, sizeof(int) * N, cudaMemcpyDeviceToHost));

    int ok = 0;
    double sum_it = 0.0, sum_pos = 0.0;
    for (int i = 0; i < N; ++i) {
        const bool s = h_err[i] < params.pos_tol && h_err[N + i] < params.ori_tol;
        ok += s;
        sum_it += h_iters[i];
        sum_pos += s ? h_err[i] : 0.0;
    }
    printf("Solve time: %.3f ms per batch  (%.2f M IK solves/s)\n", avg_ms,
           N / (avg_ms * 1e-3) / 1e6);
    printf("Converged: %d / %d (%.2f%%), mean iters: %.2f, mean pos err (converged): %.2e m\n", ok,
           N, 100.0 * ok / N, sum_it / N, ok ? sum_pos / ok : 0.0);

    cudaFree(q);
    cudaFree(q0);
    cudaFree(target);
    cudaFree(err);
    cudaFree(iters);
    cudaFree(d_home);
    return 0;
}
#endif
