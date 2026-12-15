// PyTorch binding for ik_batch.cu. All tensors are float32 CUDA tensors of shape [7, N].

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#define IK_NO_MAIN
#include "ik_batch.cu"

static void check(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.is_contiguous(), name,
                " must be a contiguous float32 CUDA tensor");
    TORCH_CHECK(t.dim() == 2 && t.size(0) == 7, name, " must have shape [7, N]");
}

// Solve IK in place on q. returns {err [2, N], iters [N]}
std::vector<torch::Tensor> solve(torch::Tensor target, torch::Tensor q, int max_iters,
                                 double pos_tol, double ori_tol, double lambda0, double max_step,
                                 double ori_w, int restarts, int64_t seed) {
    check(target, "target");
    check(q, "q");
    TORCH_CHECK(target.device() == q.device() && target.size(1) == q.size(1),
                "target and q must be on the same device with the same N");
    TORCH_CHECK(max_iters >= 0 && restarts >= 0, "max_iters and restarts must be >= 0");
    const at::cuda::CUDAGuard guard(q.device());

    const int N = q.size(1);
    auto err = torch::empty({2, N}, q.options());
    auto iters = torch::empty({N}, q.options().dtype(torch::kInt32));
    if (N > 0) {
        const IKParams p{max_iters,       float(pos_tol), float(ori_tol), float(lambda0),
                         float(max_step), float(ori_w),   restarts,       uint32_t(seed)};
        ik_solve_batch(N, target.data_ptr<float>(), q.data_ptr<float>(), err.data_ptr<float>(),
                       iters.data_ptr<int>(), p, at::cuda::getCurrentCUDAStream());
    }
    return {err, iters};
}

// Forward kinematics q [7, N] -> pose [7, N]
torch::Tensor fk(torch::Tensor q) {
    check(q, "q");
    const at::cuda::CUDAGuard guard(q.device());
    const int N = q.size(1);
    auto pose = torch::empty({7, N}, q.options());
    if (N > 0) {
        fk_pose_kernel<<<(N + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            N, q.data_ptr<float>(), pose.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return pose;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init", &ik_init_robot, "Upload the robot model (call once)");
    m.def("solve", &solve, "Batched IK, in place on q", py::arg("target"), py::arg("q"),
          py::arg("max_iters") = 20, py::arg("pos_tol") = 1e-4, py::arg("ori_tol") = 1e-3,
          py::arg("lambda0") = 1e-2, py::arg("max_step") = 0.5, py::arg("ori_w") = 0.5,
          py::arg("restarts") = 0, py::arg("seed") = 0);
    m.def("fk", &fk, "Batched forward kinematics");
}
