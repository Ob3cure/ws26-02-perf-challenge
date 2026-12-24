"""
Replace the call to legacy_sim.solve with your implementation.
Return NumPy float64 arrays: final_grid (H, W) and energy (N,).
Compare against the FP64 reference with rtol=1e-5 and atol=1e-6.
"""

import ctypes
import numpy as np
import os

# 1. 加载编译好的 .so 文件
# 假设你把 pure_cuda.cu (Phase 1) 和 diffusion.cu (Phase 3) 合并编译成了 libpure_cuda.so
lib_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpure_cuda.so")
lib = ctypes.CDLL(lib_path)

# 2. 定义 Phase 1 的函数签名
lib.run_phase1.argtypes = [
    ctypes.POINTER(ctypes.c_double), # h_P
    ctypes.POINTER(ctypes.c_double), # h_M
    ctypes.POINTER(ctypes.c_double), # h_energy
    ctypes.c_int,                    # N
    ctypes.c_int                     # D
]

# 3. 定义 Phase 3 的函数签名
lib.run_phase3.argtypes = [
    ctypes.POINTER(ctypes.c_double), # h_grid (输入)
    ctypes.POINTER(ctypes.c_double), # h_output (输出)
    ctypes.c_int,                    # M (行数 H)
    ctypes.c_int,                    # N (列数 W)
    ctypes.c_double,                 # dt
    ctypes.c_int                     # steps
]

def solve(P, M, grid, coords, steps, dt):
    N, D = P.shape
    H, W = grid.shape

    # ================= Phase 1: Attention & Energy (CUDA) =================
    # 确保输入是连续的 float64
    P_c = np.ascontiguousarray(P, dtype=np.float64)
    M_c = np.ascontiguousarray(M, dtype=np.float64)
    energy_c = np.empty(N, dtype=np.float64)

    # 调用 C++ 封装好的 Phase 1
    lib.run_phase1(
        P_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        M_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        energy_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        N, D
    )
    energy = energy_c

    # ================= Phase 2: Scatter-Add (CPU) =================
    # 修正：使用 coords[:, 0] 和 coords[:, 1] 获取所有粒子的行列索引
    current = np.ascontiguousarray(grid, dtype=np.float64)
    np.add.at(current, (coords[:, 0], coords[:, 1]), energy)

    # ================= Phase 3: Reaction-Diffusion (CUDA) =================
    final_grid = np.empty((H, W), dtype=np.float64)
    
    # 调用 C++ 封装好的 Phase 3
    lib.run_phase3(
        current.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        final_grid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        H, W,
        float(dt),
        int(steps)
    )

    return final_grid, energy