#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

// ================= 配置区 =================
constexpr int BlockM = 64;
constexpr int BlockN = 64;
constexpr int BlockK = 32;
constexpr int ThreadM = 4;
constexpr int ThreadN = 4;
constexpr int num_thread = 256; // <--- 补全定义

constexpr int BC = 32;
constexpr int MAX_D = 128;
constexpr int WARPS = 8;
constexpr int COLS = MAX_D / 32;

// ================= Kernel 1: Matmul =================
__global__ void cuda_matmul(const double* A, double* B, double* output, int M, int N, int K)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int flatten_id = ty * blockDim.x + tx;

    int blocky = blockIdx.y * BlockM;
    int blockx = blockIdx.x * BlockN;
    int localy = blocky + ty * ThreadM;
    int localx = blockx + tx * ThreadN;

    __shared__ double As[BlockM][BlockK + 1];
    __shared__ double Bs[BlockK][BlockN + 1];
    double accum[ThreadM][ThreadN] = {0.0};

    int num_steps = (K + BlockK - 1) / BlockK;
    constexpr int epoch1 = (BlockM * BlockK + num_thread - 1) / num_thread;
    constexpr int epoch2 = (BlockN * BlockK + num_thread - 1) / num_thread;

    for (int step = 0; step < num_steps; step++) {
        int offsetk = step * BlockK;

        #pragma unroll
        for (int i = 0; i < epoch1; i++) {
            int flat_idx = i * num_thread + flatten_id;
            int row = flat_idx / BlockK;
            int col = flat_idx % BlockK;
            int global_row = blocky + row;
            int global_col = offsetk + col;
            
            if(row < BlockM)
            {
                As[row][col] = (global_row < M && global_col < K) ? (double)A[global_row * K + global_col] : 0;
                
            }
        }

        #pragma unroll
        for (int i = 0; i < epoch2; i++) {
            int flat_idx = i * num_thread + flatten_id;
            int row = flat_idx / BlockN;
            int col = flat_idx % BlockN;
            int global_row = offsetk + row;
            int global_col = blockx + col;
            
            if(row < BlockK)
            {
                Bs[row][col] = (global_row < K && global_col < N) ? (double)B[global_row * N + global_col] : 0;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BlockK; k++) {
            #pragma unroll
            for (int m = 0; m < ThreadM; m++) {
                double a_val = As[ty * ThreadM + m][k];
                #pragma unroll
                for (int n = 0; n < ThreadN; n++) {
                    accum[m][n] += a_val * Bs[k][tx * ThreadN + n];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < ThreadM; m++) {
        #pragma unroll
        for (int n = 0; n < ThreadN; n++) {
            int global_row = localy + m;
            int global_col = localx + n;

            if (global_row < M && global_col < N) {
                output[global_row * N + global_col] = (double)accum[m][n];
            }
        }
    }
}

// ================= Kernel 2: Flash Attention + Energy =================
__device__ __forceinline__ double warp_max(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ double warp_sum(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void flash_attention_energy(
    const double* __restrict__ Q,
    const double* __restrict__ P,
    double* __restrict__ energy,
    int N, int D, double scale)
{
    __shared__ double KV[BC][MAX_D + 1];
    __shared__ double Qrow[WARPS][MAX_D + 1];
    __shared__ double Pt[WARPS][BC];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS + warp;
    bool row_ok = (r < N);

    int dc[COLS];
    #pragma unroll
    for (int c = 0; c < COLS; c++) dc[c] = lane + c * 32;

    if (row_ok) {
        for (int d = lane; d < D; d += 32) Qrow[warp][d] = Q[r * D + d];
    }
    __syncwarp();

    double m = -INFINITY, l = 0.0, O[COLS] = {0.0};

    for (int kv0 = 0; kv0 < N; kv0 += BC) {
        for (int e = threadIdx.x; e < BC * D; e += blockDim.x) {
            int k = e / D, d = e % D, g = kv0 + k;
            KV[k][d] = (g < N) ? P[g * D + d] : 0.0;
        }
        __syncthreads();

        if (row_ok) {
            double s = 0.0;
            for (int d = 0; d < D; d++) s += Qrow[warp][d] * KV[lane][d];
            s *= scale;
            if (kv0 + lane >= N) s = -INFINITY;

            double mn = fmax(m, warp_max(s));
            double corr = exp(m - mn);
            double p = exp(s - mn);
            l = l * corr + warp_sum(p);

            Pt[warp][lane] = p;
            __syncwarp();

            #pragma unroll
            for (int c = 0; c < COLS; c++) O[c] *= corr;
            for (int k = 0; k < BC; k++) {
                double pk = Pt[warp][k];
                #pragma unroll
                for (int c = 0; c < COLS; c++)
                    if (dc[c] < D) O[c] += pk * KV[k][dc[c]];
            }
            m = mn;
        }
        __syncthreads();
    }

    if (row_ok) {
        double part = 0.0;
        #pragma unroll
        for (int c = 0; c < COLS; c++)
            if (dc[c] < D) { double u = O[c] / l; part += u * u; }
        double e = warp_sum(part);
        if (lane == 0) energy[r] = e;
    }
}

// ================= Host 函数：封装 Phase 1 全流程 =================
extern "C" void run_phase1(
    const double* h_P, const double* h_M, double* h_energy,
    int N, int D)
{
    // 1. 分配显存
    double *d_P, *d_M, *d_Q, *d_energy;
    cudaMalloc(&d_P, N * D * sizeof(double));
    cudaMalloc(&d_M, D * D * sizeof(double));
    cudaMalloc(&d_Q, N * D * sizeof(double));
    cudaMalloc(&d_energy, N * sizeof(double));

    // 2. 拷贝数据到 GPU
    cudaMemcpy(d_P, h_P, N * D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, D * D * sizeof(double), cudaMemcpyHostToDevice);

    // 3. Kernel 1: Q = P @ M
    dim3 block_mm(16, 16);
    dim3 grid_mm((D + BlockN - 1) / BlockN, (N + BlockM - 1) / BlockM);
    cuda_matmul<<<grid_mm, block_mm>>>(d_P, d_M, d_Q, N, D, D);

    // 4. Kernel 2: Energy = FlashAttention(Q, P)
    double scale = 1.0 / sqrt((double)D);
    dim3 block_fa(256); // 8 warps * 32 lanes
    dim3 grid_fa((N + WARPS - 1) / WARPS);
    flash_attention_energy<<<grid_fa, block_fa>>>(d_Q, d_P, d_energy, N, D, scale);

    // 5. 拷贝结果回 CPU
    cudaMemcpy(h_energy, d_energy, N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 6. 释放显存
    cudaFree(d_P);
    cudaFree(d_M);
    cudaFree(d_Q);
    cudaFree(d_energy);
}

extern "C" void test_matmul(
    const double* h_P, const double* h_M, double* h_Q,
    int N, int D)
{
    // 1. 分配显存
    double *d_P, *d_M, *d_Q;
    cudaMalloc(&d_P, N * D * sizeof(double));
    cudaMalloc(&d_M, D * D * sizeof(double));
    cudaMalloc(&d_Q, N * D * sizeof(double));

    // 2. 拷贝数据到 GPU
    cudaMemcpy(d_P, h_P, N * D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M, h_M, D * D * sizeof(double), cudaMemcpyHostToDevice);

    // 3. Kernel 1: Q = P @ M
    dim3 block_mm(16, 16);
    dim3 grid_mm((D + BlockN - 1) / BlockN, (N + BlockM - 1) / BlockM);
    cuda_matmul<<<grid_mm, block_mm>>>(d_P, d_M, d_Q, N, D, D);

    // 5. 拷贝结果回 CPU
    cudaDeviceSynchronize();
    cudaMemcpy(h_Q, d_Q, N * D * sizeof(double), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 6. 释放显存
    cudaFree(d_P);
    cudaFree(d_M);
    cudaFree(d_Q);
}

