#include <cuda_runtime.h>
#include <math.h>

constexpr int BlockM = 32;
constexpr int BlockN = 32;
constexpr int num_thread = BlockM * BlockN;
constexpr int load_epoch = ((BlockM + 2) * (BlockN + 2)  + num_thread - 1) / num_thread;

__global__ void cuda_diffusion(double* __restrict__ grid, double* __restrict__ output, int M, int N, double dt)
{
    int flatten_id = threadIdx.x + threadIdx.y * blockDim.x;
    int startx = blockIdx.x * BlockN;
    int starty = blockIdx.y * BlockM;
    int leftlimit = (startx - 1);
    int uplimit = (starty - 1);

    __shared__ double sg[BlockM + 2][BlockN + 2];

    for(int i = 0; i < load_epoch; i++)
    {
        int row = (flatten_id + i * num_thread) / (BlockN + 2);
        int col = (flatten_id + i * num_thread) % (BlockN + 2);
        int global_row = (uplimit + row);
        int global_col = (leftlimit + col);

        if(row < BlockM + 2)
        {
            //branching is cheaper than modulo
            while (global_row < 0) global_row += M;
            while (global_row >= M) global_row -= M;
            while (global_col < 0) global_col += N;
            while (global_col >= N) global_col -= N;

            sg[row][col] = grid[global_row * N + global_col];
        }
    }

    __syncthreads();

    if(threadIdx.x + startx < N && threadIdx.y + starty < M)
    {
        double curr = sg[threadIdx.y + 1][threadIdx.x + 1];
        double delta = sg[threadIdx.y + 1][threadIdx.x] + sg[threadIdx.y + 1][threadIdx.x + 2] + 
        sg[threadIdx.y][threadIdx.x + 1] + sg[threadIdx.y + 2][threadIdx.x + 1] - 4 * curr;

        output[(threadIdx.x + startx) + (threadIdx.y + starty) * N] = curr + dt * (0.2 * delta - 0.1 * tanh(curr) + 0.05 * sin(curr));
    }
}

extern "C" void run_phase3(const double* h_grid, double* h_output, int M, int N, double dt, int steps)
{
    if(steps <= 0)
    {
        memcpy(h_output, h_grid, M * N * sizeof(double));
        return;
    }

    // 1. 分配显存
    double* d_grid;
    double* d_output;
    cudaMalloc(&d_grid, M * N * sizeof(double));
    cudaMalloc(&d_output, M * N * sizeof(double));

    // 2. 拷贝数据到 GPU
    cudaMemcpy(d_grid, h_grid, M * N * sizeof(double), cudaMemcpyHostToDevice);

    // 3. Kernel 1: Q = P @ M
    double* temp;
    for(int i = 0; i < steps; i++)
    {
        dim3 block_mm(BlockM, BlockN);
        dim3 grid_mm((N + BlockN - 1) / BlockN, (M + BlockM - 1) / BlockM);
        cuda_diffusion<<<grid_mm, block_mm>>>(d_grid, d_output, M, N, dt);

        temp = d_output;
        d_output = d_grid;
        d_grid = temp;
    }

    cudaMemcpy(h_output, temp, M * N * sizeof(double), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();

    // 6. 释放显存
    cudaFree(d_grid);
    cudaFree(d_output);
}