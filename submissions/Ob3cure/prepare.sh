#!/bin/bash

srun --partition=gpu --gpus-per-node=1 --cpus-per-task=4 --mem=8G --time=00:15:00 --pty bash -c "
    module load cuda/12.4
    module load python/3.12-sci
    
    echo '--- Compiling CUDA code ---'
    nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC pure_cuda.cu diffusion.cu -o libpure_cuda.so
    
    if [ \$? -eq 0 ]; then
        echo '✅ Compilation finished successfully!'
    else
        echo '❌ Compilation failed! Exiting...'
        exit 1
    fi

    echo '--- Entering interactive shell on compute node ---'
    exec bash
"