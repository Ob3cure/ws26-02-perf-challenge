#!/bin/bash

module load python/3.12-sc
module load cuda/12.4

nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC pure_cuda.cu diffusion.cu -o libpure_cuda.so

if [ $? -eq 0 ]; then
    echo "✅ Build successful: libpure_cuda.so generated."
else
    echo "❌ Build failed!"
    exit 1
fi
