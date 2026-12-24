2026/12/14 15:49
Version 0.1
Baseline version, no finetuning applied.
phase 1: cuda kernel, flash attention, no mixed precision, no tensor core
phase 2: numpy 
phase 3: cuda kernel, every kernel launch handle one time step(possible improvement: every kernel launch handle multiple time steps through multiple halo.)
