2026/12/14 15:49 Version 0.1 Baseline version, no finetuning applied. phase 1: cuda kernel, flash attention, no mixed precision, no tensor core phase 2: numpy phase 3: cuda kernel, every kernel launch handle one time step(possible improvement: every kernel launch handle multiple time steps through multiple halo.)

=== Operation LegacyFlow Evaluator | solution=submissions/Ob3cure/solution.py | suite=public === Case Shape (N,D,H,W,T) Status Time (ms) MaxAbs MaxRel
smoke (16,8,16,16,3) PASS 145.43 7.11e-15 1.13e-15 public_small (128,24,96,96,6) PASS 0.93 3.20e-14 1.75e-13 public_medium (256,32,128,128,10) PASS 1.01 1.28e-13 1.26e-12 public_bench (1024,64,512,512,20) PASS 4.52 1.56e-13 2.29e-12

=== Steady-State Benchmark on public_bench (1 separate warmup + 3 distinct seeded runs) === Trial 1: 4.93 ms Trial 2: 3.48 ms Trial 3: 3.86 ms



2026/12/25 20:47 Version 0.2 MultiStream-finetuned version, apply multistream to hide memory loading overhead.
=== Operation LegacyFlow Evaluator | solution=solution/solution.py | suite=public ===
Case            Shape (N,D,H,W,T)        Status     Time (ms)     MaxAbs     MaxRel
--------------------------------------------------------------------------------------
smoke           (16,8,16,16,3)           PASS          101.08   7.11e-15   1.13e-15
public_small    (128,24,96,96,6)         PASS            0.76   3.20e-14   1.75e-13
public_medium   (256,32,128,128,10)      PASS            0.80   2.27e-13   1.26e-12
public_bench    (1024,64,512,512,20)     PASS            5.68   1.56e-13   2.29e-12

=== Steady-State Benchmark on `public_bench` (1 separate warmup + 3 distinct seeded runs) ===
  Trial 1: 1.69 ms
  Trial 2: 1.77 ms
  Trial 3: 1.68 ms