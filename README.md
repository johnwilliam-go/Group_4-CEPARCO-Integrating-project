# Integrating Project Milestone #3 (final)
# Adaptive CUDA Histogram for Skewed Data

- **Google Colab:** https://colab.research.google.com/drive/12aOsb-JMhCQ2kyEnV60-Jn_YYzwSKD0u?usp=sharing
- **Demo video:** https://drive.google.com/file/d/1Wr0vcbnqcfOm_tVs0Y_jfEWbWR6pbq6D/view?usp=sharing

## Group Members

- OBAR, DAVID ANGELO
- GO, JOHN WILLIAM
- PLACER, PAUL JOHN
- ESPERANZA, MJ AJEGRAM

## Abstract

A histogram is a data processing operation that determines the frequency of values within a defined range of bins. It is commonly used in applications such as image processing and data analysis.

This project analyzes how different data distributions affect the performance of GPU-based histogram operations. A sequential C implementation is compared with several CUDA implementations, including global-memory atomic operations and shared-memory histogram accumulation. An adaptive method that selects a counting strategy based on the estimated data distribution is also implemented and evaluated.

The implementation is tested on uniform, moderate-skew, and high-skew data across different input sizes and bin counts. Execution time, throughput, and speedup are measured, and the results include visualizations of how each implementation performs under different configurations.

## Final Status and Future Work

All planned components are implemented and verified: the sequential C baseline, global atomic, shared memory, shared + warp aggregation, multipass shared (for bin counts above 12,288), and the adaptive selector. Every GPU result matched the CPU reference in the correctness tests and the full benchmark.

Limitations and possible improvements:

1. **Skew-aware selection at large bin counts.** Above 12,288 bins, the selector chooses between global atomic and multipass using only the `blocks × B > merge_ratio × N` rule and never estimates skew. This leads to wrong picks in some cases (e.g. 32,768 bins, N = 2^20, high skew: it picks global atomic at 1.1x while multipass reaches 3.6x).
2. **Fixed threshold parameters.** `warp_thresh = 0.15` and `merge_ratio = 5.0` were not tuned per bin count or input size.
3. **CPU sampling overhead.** Selection adds about 3–11% to kernel time at small N. It is hidden in total time by overlapping with the copy.
4. **Multipass re-reads the input once per pass**, which is why global atomic wins on uniform data at large bin counts.

## Inputs and Outputs

**Inputs**
- An array `x` of N integers, each in the range [0, B).
- The number of bins B.
- The data distribution: uniform, moderate skew (Zipf s = 1.0) or high skew (Zipf s = 2.0).

**Outputs**
- An array `H` of B frequency counts, where `H[b] = Σ_{i=0}^{N−1} 1(xᵢ = b)`.
- For each run: execution time, throughput and speedup versus the sequential version, plus a correctness check.

## Design Methodology

Using a GPU for histogram computation can have limitations due to atomic contention, which happens when multiple threads try to update the same bin at the same time. The performance impact usually depends on the data distribution, so no single algorithm is necessarily the best for every case.

To evaluate this, multiple histogram kernels were implemented and tested using different bin counts and data distributions. An adaptive selector chooses which algorithm to use based on the bin count and the skewness of the input data.

### Input Generation and Skew Characterization

Each run uses the same deterministic dataset of 32-bit bin indices generated in C with the SplitMix64 PRNG. Three distributions were used:

| Zipf s | Distribution | Description |
|---|---|---|
| 0 | Uniform | Values are evenly distributed across the bins. |
| 1 | Moderate skew | Some bins are more likely to receive updates than others. |
| 2 | High skew | Most values are concentrated in the first few bins. |

Zipf samples are generated using inverse CDF sampling with binary search. Skewness is measured with three metrics:

- collision probability `pcoll = Σ p_b²`
- top-bin share
- contention relative to uniform, `pcoll × B`

These metrics justify the moderate and high skew classifications.

### Sequential Baseline

A sequential C implementation using `h[x[i]]++` is the reference histogram and the CPU performance baseline. For each test, the median time across repetitions is recorded, along with the minimum, maximum, and sample standard deviation.

### Kernels

All kernels use 256 threads per block and a grid-stride loop. The grid is capped at 8 blocks per SM (320 blocks on the T4's 40 SMs).

| Kernel | Description |
|---|---|
| **Global atomic** | Every thread does `atomicAdd` directly on the global histogram. Simple, but slow under skew. |
| **Shared memory** | Each block builds a private histogram in shared memory and merges it into the global one with one atomic per non-empty bin. Limited to 12,288 bins. |
| **Shared + warp aggregation** | Lanes holding the same bin value are grouped with `__match_any_sync`, and one lane adds the group size with a single atomic. Helps when many lanes collide; needs sm_70 or newer. |
| **Multipass shared** | For bins > 12,288, each launch counts only a 12,288-bin range in shared memory. The host launches ⌈B / 12,288⌉ passes, and each pass rereads the input. |

### Adaptive Selector

The selector decides which algorithm to use from the bin count, number of blocks, input size, and estimated skewness. Selection runs on the CPU while the input is being copied from host to GPU.

1. **Global atomic:** if `blocks × B > merge_ratio × N` (`merge_ratio = 5.0`), use global atomic, since merging per-block histograms would likely cost more than it gains.
2. **Multipass shared:** otherwise, if `B > 12,288`, use multipass shared, since the histogram is too large to fit in shared memory at once.
3. **Estimate skewness:** otherwise, estimate `pcoll` from a sample of the input: 8 chunks of up to 1,024 contiguous elements. For smaller inputs the sample is about N/512, with a minimum of 512 elements.

The estimator, where `pairs` is the number of equal pairs in the sample and `n` is the sample size:

```
pcoll = 2 · pairs / (n · (n − 1))
```

If the estimated `pcoll` is at least 0.15 (`warp_thresh`) and the GPU supports warp aggregation (sm_70 or newer), use shared memory with warp aggregation. Otherwise use regular shared memory.

## Testing Methodology

### Test environment

All tests ran in Google Colab on a Tesla T4 (sm_75, 40 SMs). C code was compiled with `gcc -O3 -std=c11` and CUDA code with `nvcc -O3 -std=c++14 -arch=sm_75`.

### Test stages

1. **C baseline:** the sequential histogram is compared with a brute-force O(N·B) count at N = 20,000, with 16 and 256 bins across three distributions. It also prints `pcoll` and top-bin share to confirm the generator produces the intended skew.
2. **Quick correctness test:** global atomic, shared memory, warp aggregation and adaptive at N = 2^18 and 2^20, with 256 and 4,096 bins, all three distributions, 3 repetitions.
3. **Multipass correctness test:** 13,000 and 32,768 bins at N = 2^18 and 2^20. Both need more than one pass, and the last pass is only partly full, so the pass logic is tested.
4. **Full benchmark:** the performance run described below.

### Full benchmark parameters

- **Input sizes:** N = 2^18, 2^20, 2^22, 2^24, 2^26
- **Bin counts:** 256, 4,096, 8,192, 16,384, 32,768, 65,536
- **Distributions:** uniform (s = 0), moderate (s = 1), high (s = 2)
- **Methods:** sequential CPU, global atomic, shared memory, shared + warp aggregation, multipass shared, adaptive. Shared and warp are skipped above 12,288 bins; multipass is skipped at or below it.
- **Selector parameters:** `warp_thresh = 0.15`, `merge_ratio = 5.0`
- **Data:** the seed is fixed per distribution (`12345 + d`), so every run sees identical inputs.

### Correctness checking

After every GPU run, including warm-ups, the result is compared with the CPU reference to make sure all bins match and their total equals N. Any mismatch is reported and recorded as `correct = 0` in `results.csv`. The notebook also checks that all results are correct before proceeding with the analysis.

### Performance measurement

- **Timing:** CUDA events, with pinned host memory.
- **Kernel time:** memset + kernel. For adaptive, the CPU selection time is added.
- **Total time:** host-to-device copy, memset, kernel and device-to-host copy. Adaptive selection overlaps with the copy, so it is not added again.
- **Repetitions:** 3 warm-up runs, then 30 timed runs. The median is reported with min, max and sample standard deviation.
- **Speedup:** CPU median divided by GPU kernel time (`speedup_kernel`) or total time (`speedup_total`).
- **Adaptive evaluation:** the chosen method is recorded in the `chosen` column so it can be compared with the best fixed method for each configuration.

### Skew verification

For every bin count and distribution, the actual `pcoll`, top-bin share, and contention relative to uniform (`pcoll × B`) are computed from the generated data and saved in `skew_profile.csv`.

## Results

### Program execution

<details>
<summary>C baseline</summary>

```
C baseline compiled OK (gcc -O3 -std=c11)
bins=16   uniform   check=OK  pcoll=0.06253 (uniform would be 0.06250)  top-bin share=0.066
bins=16   moderate  check=OK  pcoll=0.14183 (uniform would be 0.06250)  top-bin share=0.301
bins=16   high      check=OK  pcoll=0.43391 (uniform would be 0.06250)  top-bin share=0.633
bins=256  uniform   check=OK  pcoll=0.00395 (uniform would be 0.00391)  top-bin share=0.005
bins=256  moderate  check=OK  pcoll=0.04548 (uniform would be 0.00391)  top-bin share=0.167
bins=256  high      check=OK  pcoll=0.40365 (uniform would be 0.00391)  top-bin share=0.610
C BASELINE SELF-TEST PASSED
```

</details>

<details>
<summary>Quick correctness test (256 and 4,096 bins)</summary>

```
GPU: Tesla T4 (sm_75) | SMs: 40 | reps: 3 | warp_thresh(pcoll): 0.1500 | merge_ratio: 5.00 | warp kernel: yes

== bins=256 dist=uniform : generating 1048576 elements ==
skew profile: pcoll=0.00391  top-bin share=0.0041  contention vs uniform=1.0x
N=2^18 sequential        cpu=0.168 ms (min 0.168, max 0.175, std 0.004)
N=2^18 global_atomic    kernel=0.153 ms (std 0.003) total=0.257 ms speedup=1.1x
N=2^18 shared_memory    kernel=0.017 ms (std 0.003) total=0.119 ms speedup=10.0x
N=2^18 shared_warp_agg  kernel=0.028 ms (std 0.003) total=0.126 ms speedup=5.9x
N=2^18 adaptive         kernel=0.021 ms (std 0.001) total=0.117 ms speedup=7.9x shared_memory
N=2^20 sequential        cpu=0.691 ms (min 0.688, max 0.741, std 0.030)
N=2^20 global_atomic    kernel=0.582 ms (std 0.002) total=0.932 ms speedup=1.2x
N=2^20 shared_memory    kernel=0.029 ms (std 0.001) total=0.381 ms speedup=24.2x
N=2^20 shared_warp_agg  kernel=0.075 ms (std 0.001) total=0.428 ms speedup=9.2x
N=2^20 adaptive         kernel=0.033 ms (std 0.001) total=0.382 ms speedup=21.1x shared_memory

== bins=256 dist=moderate : generating 1048576 elements ==
skew profile: pcoll=0.04380  top-bin share=0.1633  contention vs uniform=11.2x
N=2^18 sequential        cpu=0.183 ms (min 0.177, max 0.208, std 0.016)
N=2^18 global_atomic    kernel=0.186 ms (std 0.004) total=0.283 ms speedup=1.0x
N=2^18 shared_memory    kernel=0.017 ms (std 0.004) total=0.119 ms speedup=10.8x
N=2^18 shared_warp_agg  kernel=0.022 ms (std 0.002) total=0.127 ms speedup=8.2x
N=2^18 adaptive         kernel=0.023 ms (std 0.001) total=0.118 ms speedup=8.0x shared_memory
N=2^20 sequential        cpu=0.684 ms (min 0.683, max 0.735, std 0.030)
N=2^20 global_atomic    kernel=0.704 ms (std 0.001) total=1.057 ms speedup=1.0x
N=2^20 shared_memory    kernel=0.031 ms (std 0.000) total=0.382 ms speedup=21.8x
N=2^20 shared_warp_agg  kernel=0.061 ms (std 0.001) total=0.417 ms speedup=11.1x
N=2^20 adaptive         kernel=0.036 ms (std 0.003) total=0.383 ms speedup=19.0x shared_memory

== bins=256 dist=high : generating 1048576 elements ==
skew profile: pcoll=0.40224  top-bin share=0.6097  contention vs uniform=103.0x
N=2^18 sequential        cpu=0.295 ms (min 0.267, max 0.303, std 0.019)
N=2^18 global_atomic    kernel=0.255 ms (std 0.001) total=0.355 ms speedup=1.2x
N=2^18 shared_memory    kernel=0.018 ms (std 0.005) total=0.127 ms speedup=15.9x
N=2^18 shared_warp_agg  kernel=0.022 ms (std 0.004) total=0.120 ms speedup=13.3x
N=2^18 adaptive         kernel=0.020 ms (std 0.002) total=0.117 ms speedup=14.6x shared_warp_agg
N=2^20 sequential        cpu=1.087 ms (min 1.080, max 1.116, std 0.020)
N=2^20 global_atomic    kernel=0.978 ms (std 0.001) total=1.327 ms speedup=1.1x
N=2^20 shared_memory    kernel=0.052 ms (std 0.003) total=0.407 ms speedup=21.0x
N=2^20 shared_warp_agg  kernel=0.034 ms (std 0.002) total=0.393 ms speedup=32.1x
N=2^20 adaptive         kernel=0.042 ms (std 0.003) total=0.392 ms speedup=26.1x shared_warp_agg

== bins=4096 dist=uniform : generating 1048576 elements ==
skew profile: pcoll=0.00025  top-bin share=0.0003  contention vs uniform=1.0x
N=2^18 sequential        cpu=0.169 ms (min 0.167, max 0.242, std 0.043)
N=2^18 global_atomic    kernel=0.036 ms (std 0.002) total=0.144 ms speedup=4.8x
N=2^18 shared_memory    kernel=0.028 ms (std 0.000) total=0.136 ms speedup=6.1x
N=2^18 shared_warp_agg  kernel=0.042 ms (std 0.001) total=0.144 ms speedup=4.0x
N=2^18 adaptive         kernel=0.035 ms (std 0.004) total=0.136 ms speedup=4.8x shared_memory
N=2^20 sequential        cpu=0.733 ms (min 0.668, max 0.750, std 0.043)
N=2^20 global_atomic    kernel=0.087 ms (std 0.000) total=0.442 ms speedup=8.4x
N=2^20 shared_memory    kernel=0.044 ms (std 0.002) total=0.401 ms speedup=16.7x
N=2^20 shared_warp_agg  kernel=0.090 ms (std 0.000) total=0.445 ms speedup=8.1x
N=2^20 adaptive         kernel=0.049 ms (std 0.002) total=0.402 ms speedup=15.1x shared_memory

== bins=4096 dist=moderate : generating 1048576 elements ==
skew profile: pcoll=0.02078  top-bin share=0.1121  contention vs uniform=85.1x
N=2^18 sequential        cpu=0.172 ms (min 0.169, max 0.189, std 0.011)
N=2^18 global_atomic    kernel=0.141 ms (std 0.004) total=0.245 ms speedup=1.2x
N=2^18 shared_memory    kernel=0.027 ms (std 0.003) total=0.137 ms speedup=6.3x
N=2^18 shared_warp_agg  kernel=0.038 ms (std 0.004) total=0.145 ms speedup=4.5x
N=2^18 adaptive         kernel=0.028 ms (std 0.004) total=0.136 ms speedup=6.2x shared_memory
N=2^20 sequential        cpu=0.696 ms (min 0.691, max 0.708, std 0.008)
N=2^20 global_atomic    kernel=0.538 ms (std 0.002) total=0.894 ms speedup=1.3x
N=2^20 shared_memory    kernel=0.041 ms (std 0.004) total=0.401 ms speedup=16.9x
N=2^20 shared_warp_agg  kernel=0.080 ms (std 0.004) total=0.436 ms speedup=8.7x
N=2^20 adaptive         kernel=0.046 ms (std 0.000) total=0.405 ms speedup=15.0x shared_memory

== bins=4096 dist=high : generating 1048576 elements ==
skew profile: pcoll=0.40046  top-bin share=0.6084  contention vs uniform=1640.3x
N=2^18 sequential        cpu=0.266 ms (min 0.265, max 0.307, std 0.024)
N=2^18 global_atomic    kernel=0.257 ms (std 0.001) total=0.357 ms speedup=1.0x
N=2^18 shared_memory    kernel=0.028 ms (std 0.002) total=0.137 ms speedup=9.5x
N=2^18 shared_warp_agg  kernel=0.024 ms (std 0.003) total=0.128 ms speedup=11.0x
N=2^18 adaptive         kernel=0.028 ms (std 0.004) total=0.127 ms speedup=9.5x shared_warp_agg
N=2^20 sequential        cpu=1.101 ms (min 1.074, max 1.134, std 0.030)
N=2^20 global_atomic    kernel=0.981 ms (std 0.002) total=1.333 ms speedup=1.1x
N=2^20 shared_memory    kernel=0.062 ms (std 0.001) total=0.418 ms speedup=17.8x
N=2^20 shared_warp_agg  kernel=0.040 ms (std 0.003) total=0.396 ms speedup=27.2x
N=2^20 adaptive         kernel=0.046 ms (std 0.000) total=0.399 ms speedup=23.7x shared_warp_agg

ALL RESULTS CORRECT
```

</details>

<details>
<summary>Quick correctness test for multipass kernel (13,000 and 32,768 bins)</summary>

```
GPU: Tesla T4 (sm_75) | SMs: 40 | reps: 3 | warp_thresh(pcoll): 0.1500 | merge_ratio: 5.00 | warp kernel: yes

== bins=13000 dist=uniform : generating 1048576 elements ==
skew profile: pcoll=0.00008  top-bin share=0.0001  contention vs uniform=1.0x
N=2^18 sequential        cpu=0.171 ms (min 0.168, max 0.181, std 0.007)
N=2^18 global_atomic    kernel=0.032 ms (std 0.001) total=0.139 ms speedup=5.3x
N=2^18 multipass_shared kernel=0.120 ms (std 0.000) total=0.229 ms speedup=1.4x
N=2^18 adaptive         kernel=0.026 ms (std 0.000) total=0.132 ms speedup=6.6x global_atomic
N=2^20 sequential        cpu=0.810 ms (min 0.695, max 0.828, std 0.072)
N=2^20 global_atomic    kernel=0.078 ms (std 0.003) total=0.439 ms speedup=10.4x
N=2^20 multipass_shared kernel=0.164 ms (std 0.001) total=0.524 ms speedup=5.0x
N=2^20 adaptive         kernel=0.162 ms (std 0.003) total=0.520 ms speedup=5.0x multipass_shared

== bins=13000 dist=moderate : generating 1048576 elements ==
skew profile: pcoll=0.01627  top-bin share=0.0992  contention vs uniform=211.5x
N=2^18 sequential        cpu=0.183 ms (min 0.178, max 0.209, std 0.017)
N=2^18 global_atomic    kernel=0.136 ms (std 0.002) total=0.240 ms speedup=1.4x
N=2^18 multipass_shared kernel=0.110 ms (std 0.002) total=0.214 ms speedup=1.7x
N=2^18 adaptive         kernel=0.137 ms (std 0.000) total=0.239 ms speedup=1.3x global_atomic
N=2^20 sequential        cpu=0.753 ms (min 0.729, max 0.901, std 0.093)
N=2^20 global_atomic    kernel=0.495 ms (std 0.002) total=0.851 ms speedup=1.5x
N=2^20 multipass_shared kernel=0.154 ms (std 0.002) total=0.512 ms speedup=4.9x
N=2^20 adaptive         kernel=0.158 ms (std 0.001) total=0.513 ms speedup=4.8x multipass_shared

== bins=13000 dist=high : generating 1048576 elements ==
skew profile: pcoll=0.40037  top-bin share=0.6083  contention vs uniform=5204.9x
N=2^18 sequential        cpu=0.272 ms (min 0.267, max 0.313, std 0.025)
N=2^18 global_atomic    kernel=0.256 ms (std 0.004) total=0.361 ms speedup=1.1x
N=2^18 multipass_shared kernel=0.102 ms (std 0.001) total=0.215 ms speedup=2.7x
N=2^18 adaptive         kernel=0.257 ms (std 0.000) total=0.369 ms speedup=1.1x global_atomic
N=2^20 sequential        cpu=1.083 ms (min 1.071, max 1.108, std 0.019)
N=2^20 global_atomic    kernel=0.980 ms (std 0.003) total=1.334 ms speedup=1.1x
N=2^20 multipass_shared kernel=0.145 ms (std 0.000) total=0.503 ms speedup=7.4x
N=2^20 adaptive         kernel=0.151 ms (std 0.003) total=0.506 ms speedup=7.2x multipass_shared

== bins=32768 dist=uniform : generating 1048576 elements ==
skew profile: pcoll=0.00003  top-bin share=0.0001  contention vs uniform=1.0x
N=2^18 sequential        cpu=0.235 ms (min 0.233, max 0.244, std 0.006)
N=2^18 global_atomic    kernel=0.025 ms (std 0.005) total=0.137 ms speedup=9.6x
N=2^18 multipass_shared kernel=0.240 ms (std 0.002) total=0.350 ms speedup=1.0x
N=2^18 adaptive         kernel=0.032 ms (std 0.004) total=0.145 ms speedup=7.3x global_atomic
N=2^20 sequential        cpu=0.946 ms (min 0.942, max 0.978, std 0.020)
N=2^20 global_atomic    kernel=0.078 ms (std 0.002) total=0.443 ms speedup=12.2x
N=2^20 multipass_shared kernel=0.343 ms (std 0.001) total=0.711 ms speedup=2.8x
N=2^20 adaptive         kernel=0.070 ms (std 0.003) total=0.438 ms speedup=13.4x global_atomic

== bins=32768 dist=moderate : generating 1048576 elements ==
skew profile: pcoll=0.01363  top-bin share=0.0907  contention vs uniform=446.6x
N=2^18 sequential        cpu=0.173 ms (min 0.171, max 0.186, std 0.008)
N=2^18 global_atomic    kernel=0.123 ms (std 0.002) total=0.235 ms speedup=1.4x
N=2^18 multipass_shared kernel=0.225 ms (std 0.002) total=0.337 ms speedup=0.8x
N=2^18 adaptive         kernel=0.129 ms (std 0.000) total=0.244 ms speedup=1.3x global_atomic
N=2^20 sequential        cpu=0.719 ms (min 0.675, max 0.780, std 0.053)
N=2^20 global_atomic    kernel=0.466 ms (std 0.003) total=0.833 ms speedup=1.5x
N=2^20 multipass_shared kernel=0.332 ms (std 0.000) total=0.694 ms speedup=2.2x
N=2^20 adaptive         kernel=0.465 ms (std 0.003) total=0.830 ms speedup=1.5x global_atomic

== bins=32768 dist=high : generating 1048576 elements ==
skew profile: pcoll=0.40035  top-bin share=0.6083  contention vs uniform=13118.7x
N=2^18 sequential        cpu=0.274 ms (min 0.269, max 0.309, std 0.022)
N=2^18 global_atomic    kernel=0.257 ms (std 0.001) total=0.368 ms speedup=1.1x
N=2^18 multipass_shared kernel=0.214 ms (std 0.001) total=0.328 ms speedup=1.3x
N=2^18 adaptive         kernel=0.252 ms (std 0.004) total=0.367 ms speedup=1.1x global_atomic
N=2^20 sequential        cpu=1.088 ms (min 1.075, max 1.107, std 0.016)
N=2^20 global_atomic    kernel=0.980 ms (std 0.002) total=1.343 ms speedup=1.1x
N=2^20 multipass_shared kernel=0.305 ms (std 0.002) total=0.672 ms speedup=3.6x
N=2^20 adaptive         kernel=0.976 ms (std 0.003) total=1.341 ms speedup=1.1x global_atomic

ALL RESULTS CORRECT
```

</details>

### Full benchmark

Kernel speedup, total speedup and throughput (Gelem/s) versus the sequential CPU baseline.

| Bins | Dist | Method | speedup_kernel | speedup_total | gelem_s |
|---:|---|---|---:|---:|---:|
| 256 | high | adaptive | 42.48 | 3.01 | 38.50 |
| 256 | high | global_atomic | 1.98 | 1.23 | 1.79 |
| 256 | high | shared_memory | 41.21 | 2.99 | 37.33 |
| 256 | high | shared_warp_agg | 46.47 | 3.01 | 42.19 |
| 256 | moderate | adaptive | 32.72 | 2.20 | 37.65 |
| 256 | moderate | global_atomic | 1.59 | 0.94 | 1.86 |
| 256 | moderate | shared_memory | 33.60 | 2.20 | 38.78 |
| 256 | moderate | shared_warp_agg | 20.02 | 2.09 | 23.10 |
| 256 | uniform | adaptive | 44.57 | 3.13 | 39.68 |
| 256 | uniform | global_atomic | 2.87 | 1.54 | 2.52 |
| 256 | uniform | shared_memory | 49.84 | 3.12 | 44.09 |
| 256 | uniform | shared_warp_agg | 22.38 | 2.91 | 19.83 |
| 4096 | high | adaptive | 42.80 | 3.13 | 36.28 |
| 4096 | high | global_atomic | 2.06 | 1.28 | 1.79 |
| 4096 | high | shared_memory | 40.76 | 3.11 | 34.51 |
| 4096 | high | shared_warp_agg | 45.97 | 3.14 | 39.15 |
| 4096 | moderate | adaptive | 37.22 | 3.23 | 32.16 |
| 4096 | moderate | global_atomic | 2.93 | 1.60 | 2.43 |
| 4096 | moderate | shared_memory | 40.65 | 3.22 | 34.67 |
| 4096 | moderate | shared_warp_agg | 19.43 | 2.95 | 16.86 |
| 4096 | uniform | adaptive | 28.31 | 1.92 | 39.26 |
| 4096 | uniform | global_atomic | 14.27 | 1.79 | 20.00 |
| 4096 | uniform | shared_memory | 30.39 | 1.90 | 42.29 |
| 4096 | uniform | shared_warp_agg | 14.56 | 1.82 | 20.35 |
| 8192 | high | adaptive | 26.70 | 2.94 | 20.92 |
| 8192 | high | global_atomic | 1.69 | 1.14 | 1.34 |
| 8192 | high | shared_memory | 27.89 | 3.07 | 22.10 |
| 8192 | high | shared_warp_agg | 26.11 | 3.12 | 20.62 |
| 8192 | moderate | adaptive | 18.68 | 1.73 | 25.45 |
| 8192 | moderate | global_atomic | 1.86 | 0.97 | 2.55 |
| 8192 | moderate | shared_memory | 17.99 | 1.78 | 24.40 |
| 8192 | moderate | shared_warp_agg | 10.42 | 1.65 | 14.15 |
| 8192 | uniform | adaptive | 21.95 | 1.92 | 29.63 |
| 8192 | uniform | global_atomic | 15.85 | 1.86 | 21.80 |
| 8192 | uniform | shared_memory | 22.99 | 1.89 | 31.05 |
| 8192 | uniform | shared_warp_agg | 12.96 | 1.79 | 17.69 |
| 16384 | high | adaptive | 11.59 | 2.32 | 10.09 |
| 16384 | high | global_atomic | 1.53 | 1.03 | 1.33 |
| 16384 | high | multipass_shared | 11.73 | 2.37 | 10.21 |
| 16384 | moderate | adaptive | 7.01 | 1.56 | 9.38 |
| 16384 | moderate | global_atomic | 2.11 | 1.09 | 2.68 |
| 16384 | moderate | multipass_shared | 6.93 | 1.53 | 9.31 |
| 16384 | uniform | adaptive | 9.88 | 1.77 | 13.43 |
| 16384 | uniform | global_atomic | 16.72 | 1.90 | 22.67 |
| 16384 | uniform | multipass_shared | 8.79 | 1.68 | 11.80 |
| 32768 | high | adaptive | 5.81 | 1.77 | 5.32 |
| 32768 | high | global_atomic | 1.47 | 0.99 | 1.34 |
| 32768 | high | multipass_shared | 6.01 | 1.85 | 5.52 |
| 32768 | moderate | adaptive | 4.12 | 1.28 | 5.60 |
| 32768 | moderate | global_atomic | 2.03 | 1.00 | 2.80 |
| 32768 | moderate | multipass_shared | 3.96 | 1.22 | 5.36 |
| 32768 | uniform | adaptive | 11.58 | 2.30 | 11.76 |
| 32768 | uniform | global_atomic | 24.73 | 2.64 | 23.93 |
| 32768 | uniform | multipass_shared | 6.74 | 1.99 | 6.37 |
| 65536 | high | adaptive | 3.50 | 1.61 | 2.87 |
| 65536 | high | global_atomic | 1.64 | 1.09 | 1.36 |
| 65536 | high | multipass_shared | 3.24 | 1.51 | 2.63 |
| 65536 | moderate | adaptive | 3.30 | 1.56 | 3.23 |
| 65536 | moderate | global_atomic | 3.01 | 1.49 | 2.97 |
| 65536 | moderate | multipass_shared | 2.23 | 1.15 | 2.45 |
| 65536 | uniform | adaptive | 12.02 | 2.39 | 9.43 |
| 65536 | uniform | global_atomic | 29.54 | 3.14 | 23.86 |
| 65536 | uniform | multipass_shared | 3.72 | 1.75 | 3.02 |

## AHA Moments

- **Adaptive performance and areas for improvement.** At 256 and 4,096 bins, the adaptive method's end-to-end speedup is within about 1% of the best fixed method, because selection overlaps with the host-to-device copy. Its kernel speedup is about 3–11% below the best fixed method, since the CPU selection time is added to kernel time. Above 12,288 bins the selector never estimates skew, which causes bad picks in both directions. At 32,768 bins, N = 2^20, high skew, it picks global atomic (1.1x) while multipass reaches 3.6x. At 13,000 bins, N = 2^20, uniform, it picks multipass (5.0x) while global atomic reaches 10.4x.
- **Global atomic suffers under contention.** On moderate and high skew, its kernel speedup is only about 1.5–3x. End-to-end it can be slower than the CPU (total speedup 0.94x at 256 bins moderate, 0.97x at 8,192 bins moderate, 0.99x at 32,768 bins high).
- **Shared memory is the best overall at small bin counts.** At 256 bins it reaches about 50x on uniform data and stays between about 34x and 50x across skews. It is the fastest or near-fastest method on uniform and moderate data up to 8,192 bins.
- **Warp aggregation wins only under high skew.** At 256 bins it beats shared memory by about 13% (46.5x vs 41.2x), and the same holds at 4,096 bins (46.0x vs 40.8x). By 8,192 bins the two are roughly equal. On uniform and moderate data it reaches only about half of shared memory's speedup.
- **No single kernel wins everywhere.** The best method depends on bin count, N and skew, which justifies the adaptive selector.
- **End-to-end speedup is much lower than kernel speedup.** Kernel speedup reaches about 50x, but total speedup is only about 0.9–3.2x, because host-device transfers take up much of the run time.
- **Large bin counts lower the speedup.** Above 12,288 bins only global atomic and multipass can run, and kernel speedup falls to about 2–30x. Multipass is much better under high skew (about 7.7x faster than global atomic at 16,384 bins, 2x at 65,536). Global atomic wins on uniform data (about 1.9x faster at 16,384 bins, 7.9x at 65,536), because each multipass pass re-reads the input.

## AI Usage

GenAI was used for the following:

1. **README formatting:** Google Docs was used by the group to collaborate and organize the final report. Claude was also used to help generate and format the README file.
2. **Data visualization:** Claude was used to generate Python code for creating graphs and tables to improve the visualization and presentation of the experimental results.
3. **Grammar checking:** ChatGPT was used to check grammar and improve sentence structure while maintaining the desired tone of the report.
4. **Literature search:** ChatGPT was used to help find relevant literature and research papers related to the project.

## References

- Milic, U., Gelado, I., Puzovic, N., Ramírez, A., & Tomasevic, M. (2013). Parallelizing general histogram application for CUDA architectures. In *Proceedings of the 2013 International Conference on Embedded Computer Systems: Architectures, Modeling, and Simulation (SAMOS XIII)* (pp. 11–18). IEEE. https://doi.org/10.1109/SAMOS.2013.6621100
- Sakharnykh, N. (2015, March 17). GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell. *NVIDIA Technical Blog*. https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell
