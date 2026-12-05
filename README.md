# Parallelizing FlashAttention on Multicore CPUs with OpenMP

## Project overview

This project compares conventional scaled dot-product attention with sequential and OpenMP-parallelized FlashAttention on multicore CPUs. FlashAttention processes query, key, and value matrices in tiles and uses online softmax instead of storing the full attention matrix. We implemented the attention forward pass in C to compare basic query-tile parallelism, SIMD optimizations, and splitting key/value work across threads.

The programs calculate:

`O = softmax(Q K^T / sqrt(d)) V`

All programs generate synthetic `N x d` query (`Q`), key (`K`), and value (`V`) matrices containing double-precision values from C's `rand()`. The default random seed is `42`. For fair comparisons, we use the same dimensions and seed across all program runs.

## Programs

| Folder | Executable | Description |
|---|---|---|
| `naive_attention/` | `naive_attention` | Conventional sequential attention; stores full score and probability matrices. |
| `sequential-flash-attention/` | `sequential_flash_attention` | Sequential tiled FlashAttention with online softmax. |
| `simple-parallel-flash-attention/` | `simple_parallel_flash_attention` | Original standalone OpenMP implementation; parallelizes independent query tiles. |
| `parallel-flash-attention/` | `parallel_flash_attention` | Combined OpenMP program with `simple`, `simd`, and `splitkv` variants. |

The standalone OpenMP implementation and the combined program's `simple` variant both parallelize query tiles, but use different implementations. The sequential implementation does not use OpenMP.

| Combined variant | Approach |
|---|---|
| `simple` | Parallel query tiles with scalar computation. |
| `simd` | Parallel query tiles with explicit SIMD optimizations. |
| `splitkv` | Divides key/value tiles into extra tasks and combines partial results. |

## Setup

The programs require Linux, GCC, `make`, and OpenMP support. Run the following commands from the repository root (the directory containing the four program folders).

### 1. Compile the programs

```bash
make -C naive_attention
make -C sequential-flash-attention
make -C simple-parallel-flash-attention
make -C parallel-flash-attention
```

The Makefiles use `-O3` and `-std=c11`. The OpenMP programs also use `-fopenmp`. To force a rebuild after editing code, add `-B` to `make` (for example, `make -B -C parallel-flash-attention`).

### 2. Configure OpenMP

For consistent thread placement and scheduling during benchmarking, use:

```bash
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_SCHEDULE=static
```

These settings disable dynamic adjustment of the OpenMP thread count, configure thread placement, and select static scheduling for loops using `schedule(runtime)`.

### 3. Run the programs

After compilation, the programs can be executed directly from the repository root. For example:

```bash
./parallel-flash-attention/parallel_flash_attention \
    2048 256 --variant simd --threads 4 \
    --bq 32 --bk 64 --seed 42 --quiet
```

Additional examples for each implementation are provided in the next section.

### 4. Run the experiments

The full benchmarking commands, experimental configurations, and recorded results are available in [command_and_results.md](command_and_results.md).

The experiments were conducted on NAU's Monsoon computing cluster. On Monsoon, benchmarks should be run within an allocated compute-node session rather than on a login node.

## Command-line options

| Option | Naive | Sequential | Standalone OpenMP | Combined OpenMP | Meaning / default |
|---|:---:|:---:|:---:|:---:|---|
| `N` | Yes | Yes | Yes | Yes | Sequence length (default `10`). |
| `d` | Yes | Yes | Yes | Yes | Head dimension (default `5`). |
| `--seed S` | Yes | Yes | Yes | Yes | Input seed (default `42`). |
| `--quiet` | Yes | Yes | Yes | Yes | Do not print input/output matrices. |
| `--bq Bq` | — | Yes | Yes | Yes | Query tile size (default `32`). |
| `--bk Bk` | — | Yes | Yes | Yes | Key/value tile size (default `64`). |
| `--variant V` | — | — | — | Yes | `simple`, `simd`, or `splitkv` (default `simd`). |
| `--threads T` | — | — | — | Yes | Number of OpenMP threads (default: OpenMP setting). |
| `--splits S` | — | — | — | Yes | Key/value partitions for SplitKV (default: automatic). |
| `--repeat R` | — | — | — | Yes | Kernel repetitions (default `1`). |
| `--check` | — | — | — | Yes | Compare against conventional attention; report maximum absolute error. |

For the standalone OpenMP executable, set the thread count with `OMP_NUM_THREADS`, not `--threads`.

## Correctness and benchmarks

Check the combined parallel implementation:

```bash
make -C parallel-flash-attention check
```

Or check one configuration:

```bash
./parallel-flash-attention/parallel_flash_attention 257 33 --variant splitkv --threads 4 --splits 4 --bq 8 --bk 16 --seed 42 --check --quiet
```

Only the combined program supports `--check`. The sequential and standalone OpenMP implementations were also compared independently against the naive reference using printed output matrices at `N=17`, `d=8`, `Bq=8`, `Bk=6`, and seed `42`. All 136 output values matched at the displayed six-decimal precision. See [command_and_results.md](command_and_results.md) for the commands and saved results.

All programs print `kernel_ms`, the attention-kernel time in milliseconds. The combined program also reports `mean_ms` and the actual number of splits. When `--repeat` is greater than 1, `kernel_ms` is the fastest run. For independent benchmark trials, use `--repeat 1` and start the program several times.

Our benchmarks used five independent executions per configuration. An additional 30 process-wide cache-counter measurements were collected using Linux `perf`. All testing commands and results are available in [command_and_results.md](command_and_results.md).

To record page faults and peak resident memory for one run, use GNU `time`:

```bash
/usr/bin/time -f "minor=%R major=%F rss_kb=%M" \
    ./naive_attention/naive_attention 2048 256 --seed 42 --quiet
```

GNU `time` measures the whole process (including allocation and input generation); `kernel_ms` measures the attention kernel. Cache references and cache misses were also collected with `perf stat -e cache-references,cache-misses`; these are process-wide, hardware-dependent counters rather than direct measurements of individual cache levels.

### OpenMP scheduling

The combined `simple` and `simd` variants support static, dynamic, and guided scheduling through `OMP_SCHEDULE` when compiled with `schedule(runtime)`. Explicitly set the policy for reproducible comparisons:

```bash
OMP_SCHEDULE=static  ./parallel-flash-attention/parallel_flash_attention 2048 256 --variant simple --threads 4 --seed 42 --quiet
OMP_SCHEDULE=dynamic ./parallel-flash-attention/parallel_flash_attention 2048 256 --variant simple --threads 4 --seed 42 --quiet
OMP_SCHEDULE=guided  ./parallel-flash-attention/parallel_flash_attention 2048 256 --variant simple --threads 4 --seed 42 --quiet
```

The scheduling setting applies to the query-tile loop. A SplitKV run with only one split also uses that loop.

## Experiments performed

Our Monsoon benchmarking covered the following tests, using five independent executions per configuration:


| Experiment | What changes | Measurements |
|---|---|---:|
| Implementation baselines | Naive, sequential, standalone OpenMP, and all combined variants | 30 |
| Thread scaling | 1, 2, 4, 8 threads for four parallel implementations | 80 |
| Input scaling | `(N,d)`: `(512,64)`, `(1024,64)`, `(2048,64)`, `(2048,256)` | 120 |
| Query-tile sensitivity | `Bq`: 16, 32, 64, 128 | 100 |
| Key/value-tile sensitivity | `Bk`: 16, 32, 64, 128 | 100 |
| SplitKV sensitivity | 1, 2, 4, 8 requested splits | 20 |
| Seed sensitivity | Seeds 42, 123, 456 | 15 |
| Scheduling comparison | Static, dynamic, guided for simple and SIMD | 30 |
| Cache performance | Cache references and misses for all six implementations | 30 |
| **Total** | | **525** |

The recorded results include 525 experimental measurements covering execution time, parallel scalability, optimization parameters, scheduling, and cache behavior. Correctness results were recorded separately. The larger checks passed for `simple`, `simd`, and `splitkv`, with maximum absolute errors on the order of `1e-15`. Independent printed-output comparisons for sequential and standalone OpenMP also matched the naive reference to six decimal places.

The benchmarks were conducted on NAU's Monsoon computing cluster using node `cn38`, equipped with Intel Xeon E5-2680 v4 processors, and GCC 14.3.1.

See [parallel-flash-attention/README.md](parallel-flash-attention/README.md) for additional details about the parallel implementations and their Makefile.
