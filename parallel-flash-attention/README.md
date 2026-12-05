# Parallel FlashAttention (OpenMP)

`parallel_flash_attention.c` computes the attention output `O = softmax(Q K^T / sqrt(d)) V` for random `N x d` matrices with the tiled FlashAttention algorithm and runs it on several threads with OpenMP. One binary contains three versions, selected with `--variant`:

| Variant   | Parallel work                          | Kernels |
|-----------|----------------------------------------|---------|
| `simple`  | query tiles (`omp parallel for`)       | scalar loops, same code as `simple-parallel-flash-attention` |
| `simd`    | query tiles (`omp parallel for`)       | vectorized with `omp simd`, 4 key/value rows per pass |
| `splitkv` | (query tile, key/value chunk) pairs    | same as `simd`, plus a second pass that merges the chunks |

In `simple` and `simd`, one thread handles a whole query tile and walks through all key/value tiles for it. With only a few query tiles (small `N` or large `Bq`), some threads have nothing to do. `splitkv` also cuts the key/value tiles into `S` chunks, so there are `n_query_tiles * S` independent tasks. Each task keeps its own running max, sum and accumulator. A second parallel loop combines them per row:

```
M = max_s m_s
L = sum_s l_s * exp(m_s - M)
O = sum_s a_s * exp(m_s - M) / L
```

The result equals the sequential online softmax up to rounding.

## Requirements

- Linux or macOS with a C11 compiler that supports OpenMP 4.0 or newer (`omp simd`). Tested with GCC 14.3.
- `make`.

On macOS, Apple clang does not ship OpenMP. Install GCC (for example `brew install gcc`) and build with `make CC=gcc-14`.

## Build

```
cd parallel-flash-attention
make
```

This runs

```
gcc -O3 -std=c11 -Wall -Wextra -fopenmp parallel_flash_attention.c -o parallel_flash_attention -lm
```

`make clean` removes the binary.

## Quick start

```
make run      # 10 x 5 example: prints Q, K, V, O and compares O with naive attention
make check    # correctness test of all variants
```

`make check` prints `all checks passed` on success. If a case fails, it prints that case and stops with a non-zero exit code.

## Running the binary directly

```
./parallel_flash_attention [N] [d] [options]
```

`N` (sequence length) and `d` (head dimension) come first and default to 10 and 5. The options can follow in any order:

| Option        | Meaning | Default |
|---------------|---------|---------|
| `--bq Bq`     | query tile size (rows of Q per tile) | 32 |
| `--bk Bk`     | key/value tile size (rows of K and V per tile) | 64 |
| `--variant V` | `simple`, `simd` or `splitkv` | `simd` |
| `--threads T` | number of OpenMP threads; 0 means use `OMP_NUM_THREADS`, or all CPUs if it is not set | 0 |
| `--splits S`  | number of key/value chunks for `splitkv`; 0 means automatic | 0 |
| `--repeat R`  | run the kernel `R` times and report the best and the mean time | 1 |
| `--check`     | also compute naive attention and report the largest absolute difference | off |
| `--seed SEED` | seed used to generate Q, K and V | 42 |
| `--quiet`     | do not print the matrices | off |

Always pass `--quiet` for large `N`, otherwise all four matrices are printed.

Examples:

```
# simd variant, 4 threads, best of 5 runs
./parallel_flash_attention 2048 256 --variant simd --threads 4 --repeat 5 --quiet

# splitkv with 8 chunks per query tile
./parallel_flash_attention 2048 256 --variant splitkv --splits 8 --quiet

# test a tile setup that does not divide N, against naive attention
./parallel_flash_attention 300 64 --bq 16 --bk 16 --variant splitkv --splits 5 --quiet --check
```

## Output

Each run prints one line that is easy to parse in scripts:

```
variant=splitkv threads=4 splits=1 N=2048 d=256 Bq=32 Bk=64 repeat=3 kernel_ms=95.931 mean_ms=103.170
```

- `threads`: the number of OpenMP threads actually used.
- `splits`: the number of key/value chunks used. It is always 1 for `simple` and `simd`.
- `kernel_ms`: the fastest of the `repeat` runs, in milliseconds. Only the attention kernel is timed. The OpenMP threads are created before timing starts, and the random matrix setup and `--check` are not included.
- `mean_ms`: the mean over the `repeat` runs.

With `--check` a second line follows:

```
check: max_abs_err=2.220e-16 PASSED
```

The check passes when the largest absolute difference from naive attention is at most `1e-9`.

Exit codes: 0 on success, 1 for bad arguments (the usage text is printed), 2 if `--check` fails.

## Make targets for experiments

| Target           | What it runs |
|------------------|--------------|
| `make`           | build only |
| `make run`       | small example with printed matrices and `--check` |
| `make check`     | every variant with 1, 3 and 8 threads, `--splits` 0 and 3, and N,d = 10,5 and 257,33 (tiles 8 x 16) |
| `make benchmark` | `simple`, `simd` and `splitkv` one after another with the settings below |
| `make scaling`   | the variant in `VARIANT` once for each thread count in `THREADS_LIST` |
| `make clean`     | remove the binary |

All settings are make variables and can be changed on the command line:

| Variable       | Default   | Used by |
|----------------|-----------|---------|
| `N`, `D`       | 2048, 256 | `benchmark`, `scaling` |
| `BQ`, `BK`     | 32, 64    | `benchmark`, `scaling` |
| `VARIANT`      | `simd`    | `run`, `scaling` |
| `THREADS`      | 0 (OpenMP default) | `benchmark` |
| `SPLITS`       | 0 (automatic) | `benchmark`, `scaling` |
| `REPEAT`       | 5         | `benchmark`, `scaling` |
| `THREADS_LIST` | `1 2 4 8` | `scaling` |

Examples:

```
make benchmark N=4096 D=64 THREADS=8
make scaling VARIANT=splitkv SPLITS=4 THREADS_LIST="1 2 4 8 16"
make benchmark BQ=128 BK=128 REPEAT=10
```

## Notes

How `splitkv` picks the number of chunks. With `--splits 0` it targets about 4 tasks per thread: `S = ceil(4 * threads / n_query_tiles)`, limited to the range 1 to `n_key_tiles`. With the default N=2048 and Bq=32 there are 64 query tiles, so for up to 16 threads `S` is 1 and `splitkv` runs exactly the same code as `simd`. To see the effect of the split, pass `--splits S`, use a larger `Bq`, or use a smaller `N`.

Timing. Use `--repeat` and look at `kernel_ms` (the best run). The first run is often slower because of page faults and cache warm-up. For stable numbers you can pin the threads:

```
OMP_PROC_BIND=close OMP_PLACES=cores ./parallel_flash_attention 2048 256 --threads 8 --repeat 10 --quiet
```

Comparing with the other implementations. All implementations in this repository default to seed 42, accept an explicit `--seed SEED` and fill Q, K and V in the same order, so the outputs can be compared directly when the seeds match. For a sequential baseline, run `../sequential-flash-attention` with the same `N`, `d`, `--bq` and `--bk`.

Stack size. Each thread keeps its tile workspace on its stack: `Bq * Bk + Bq * d + 2 * Bq` doubles (about 650 KB for Bq=256, Bk=64, d=256). If very large tiles crash with a segmentation fault, raise the thread stack size, for example `OMP_STACKSIZE=64M`.

`--check` is slow for large `N`. The naive reference runs on one thread in `O(N^2 d)` time with no tiling.
