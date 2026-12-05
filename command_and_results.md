# Commands and Results

## Runtime environment

These results were collected on Northern Arizona University's **Monsoon** computing cluster. The tables below contain the recorded measurements from our experiments.

| Setting | Recorded setup |
|---|---|
| Compute node | `cn38` |
| CPU | Intel Xeon E5-2680 v4 @ 2.40 GHz |
| Physical CPU topology | 2 sockets × 14 cores = 28 cores visible on the node |
| Hardware threads | 1 per core (28 logical CPUs visible) |
| CPU architecture | x86-64, AVX2 supported |
| Cache | L1d: 896 KiB total; L2: 7 MiB total; L3: 70 MiB total across two sockets |
| Compiler | GCC 14.3.1 (`gcc (GCC) 14.3.1 20251022`) |
| Build options | `-O3 -std=c11 -Wall -Wextra`; `-fopenmp` for OpenMP executables; linked with `-lm` |
| Slurm resource request | One node, one task, 8 CPUs per task, 8 GiB memory; the example command below requests one hour |
| OpenMP environment for main runs | `OMP_DYNAMIC=FALSE`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`, `OMP_SCHEDULE=static` |
| Reference workload | `N=2048`, `d=256`, `Bq=32`, `Bk=64`, seed `42` |
| Thread count | 4 for parallel runs unless the experiment changes it |
| Repetitions | Five separate process executions per configuration; `--repeat 1` for the combined program |
| Measurements | `kernel_ms` in milliseconds; baseline process-wide minor/major page faults and maximum RSS from GNU `/usr/bin/time`; additional process-wide user-space cache counters from `perf` |

**Important:** The compute node had 28 physical CPU cores. Our Slurm allocation requested 8. Most parallel experiments used 4 OpenMP threads, while thread-scaling experiments tested 1, 2, 4, and 8 threads. All commands below were performed in a Bash terminal in the repository root. In each result table, Run 1–5 are the recorded `kernel_ms` values; Mean is the arithmetic mean and SD is the standard deviation.

All instructions below assume a Monsoon run.

## 0. Get a Monsoon compute node

Run this from the Monsoon login terminal (not from inside an existing compute-node allocation):

```bash
srun --partition=core \
     --nodes=1 \
     --ntasks=1 \
     --cpus-per-task=8 \
     --mem=8G \
     --time=01:00:00 \
     --pty bash
```

Confirm the allocation after the shell opens:

```bash
hostname
echo "$SLURM_JOB_ID"
echo "$SLURM_CPUS_PER_TASK"
```

## 1. Build and verify correctness
```bash
cd /scratch/heb229/parallelizing-transformers-main/parallelizing-transformers-main
mkdir -p results
export OMP_DYNAMIC=FALSE
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_SCHEDULE=static
make -B -C naive_attention
make -B -C sequential-flash-attention
make -B -C simple-parallel-flash-attention
make -B -C parallel-flash-attention
lscpu | tee results/hardware.txt
gcc --version | tee results/compiler.txt
hostname | tee results/node.txt
```

### Correctness checks

```bash
make -C parallel-flash-attention check 2>&1 | tee results/correctness.txt
for variant in simple simd splitkv
do
    echo "Variant=$variant"
    ./parallel-flash-attention/parallel_flash_attention \
        2048 256 --variant "$variant" --threads 4 --splits 4 \
        --bq 32 --bk 64 --seed 42 --check --quiet
done | tee results/large_correctness.txt
```

| Check | Maximum absolute error | Result |
| --- | ---: | --- |
| simple | 5.440e-15 | PASSED |
| simd | 4.663e-15 | PASSED |
| splitkv | 4.052e-15 | PASSED |

The built-in correctness checks passed. The standalone sequential and original OpenMP executables were not independently checked by this suite. They were subsequently compared against the naive reference using printed output matrices (Section 10).

## 2. Implementation comparison
```bash
for trial in 1 2 3 4 5
do
    echo "Trial=$trial"
    /usr/bin/time -f "minor=%R major=%F rss_kb=%M" \
        ./naive_attention/naive_attention 2048 256 --seed 42 --quiet
done 2>&1 | tee results/baseline_naive.txt
```

```bash
for trial in 1 2 3 4 5
do
    echo "Trial=$trial"
    /usr/bin/time -f "minor=%R major=%F rss_kb=%M" \
        ./sequential-flash-attention/sequential_flash_attention \
        2048 256 --bq 32 --bk 64 --seed 42 --quiet
done 2>&1 | tee results/baseline_sequential.txt
```

```bash
for trial in 1 2 3 4 5
do
    echo "Trial=$trial"
    OMP_NUM_THREADS=4 /usr/bin/time -f "minor=%R major=%F rss_kb=%M" \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
        2048 256 --bq 32 --bk 64 --seed 42 --quiet
done 2>&1 | tee results/baseline_standalone.txt
```

```bash
for variant in simple simd splitkv
do
    for trial in 1 2 3 4 5
    do
        echo "Variant=$variant Trial=$trial"
        /usr/bin/time -f "minor=%R major=%F rss_kb=%M" \
            ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant "$variant" --threads 4 --splits 4 \
            --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
    done
done 2>&1 | tee results/baseline_combined.txt
```

| Implementation | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive | 5771.970 | 5969.766 | 5810.026 | 5999.811 | 5830.242 | 5876.363 | 101.722 |
| sequential | 2185.757 | 2014.998 | 2107.687 | 1521.296 | 2099.585 | 1985.865 | 266.647 |
| standalone_simple | 762.134 | 494.855 | 419.140 | 419.364 | 418.117 | 502.722 | 148.702 |
| simple | 824.138 | 527.107 | 427.499 | 427.492 | 423.098 | 525.867 | 172.397 |
| simd | 155.817 | 155.779 | 157.121 | 155.206 | 155.096 | 155.804 | 0.805 |
| splitkv | 170.114 | 171.515 | 171.166 | 170.806 | 171.588 | 171.038 | 0.603 |

### Process-wide resource measurements (five-run means)
| Implementation | Minor page faults | Major page faults | Peak RSS (KiB) |
| --- | ---: | ---: | ---: |
| naive | 3199.4 | 0.0 | 83428.0 |
| sequential | 2164.4 | 0.0 | 18270.4 |
| standalone_simple | 2244.2 | 1.0 | 18419.2 |
| simple | 2247.4 | 0.8 | 18543.2 |
| simd | 2246.8 | 1.0 | 18538.4 |
| splitkv | 2731.8 | 0.0 | 34888.8 |

## 3. Thread scaling
```bash
for threads in 1 2 4 8
do
    for trial in 1 2 3 4 5
    do
        echo "Threads=$threads Trial=$trial"
        OMP_NUM_THREADS="$threads" \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
            2048 256 --bq 32 --bk 64 --seed 42 --quiet
    done
done | tee results/scaling_standalone.txt
```

```bash
for variant in simple simd splitkv
do
    for threads in 1 2 4 8
    do
        for trial in 1 2 3 4 5
        do
            echo "Threads=$threads Trial=$trial"
            ./parallel-flash-attention/parallel_flash_attention \
                2048 256 --variant "$variant" --threads "$threads" \
                --splits 4 --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
        done
    done
done | tee results/scaling_combined.txt
```

The combined results are saved in results/scaling_combined.txt, with each measurement labeled by its variant and thread count.

| Implementation | Threads | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standalone_simple | 1 | 2101.858 | 1448.003 | 1440.616 | 1439.738 | 1441.279 | 1574.299 | 294.933 |
| standalone_simple | 2 | 1161.208 | 825.409 | 732.349 | 721.733 | 721.682 | 832.476 | 188.865 |
| standalone_simple | 4 | 739.246 | 489.006 | 416.806 | 419.293 | 414.556 | 495.781 | 139.648 |
| standalone_simple | 8 | 403.632 | 328.365 | 259.145 | 246.345 | 209.132 | 289.324 | 77.103 |
| simple | 1 | 2122.163 | 1490.528 | 1492.996 | 1477.806 | 1477.770 | 1612.253 | 285.136 |
| simple | 2 | 1232.653 | 849.327 | 750.978 | 741.271 | 768.020 | 868.450 | 208.008 |
| simple | 4 | 703.235 | 484.894 | 470.092 | 431.769 | 425.387 | 503.075 | 114.676 |
| simple | 8 | 417.657 | 368.497 | 294.215 | 280.714 | 256.507 | 323.518 | 67.206 |
| simd | 1 | 997.589 | 626.018 | 589.110 | 536.793 | 543.809 | 658.664 | 192.885 |
| simd | 2 | 590.026 | 400.826 | 310.312 | 311.122 | 307.958 | 384.049 | 121.710 |
| simd | 4 | 296.074 | 257.726 | 238.619 | 191.537 | 190.534 | 234.898 | 45.072 |
| simd | 8 | 149.720 | 149.459 | 143.946 | 113.266 | 113.606 | 133.999 | 18.913 |
| splitkv | 1 | 966.316 | 673.123 | 614.067 | 593.211 | 591.957 | 687.735 | 159.182 |
| splitkv | 2 | 655.392 | 443.131 | 339.361 | 342.459 | 337.137 | 423.496 | 137.172 |
| splitkv | 4 | 324.149 | 302.466 | 250.623 | 199.543 | 183.926 | 252.141 | 61.522 |
| splitkv | 8 | 164.268 | 163.928 | 151.726 | 151.987 | 132.449 | 152.872 | 12.955 |

## 4. Input-size scaling
```bash
for config in "512 64" "1024 64" "2048 64" "2048 256"
do
    read N d <<< "$config"
    for trial in 1 2 3 4 5
    do
        echo "N=$N d=$d Trial=$trial"
        ./naive_attention/naive_attention "$N" "$d" --seed 42 --quiet
    done
done | tee results/input_naive.txt
```

```bash
for config in "512 64" "1024 64" "2048 64" "2048 256"
do
    read N d <<< "$config"
    for trial in 1 2 3 4 5
    do
        echo "N=$N d=$d Trial=$trial"
        ./sequential-flash-attention/sequential_flash_attention \
            "$N" "$d" --bq 32 --bk 64 --seed 42 --quiet
    done
done | tee results/input_sequential.txt
```

```bash
for config in "512 64" "1024 64" "2048 64" "2048 256"
do
    read N d <<< "$config"
    for trial in 1 2 3 4 5
    do
        echo "N=$N d=$d Trial=$trial"
        OMP_NUM_THREADS=4 \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
            "$N" "$d" --bq 32 --bk 64 --seed 42 --quiet
    done
done | tee results/input_standalone.txt
```

```bash
for variant in simple simd splitkv
do
    for config in "512 64" "1024 64" "2048 64" "2048 256"
    do
        read N d <<< "$config"
        for trial in 1 2 3 4 5
        do
            echo "Variant=$variant N=$N d=$d Trial=$trial"
            ./parallel-flash-attention/parallel_flash_attention \
                "$N" "$d" --variant "$variant" --threads 4 --splits 4 \
                --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
        done
    done
done | tee results/input_combined.txt
```

The combined results are saved in results/scaling_combined.txt, with each measurement labeled by its variant and thread count.

| Implementation | N | d | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| naive | 512 | 64 | 104.932 | 111.805 | 109.078 | 106.282 | 110.965 | 108.612 | 2.955 |
| naive | 1024 | 64 | 460.186 | 406.285 | 486.412 | 445.377 | 492.184 | 458.089 | 34.693 |
| naive | 2048 | 64 | 1678.670 | 1673.330 | 1683.219 | 1701.186 | 1342.748 | 1615.831 | 153.016 |
| naive | 2048 | 256 | 5260.369 | 5863.325 | 5920.775 | 5237.780 | 5750.610 | 5606.572 | 332.136 |
| sequential | 512 | 64 | 47.154 | 46.978 | 47.505 | 51.050 | 49.329 | 48.403 | 1.751 |
| sequential | 1024 | 64 | 186.798 | 187.450 | 187.595 | 186.604 | 140.028 | 177.695 | 21.061 |
| sequential | 2048 | 64 | 645.289 | 741.208 | 643.619 | 750.879 | 538.032 | 663.805 | 86.808 |
| sequential | 2048 | 256 | 2010.970 | 2115.332 | 1540.447 | 2085.265 | 2090.205 | 1968.444 | 242.404 |
| standalone_simple | 512 | 64 | 11.876 | 12.044 | 11.882 | 11.900 | 13.206 | 12.182 | 0.577 |
| standalone_simple | 1024 | 64 | 45.670 | 46.175 | 47.359 | 45.861 | 45.863 | 46.186 | 0.680 |
| standalone_simple | 2048 | 64 | 181.129 | 172.838 | 128.012 | 128.531 | 128.197 | 147.741 | 26.855 |
| standalone_simple | 2048 | 256 | 431.127 | 417.249 | 414.821 | 413.197 | 412.943 | 417.867 | 7.608 |
| simple | 512 | 64 | 13.211 | 12.683 | 13.426 | 12.654 | 13.425 | 13.080 | 0.386 |
| simple | 1024 | 64 | 52.820 | 48.997 | 48.835 | 48.938 | 49.764 | 49.871 | 1.689 |
| simple | 2048 | 64 | 193.461 | 145.795 | 145.557 | 145.693 | 98.849 | 145.871 | 33.452 |
| simple | 2048 | 256 | 431.138 | 427.801 | 421.633 | 421.002 | 419.990 | 424.313 | 4.888 |
| simd | 512 | 64 | 5.744 | 5.505 | 5.539 | 5.528 | 5.502 | 5.564 | 0.102 |
| simd | 1024 | 64 | 20.663 | 20.673 | 20.600 | 20.636 | 20.661 | 20.647 | 0.029 |
| simd | 2048 | 64 | 81.152 | 80.502 | 80.382 | 80.516 | 80.502 | 80.611 | 0.307 |
| simd | 2048 | 256 | 279.925 | 242.599 | 193.530 | 180.630 | 160.049 | 211.347 | 48.919 |
| splitkv | 512 | 64 | 6.408 | 6.354 | 6.338 | 6.320 | 6.356 | 6.355 | 0.033 |
| splitkv | 1024 | 64 | 22.635 | 23.167 | 22.751 | 22.632 | 22.711 | 22.779 | 0.223 |
| splitkv | 2048 | 64 | 86.422 | 86.096 | 86.289 | 77.064 | 74.305 | 82.035 | 5.880 |
| splitkv | 2048 | 256 | 282.463 | 203.443 | 200.545 | 176.857 | 174.857 | 207.633 | 43.843 |

## 5. Query-tile sensitivity (`Bq`)
```bash
for bq in 16 32 64 128
do
    for trial in 1 2 3 4 5
    do
        echo "Bq=$bq Trial=$trial"
        ./sequential-flash-attention/sequential_flash_attention \
            2048 256 --bq "$bq" --bk 64 --seed 42 --quiet
    done
done | tee results/bq_sequential.txt
```

```bash
for bq in 16 32 64 128
do
    for trial in 1 2 3 4 5
    do
        echo "Bq=$bq Trial=$trial"
        OMP_NUM_THREADS=4 \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
            2048 256 --bq "$bq" --bk 64 --seed 42 --quiet
    done
done | tee results/bq_standalone.txt
```

```bash
for variant in simple simd splitkv
do
    for bq in 16 32 64 128
    do
        for trial in 1 2 3 4 5
        do
            echo "Variant=$variant Bq=$bq Trial=$trial"
            ./parallel-flash-attention/parallel_flash_attention \
                2048 256 --variant "$variant" --threads 4 --splits 4 \
                --bq "$bq" --bk 64 --seed 42 --repeat 1 --quiet
        done
    done
done | tee results/bq_combined.txt
```

| Implementation | Bq | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequential | 16 | 2174.216 | 2076.242 | 2197.929 | 1525.482 | 1508.971 | 1896.568 | 349.330 |
| sequential | 32 | 2107.944 | 2136.567 | 1524.990 | 2128.153 | 2137.302 | 2006.991 | 269.707 |
| sequential | 64 | 1508.308 | 1492.539 | 1490.851 | 1488.074 | 2199.799 | 1635.914 | 315.320 |
| sequential | 128 | 2036.544 | 2107.012 | 2134.371 | 1498.912 | 1479.497 | 1851.267 | 332.509 |
| standalone_simple | 16 | 794.804 | 510.369 | 419.369 | 417.256 | 413.288 | 511.017 | 163.766 |
| standalone_simple | 32 | 410.717 | 412.508 | 414.302 | 411.912 | 413.093 | 412.506 | 1.334 |
| standalone_simple | 64 | 424.308 | 425.329 | 425.706 | 425.205 | 426.934 | 425.496 | 0.953 |
| standalone_simple | 128 | 409.051 | 409.238 | 409.455 | 422.526 | 410.538 | 412.162 | 5.822 |
| simple | 16 | 798.533 | 515.278 | 434.053 | 430.691 | 425.934 | 520.898 | 159.539 |
| simple | 32 | 424.881 | 425.161 | 428.883 | 431.044 | 422.603 | 426.514 | 3.388 |
| simple | 64 | 434.775 | 435.332 | 435.712 | 434.122 | 434.322 | 434.853 | 0.669 |
| simple | 128 | 418.217 | 418.262 | 418.474 | 417.876 | 418.827 | 418.331 | 0.350 |
| simd | 16 | 159.032 | 158.898 | 161.896 | 162.747 | 162.961 | 161.107 | 1.996 |
| simd | 32 | 161.777 | 159.770 | 159.900 | 158.359 | 158.944 | 159.750 | 1.296 |
| simd | 64 | 157.732 | 158.746 | 157.013 | 158.040 | 156.123 | 157.531 | 1.003 |
| simd | 128 | 153.700 | 154.199 | 152.248 | 153.544 | 153.532 | 153.445 | 0.722 |
| splitkv | 16 | 174.295 | 174.543 | 175.825 | 175.863 | 175.229 | 175.151 | 0.719 |
| splitkv | 32 | 172.154 | 171.825 | 172.612 | 173.019 | 172.443 | 172.411 | 0.453 |
| splitkv | 64 | 169.585 | 171.155 | 171.864 | 171.040 | 171.797 | 171.088 | 0.918 |
| splitkv | 128 | 168.322 | 168.860 | 169.629 | 166.363 | 169.684 | 168.572 | 1.358 |

## 6. Key/value-tile sensitivity (`Bk`)
```bash
for bk in 16 32 64 128
do
    for trial in 1 2 3 4 5
    do
        echo "Bk=$bk Trial=$trial"
        ./sequential-flash-attention/sequential_flash_attention \
            2048 256 --bq 32 --bk "$bk" --seed 42 --quiet
    done
done | tee results/bk_sequential.txt
```

```bash
for bk in 16 32 64 128
do
    for trial in 1 2 3 4 5
    do
        echo "Bk=$bk Trial=$trial"
        OMP_NUM_THREADS=4 \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
            2048 256 --bq 32 --bk "$bk" --seed 42 --quiet
    done
done | tee results/bk_standalone.txt
```

```bash
for variant in simple simd splitkv
do
    for bk in 16 32 64 128
    do
        for trial in 1 2 3 4 5
        do
            echo "Variant=$variant Bk=$bk Trial=$trial"
            ./parallel-flash-attention/parallel_flash_attention \
                2048 256 --variant "$variant" --threads 4 --splits 4 \
                --bq 32 --bk "$bk" --seed 42 --repeat 1 --quiet
        done
    done
done | tee results/bk_combined.txt
```

| Implementation | Bk | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequential | 16 | 2057.851 | 2129.125 | 1543.130 | 2115.897 | 2146.239 | 1998.448 | 256.689 |
| sequential | 32 | 1562.302 | 2073.550 | 2127.022 | 2147.134 | 2071.520 | 1996.306 | 244.857 |
| sequential | 64 | 1558.454 | 2134.162 | 2066.712 | 2196.285 | 2014.624 | 1994.047 | 252.971 |
| sequential | 128 | 1592.220 | 1573.761 | 1573.300 | 2104.968 | 2215.193 | 1811.888 | 320.325 |
| standalone_simple | 16 | 758.395 | 496.180 | 419.708 | 423.065 | 416.568 | 502.783 | 146.689 |
| standalone_simple | 32 | 418.717 | 418.018 | 422.801 | 426.887 | 420.566 | 421.398 | 3.585 |
| standalone_simple | 64 | 415.377 | 413.997 | 414.199 | 413.216 | 417.503 | 414.858 | 1.669 |
| standalone_simple | 128 | 433.090 | 431.902 | 435.850 | 434.561 | 431.498 | 433.380 | 1.824 |
| simple | 16 | 797.381 | 505.123 | 437.095 | 431.519 | 432.505 | 520.725 | 157.731 |
| simple | 32 | 427.967 | 428.013 | 425.001 | 424.050 | 429.077 | 426.822 | 2.169 |
| simple | 64 | 424.049 | 422.980 | 426.235 | 426.282 | 426.688 | 425.247 | 1.635 |
| simple | 128 | 443.917 | 442.876 | 444.568 | 441.013 | 441.364 | 442.748 | 1.551 |
| simd | 16 | 142.633 | 143.032 | 145.901 | 145.666 | 145.839 | 144.614 | 1.635 |
| simd | 32 | 159.649 | 159.870 | 160.075 | 159.426 | 163.040 | 160.412 | 1.489 |
| simd | 64 | 159.608 | 159.277 | 157.597 | 158.410 | 161.262 | 159.231 | 1.380 |
| simd | 128 | 194.832 | 197.823 | 191.558 | 197.958 | 192.236 | 194.881 | 3.007 |
| splitkv | 16 | 161.457 | 160.628 | 160.959 | 162.664 | 162.012 | 161.544 | 0.816 |
| splitkv | 32 | 171.414 | 171.068 | 171.090 | 169.294 | 171.147 | 170.803 | 0.855 |
| splitkv | 64 | 170.651 | 169.527 | 173.577 | 171.031 | 173.333 | 171.624 | 1.763 |
| splitkv | 128 | 180.011 | 205.076 | 200.620 | 203.687 | 201.845 | 198.248 | 10.336 |

## 7. SplitKV split-count sensitivity
```bash
for splits in 1 2 4 8
do
    for trial in 1 2 3 4 5
    do
        echo "Splits=$splits Trial=$trial"
        ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant splitkv --threads 4 --splits "$splits" \
            --bq 128 --bk 64 --seed 42 --repeat 1 --quiet
    done
done | tee results/splitkv_sensitivity.txt
```

| Requested splits | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 297.848 | 295.835 | 225.700 | 211.345 | 173.119 | 240.769 | 54.680 |
| 2 | 186.402 | 166.035 | 166.194 | 168.090 | 167.093 | 170.763 | 8.781 |
| 4 | 169.140 | 168.790 | 168.175 | 168.087 | 167.737 | 168.386 | 0.567 |
| 8 | 172.686 | 170.825 | 172.728 | 170.586 | 170.961 | 171.557 | 1.058 |

## 8. Random-seed sensitivity
```bash
for seed in 42 123 456
do
    for trial in 1 2 3 4 5
    do
        echo "Seed=$seed Trial=$trial"
        ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant simd --threads 4 \
            --bq 32 --bk 64 --seed "$seed" --repeat 1 --quiet
    done
done | tee results/seed_sensitivity.txt
```

| Seed | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 301.017 | 302.490 | 224.460 | 212.103 | 175.002 | 243.014 | 56.628 |
| 123 | 174.572 | 157.560 | 155.898 | 157.950 | 157.437 | 160.683 | 7.803 |
| 456 | 156.931 | 156.701 | 157.239 | 156.384 | 155.179 | 156.487 | 0.795 |

## 9. OpenMP scheduling
The combined `simple` and `simd` query-tile loop must use `#pragma omp parallel for schedule(runtime)` for the scheduling comparison.

```bash
export OMP_SCHEDULE=static
for variant in simple simd
do
    for trial in 1 2 3 4 5
    do
        echo "Schedule=static Variant=$variant Trial=$trial"
        ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant "$variant" --threads 4 \
            --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
    done
done | tee results/scheduling_static.txt
```

```bash
export OMP_SCHEDULE=dynamic
for variant in simple simd
do
    for trial in 1 2 3 4 5
    do
        echo "Schedule=dynamic Variant=$variant Trial=$trial"
        ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant "$variant" --threads 4 \
            --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
    done
done | tee results/scheduling_dynamic.txt
```

```bash
export OMP_SCHEDULE=guided
for variant in simple simd
do
    for trial in 1 2 3 4 5
    do
        echo "Schedule=guided Variant=$variant Trial=$trial"
        ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant "$variant" --threads 4 \
            --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
    done
done | tee results/scheduling_guided.txt
export OMP_SCHEDULE=static
```

| Schedule | Implementation | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Mean (ms) | SD (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| static | simple | 818.899 | 524.275 | 428.817 | 447.231 | 422.603 | 528.365 | 167.410 |
| static | simd | 155.215 | 155.143 | 156.183 | 158.136 | 156.603 | 156.256 | 1.223 |
| dynamic | simple | 776.616 | 502.571 | 424.670 | 430.030 | 431.363 | 513.050 | 150.792 |
| dynamic | simd | 155.853 | 156.911 | 156.288 | 156.875 | 159.376 | 157.061 | 1.367 |
| guided | simple | 776.381 | 504.202 | 429.520 | 426.656 | 421.586 | 511.669 | 151.838 |
| guided | simd | 155.437 | 155.571 | 153.808 | 155.186 | 156.019 | 155.204 | 0.837 |

---


## 10. Independent correctness comparison (from printed)

These checks use the same seed and dimensions for all implementations. The final query and key/value tiles are incomplete because `N=17`, `Bq=8`, and `Bk=6`. No `--quiet` option is used, so the programs print their matrices.

```bash
./naive_attention/naive_attention 17 8 --seed 42 \
    > results/check_naive_output.txt

./sequential-flash-attention/sequential_flash_attention \
    17 8 --bq 8 --bk 6 --seed 42 \
    > results/check_sequential_output.txt

OMP_NUM_THREADS=4 \
./simple-parallel-flash-attention/simple_parallel_flash_attention \
    17 8 --bq 8 --bk 6 --seed 42 \
    > results/check_standalone_output.txt
```

| Comparison against naive | Output values checked | Maximum difference at printed precision |
|---|---:|---:|
| Sequential FlashAttention | 136 | 0.000000 |
| Standalone OpenMP FlashAttention | 136 | 0.000000 |

The three input matrices and all 136 printed output values match across the files. Values are printed to six decimal places, so this establishes agreement at that precision, not a full double-precision error bound. The combined-program `--check` results in Section 1 report higher-precision maximum absolute errors.

## 11. Process-wide cache-counter comparison

We evaluated cache behavior using Linux `perf stat`, collecting five measurements for each of the six implementations. All implementations used `N=2048`, `d=256`, and seed `42`. The tiled implementations used `Bq=32` and `Bk=64`. The parallel implementations used four OpenMP threads, and SplitKV requested four key/value partitions.

### Commands

```bash
for trial in 1 2 3 4 5
do
    echo "Implementation=naive Trial=$trial"
    perf stat -e cache-references,cache-misses \
        ./naive_attention/naive_attention 2048 256 --seed 42 --quiet
done 2>&1 | tee results/cache_naive.txt
```
```bash
for trial in 1 2 3 4 5
do
    echo "Implementation=sequential Trial=$trial"
    perf stat -e cache-references,cache-misses \
        ./sequential-flash-attention/sequential_flash_attention \
        2048 256 --bq 32 --bk 64 --seed 42 --quiet
done 2>&1 | tee results/cache_sequential.txt
```
```bash
for trial in 1 2 3 4 5
do
    echo "Implementation=standalone Trial=$trial"
    OMP_NUM_THREADS=4 perf stat -e cache-references,cache-misses \
        ./simple-parallel-flash-attention/simple_parallel_flash_attention \
        2048 256 --bq 32 --bk 64 --seed 42 --quiet
done 2>&1 | tee results/cache_standalone.txt
```
```bash
for variant in simple simd splitkv
do
    for trial in 1 2 3 4 5
    do
        echo "Variant=$variant Trial=$trial"
        perf stat -e cache-references,cache-misses \
            ./parallel-flash-attention/parallel_flash_attention \
            2048 256 --variant "$variant" --threads 4 --splits 4 \
            --bq 32 --bk 64 --seed 42 --repeat 1 --quiet
    done
done 2>&1 | tee results/cache_combined.txt
```

### Recorded results

| Implementation | Trials | Mean cache references | Mean cache misses | Aggregate miss/reference ratio |
|---|---:|---:|---:|---:|
| `naive` | 5 | 1,215,655,089 | 1,106,242 | 0.091% |
| `sequential` | 5 | 21,335,234 | 88,941 | 0.417% |
| `standalone` | 5 | 19,915,932 | 122,637 | 0.616% |
| `simple` | 5 | 21,348,501 | 8,993 | 0.042% |
| `simd` | 5 | 19,787,428 | 70,637 | 0.357% |
| `splitkv` | 5 | 21,055,876 | 334,004 | 1.586% |

The cache miss/reference ratio is calculated as `100 × total cache misses / total cache references` across the five trials. The `perf` output identifies these as user-space, process-wide hardware events, rather than kernel-only measurements or individual L1, L2, and L3 cache statistics.

Some cache measurements varied considerably between trials. For example, one sequential run recorded 1,528 cache misses, while some combined `simple` runs recorded approximately 2,000. Therefore, these results provide a comparison of recorded cache activity but do not independently establish that a particular optimization improved cache locality.

---

## Summary

The experimental evaluation included 525 measured executions: 495 kernel-timing trials across eight experiment groups and 30 cache-counter trials using `perf`. Three independent printed-output correctness checks were also performed. The cache-counter trials additionally recorded kernel execution times but were analyzed separately from the other timing measurements.
