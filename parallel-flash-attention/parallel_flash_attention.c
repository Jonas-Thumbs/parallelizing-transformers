#define _GNU_SOURCE

// imports
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <omp.h>

// hardware performance counters (perf_event_open, Linux)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

// cachegrind client requests (they do nothing when not running under valgrind)
#include <valgrind/cachegrind.h>

// default values for N, d, Bq, Bk, and verbosity
#define DEFAULT_N 10
#define DEFAULT_D 5
#define DEFAULT_BQ 32
#define DEFAULT_BK 64
#define DEFAULT_VERBOSE true

// seed for random number generation
#define SEED 42

// maximum absolute error accepted by --check
#define CHECK_TOLERANCE 1e-9


// the different parallelization strategies
typedef enum
{
    VARIANT_SIMD,
    VARIANT_SPLITKV
} Variant;

static const char *VARIANT_NAMES[] = {"simd", "splitkv"};
#define N_VARIANTS ((int)(sizeof(VARIANT_NAMES) / sizeof(VARIANT_NAMES[0])))


// The workspace holds the temporary data of one query tile.
typedef struct
{
    // Bq x Bk temporary attention scores
    double *scores;
    // Running maximum for each query row
    double *max;
    // Running softmax denominator
    double *sum;
    // Bq x d weighted value sums
    double *accum;
} Workspace;


// function to return the smaller of two integers
static int smaller(int a, int b)
{
    return a < b ? a : b;
}


// function to compute the elapsed time in milliseconds between two timespec structures
    // (1000000.0 instead of 1000000, so that the fractional milliseconds are kept)
static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}


// function to allocate memory, exits with an error message if it fails
static void *checked_malloc(size_t bytes)
{
    void *p = malloc(bytes > 0 ? bytes : 1);
    if (p == NULL)
    {
        fprintf(stderr, "Error: out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}


// function to print a matrix with a given name, number of rows (N), and number of columns (d)
static void print_matrix(const char *name, int N, int d, double M[N][d])
{
    printf("%s:\n", name);
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < d; j++)
        {
            printf("%f ", M[i][j]);
        }
        printf("\n");
    }
    printf("\n");
}


// function to reset the workspace for a new query tile
static void reset_workspace(Workspace *work, int rows, int d)
{
    for (int i = 0; i < rows; i++)
    {
        work->max[i] = -INFINITY;
        work->sum[i] = 0.0;
        for (int k = 0; k < d; k++)
        {
            work->accum[(size_t)i * d + k] = 0.0;
        }
    }
}


// function to write the final output for a query tile
static void write_output(int N, int d, double O[N][d], int q_start,
                         int q_rows, const Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        double inv_sum = 1.0 / work->sum[i];
        const double *restrict acc = work->accum + (size_t)i * d;
        double *restrict out = O[q_start + i];

        #pragma omp simd
        for (int k = 0; k < d; k++)
        {
            out[k] = acc[k] * inv_sum;
        }
    }
}


////////////////////////////////////////////////////////////////////////////////
// OPTIMIZED KERNELS: same math, vectorized with "omp simd" and register-blocked
////////////////////////////////////////////////////////////////////////////////

// scores = scale * Qtile * Ktile^T
    // Q points to the first row of the query tile, K to the first row of the key tile.
    // Four key rows are processed together, so each loaded query element is used
    // four times (fewer loads from L1 per floating-point operation).
static void compute_scores_simd(int d, const double *restrict Q,
                                const double *restrict K, int q_rows, int k_rows,
                                int Bk, double scale, double *restrict scores)
{
    for (int i = 0; i < q_rows; i++)
    {
        const double *restrict q = Q + (size_t)i * d;
        double *restrict s = scores + (size_t)i * Bk;
        int j = 0;

        // four key rows at a time
        for (; j + 4 <= k_rows; j += 4)
        {
            const double *restrict k0 = K + (size_t)(j + 0) * d;
            const double *restrict k1 = K + (size_t)(j + 1) * d;
            const double *restrict k2 = K + (size_t)(j + 2) * d;
            const double *restrict k3 = K + (size_t)(j + 3) * d;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;

            #pragma omp simd reduction(+:s0, s1, s2, s3)
            for (int k = 0; k < d; k++)
            {
                s0 += q[k] * k0[k];
                s1 += q[k] * k1[k];
                s2 += q[k] * k2[k];
                s3 += q[k] * k3[k];
            }
            s[j + 0] = s0 * scale;
            s[j + 1] = s1 * scale;
            s[j + 2] = s2 * scale;
            s[j + 3] = s3 * scale;
        }

        // remaining key rows (when k_rows is not a multiple of 4)
        for (; j < k_rows; j++)
        {
            const double *restrict kr = K + (size_t)j * d;
            double s0 = 0.0;

            #pragma omp simd reduction(+:s0)
            for (int k = 0; k < d; k++)
            {
                s0 += q[k] * kr[k];
            }
            s[j] = s0 * scale;
        }
    }
}


// online softmax update for one query tile and one value tile
    // V points to the first row of the value tile.
    // The weights overwrite the scores in place, then four value rows are added
    // into the accumulator together (one load/store of accum per four rows of V).
static void update_softmax_simd(int d, const double *restrict V, int q_rows,
                                int k_rows, int Bk, Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        double *restrict s = work->scores + (size_t)i * Bk;
        double *restrict acc = work->accum + (size_t)i * d;

        // maximum score in this tile
        double tile_max = -INFINITY;
        #pragma omp simd reduction(max:tile_max)
        for (int j = 0; j < k_rows; j++)
        {
            tile_max = s[j] > tile_max ? s[j] : tile_max;
        }

        // rescale earlier contributions only when a previous tile exists and the maximum increased
        double new_max = fmax(work->max[i], tile_max);
        if (work->sum[i] > 0.0 && new_max > work->max[i])
        {
            double alpha = exp(work->max[i] - new_max);
            work->sum[i] *= alpha;

            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                acc[k] *= alpha;
            }
        }

        // weights of this tile (stored in place of the scores)
        double tile_sum = 0.0;
        for (int j = 0; j < k_rows; j++)
        {
            s[j] = exp(s[j] - new_max);
            tile_sum += s[j];
        }
        work->sum[i] += tile_sum;
        work->max[i] = new_max;

        // accumulate the weighted values, four value rows at a time
        int j = 0;
        for (; j + 4 <= k_rows; j += 4)
        {
            const double *restrict v0 = V + (size_t)(j + 0) * d;
            const double *restrict v1 = V + (size_t)(j + 1) * d;
            const double *restrict v2 = V + (size_t)(j + 2) * d;
            const double *restrict v3 = V + (size_t)(j + 3) * d;
            double w0 = s[j], w1 = s[j + 1], w2 = s[j + 2], w3 = s[j + 3];

            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                acc[k] += w0 * v0[k] + w1 * v1[k] + w2 * v2[k] + w3 * v3[k];
            }
        }
        for (; j < k_rows; j++)
        {
            const double *restrict v = V + (size_t)j * d;
            double w = s[j];

            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                acc[k] += w * v[k];
            }
        }
    }
}


// process key/value tiles [kt_begin, kt_end) for one query tile (optimized kernels)
static void process_query_tile(int N, int d, const double *Q, const double *K,
                               const double *V, int q_start, int q_rows,
                               int kt_begin, int kt_end, int Bk, double scale,
                               Workspace *work)
{
    reset_workspace(work, q_rows, d);

    for (int kt = kt_begin; kt < kt_end; kt++)
    {
        int k_start = kt * Bk;
        int k_rows = smaller(Bk, N - k_start);

        compute_scores_simd(d, Q + (size_t)q_start * d, K + (size_t)k_start * d,
                            q_rows, k_rows, Bk, scale, work->scores);
        update_softmax_simd(d, V + (size_t)k_start * d, q_rows, k_rows, Bk, work);
    }
}


////////////////////////////////////////////////////////////////////////////////
// PARALLEL VARIANTS
////////////////////////////////////////////////////////////////////////////////

// VARIANT 1 (simd): same parallelization as simple-parallel-flash-attention
    // (parallel for over query tiles, workspace declared inside each iteration),
    // but with the vectorized, register-blocked kernels
void flashattention_simd(int N, int d, double Q[N][d], double K[N][d],
                         double V[N][d], double O[N][d], int Bq, int Bk)
{
    int n_ktiles = (N + Bk - 1) / Bk;
    double scale = 1.0 / sqrt((double)d);

    #pragma omp parallel for
    for (int q_start = 0; q_start < N; q_start += Bq)
    {
        int q_rows = smaller(Bq, N - q_start);

        // workspace on the stack of the thread running this iteration
        double scores_buf[Bq][Bk];
        double max_buf[Bq];
        double sum_buf[Bq];
        double accum_buf[Bq][d];

        Workspace work = {
            .scores = (double *)scores_buf,
            .max = max_buf,
            .sum = sum_buf,
            .accum = (double *)accum_buf
        };

        process_query_tile(N, d, &Q[0][0], &K[0][0], &V[0][0],
                           q_start, q_rows, 0, n_ktiles, Bk, scale, &work);
        write_output(N, d, O, q_start, q_rows, &work);
    }
}


// resolve the effective number of key/value splits for splitkv:
    // if requested <= 0, pick enough tasks for about 4 per thread (for load balance),
    // clamped to [1, n_ktiles]
static int resolve_splits(int n_qtiles, int n_ktiles, int threads, int requested)
{
    int splits = requested;
    if (splits <= 0)
    {
        int target_tasks = 4 * threads;
        splits = (target_tasks + n_qtiles - 1) / n_qtiles;
    }
    if (splits < 1) splits = 1;
    if (splits > n_ktiles) splits = n_ktiles;
    return splits;
}


// VARIANT 2 (splitkv): parallel over (query tile, key/value chunk) pairs, then merge
    // Each pair produces a partial state (max m_s, sum l_s, accum a_s) over its chunk.
    // The final output of a row is
    //     M = max_s m_s,  L = sum_s l_s * exp(m_s - M),  O = sum_s a_s * exp(m_s - M) / L
    // which is exactly what the sequential online softmax computes.
void flashattention_splitkv(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d], int Bq, int Bk,
                            int splits)
{
    int n_qtiles = (N + Bq - 1) / Bq;
    int n_ktiles = (N + Bk - 1) / Bk;

    splits = resolve_splits(n_qtiles, n_ktiles, omp_get_max_threads(), splits);
    if (splits == 1)
    {
        // no key/value split needed: avoid temporary partial buffers and merge pass
        flashattention_simd(N, d, Q, K, V, O, Bq, Bk);
        return;
    }

    double scale = 1.0 / sqrt((double)d);
    size_t n_tasks = (size_t)n_qtiles * splits;

    // partial states of every (query tile, split) task
    double *part_max = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_sum = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_acc = checked_malloc(n_tasks * Bq * d * sizeof(double));

    // phase 1: independent partial attention for each (query tile, split)
    #pragma omp parallel for collapse(2)
    for (int q_start = 0; q_start < N; q_start += Bq)
    {
        for (int sp = 0; sp < splits; sp++)
        {
            size_t task = (size_t)(q_start / Bq) * splits + sp;
            int q_rows = smaller(Bq, N - q_start);
            // balanced partition of n_ktiles across splits (every split is non-empty)
            int kt_begin = (int)((long long)sp * n_ktiles / splits);
            int kt_end = (int)((long long)(sp + 1) * n_ktiles / splits);

            // only the scores are private to this iteration;
                // max/sum/accum point into the partial arrays
            double scores_buf[Bq][Bk];
            Workspace work = {
                .scores = (double *)scores_buf,
                .max = part_max + task * Bq,
                .sum = part_sum + task * Bq,
                .accum = part_acc + task * Bq * d
            };

            process_query_tile(N, d, &Q[0][0], &K[0][0], &V[0][0],
                               q_start, q_rows, kt_begin, kt_end, Bk, scale, &work);
        }
    }

    // phase 2: merge the partial states of each query tile
    #pragma omp parallel for
    for (int q_start = 0; q_start < N; q_start += Bq)
    {
        size_t first_task = (size_t)(q_start / Bq) * splits;
        int q_rows = smaller(Bq, N - q_start);

        for (int i = 0; i < q_rows; i++)
        {
            double *restrict out = O[q_start + i];

            // global maximum of this row over all splits
            double M = -INFINITY;
            for (int sp = 0; sp < splits; sp++)
            {
                M = fmax(M, part_max[(first_task + sp) * Bq + i]);
            }

            double L = 0.0;
            for (int sp = 0; sp < splits; sp++)
            {
                size_t task = first_task + sp;
                double l = part_sum[task * Bq + i];
                double c = exp(part_max[task * Bq + i] - M);
                const double *restrict a = part_acc + (task * Bq + i) * d;
                L += l * c;

                if (sp == 0)
                {
                    #pragma omp simd
                    for (int k = 0; k < d; k++)
                    {
                        out[k] = c * a[k];
                    }
                }
                else
                {
                    #pragma omp simd
                    for (int k = 0; k < d; k++)
                    {
                        out[k] += c * a[k];
                    }
                }
            }

            double inv_L = 1.0 / L;
            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                out[k] *= inv_L;
            }
        }
    }

    free(part_max);
    free(part_sum);
    free(part_acc);
}


////////////////////////////////////////////////////////////////////////////////
// CORRECTNESS REFERENCE: naive attention (same as naive_attention.c)
////////////////////////////////////////////////////////////////////////////////

static void naive_attention(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d])
{
    double scale = 1.0 / sqrt((double)d);
    double *P = malloc((size_t)N * sizeof(double));
    if (P == NULL)
    {
        fprintf(stderr, "Error: out of memory in naive_attention\n");
        exit(1);
    }

    // one row at a time, so only N extra doubles are needed
    for (int i = 0; i < N; i++)
    {
        double m = -INFINITY;
        for (int j = 0; j < N; j++)
        {
            double s = 0.0;
            for (int k = 0; k < d; k++)
            {
                s += Q[i][k] * K[j][k];
            }
            P[j] = s * scale;
            m = P[j] > m ? P[j] : m;
        }

        double denominator = 0.0;
        for (int j = 0; j < N; j++)
        {
            P[j] = exp(P[j] - m);
            denominator += P[j];
        }

        for (int k = 0; k < d; k++)
        {
            O[i][k] = 0.0;
        }
        for (int j = 0; j < N; j++)
        {
            for (int k = 0; k < d; k++)
            {
                O[i][k] += P[j] * V[j][k];
            }
        }
        for (int k = 0; k < d; k++)
        {
            O[i][k] /= denominator;
        }
    }

    free(P);
}


////////////////////////////////////////////////////////////////////////////////
// CACHE-MISS COUNTERS (perf_event_open, one set of counters per OpenMP thread)
////////////////////////////////////////////////////////////////////////////////

typedef enum
{
    CNT_L1D_LOADS,
    CNT_L1D_MISSES,
    CNT_LLC_LOADS,
    CNT_LLC_MISSES,
    CNT_MINOR_FAULTS,
    N_COUNTERS
} CounterId;

typedef struct
{
    const char *name;
    uint32_t type;
    uint64_t config;
    bool hardware;
} CounterDesc;

#define HW_CACHE_EVENT(cache, op, result) \
    ((uint64_t)(cache) | ((uint64_t)(op) << 8) | ((uint64_t)(result) << 16))

// 4 hardware events (fits common 4-counter PMUs without multiplexing) + 1 software event
static const CounterDesc COUNTER_DESCS[N_COUNTERS] = {
    [CNT_L1D_LOADS] = {"L1D-loads", PERF_TYPE_HW_CACHE,
     HW_CACHE_EVENT(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_ACCESS), true},
    [CNT_L1D_MISSES] = {"L1D-load-misses", PERF_TYPE_HW_CACHE,
     HW_CACHE_EVENT(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS), true},
    [CNT_LLC_LOADS] = {"LLC-loads", PERF_TYPE_HW_CACHE,
     HW_CACHE_EVENT(PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_ACCESS), true},
    [CNT_LLC_MISSES] = {"LLC-load-misses", PERF_TYPE_HW_CACHE,
     HW_CACHE_EVENT(PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS), true},
    [CNT_MINOR_FAULTS] = {"minor-faults", PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS_MIN, false},
};

typedef struct
{
    int threads;
    // fd[t * N_COUNTERS + e]: file descriptor of event e for thread t (-1 if not available)
    int *fd;
    // errno of the first failed open for each event (0 if it opened at least once)
    int open_errno[N_COUNTERS];
    // counts[t * N_COUNTERS + e]: value scaled for multiplexing
    double *counts;
} Counters;


// open one counter for the calling thread, disabled, user space only
static int perf_open(const CounterDesc *desc)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.size = sizeof(attr);
    attr.type = desc->type;
    attr.config = desc->config;
    attr.disabled = 1;
    // count only user space (allowed with kernel.perf_event_paranoid <= 2)
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    // needed to correct the count when the PMU multiplexes the events
    attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;

    // pid = 0, cpu = -1: this thread, on any CPU
    return (int)syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
}


// open the counters on every OpenMP thread. Must be called with the same number of
    // threads as the kernel: OpenMP reuses the same threads for later parallel regions,
    // so the counters opened here follow the threads that run the kernel.
static void counters_open(Counters *c)
{
    c->threads = omp_get_max_threads();
    c->fd = malloc((size_t)c->threads * N_COUNTERS * sizeof(int));
    c->counts = calloc((size_t)c->threads * N_COUNTERS, sizeof(double));
    if (c->fd == NULL || c->counts == NULL)
    {
        fprintf(stderr, "Error: out of memory in counters_open\n");
        exit(1);
    }
    for (int e = 0; e < N_COUNTERS; e++)
    {
        c->open_errno[e] = 0;
    }
    for (int i = 0; i < c->threads * N_COUNTERS; i++)
    {
        c->fd[i] = -1;
    }

    #pragma omp parallel
    {
        int t = omp_get_thread_num();
        for (int e = 0; e < N_COUNTERS; e++)
        {
            int fd = perf_open(&COUNTER_DESCS[e]);
            c->fd[t * N_COUNTERS + e] = fd;
            if (fd < 0)
            {
                int err = errno;
                #pragma omp critical(counter_errno)
                if (c->open_errno[e] == 0) c->open_errno[e] = err;
            }
        }
    }
}


// reset and start all counters
static void counters_start(Counters *c)
{
    for (int i = 0; i < c->threads * N_COUNTERS; i++)
    {
        if (c->fd[i] >= 0)
        {
            ioctl(c->fd[i], PERF_EVENT_IOC_RESET, 0);
            ioctl(c->fd[i], PERF_EVENT_IOC_ENABLE, 0);
        }
    }
}


// stop all counters and read their values
static void counters_stop(Counters *c)
{
    for (int i = 0; i < c->threads * N_COUNTERS; i++)
    {
        if (c->fd[i] >= 0)
        {
            ioctl(c->fd[i], PERF_EVENT_IOC_DISABLE, 0);
        }
    }
    for (int i = 0; i < c->threads * N_COUNTERS; i++)
    {
        uint64_t data[3];
        if (c->fd[i] >= 0 && read(c->fd[i], data, sizeof(data)) == (ssize_t)sizeof(data))
        {
            // data = {value, time_enabled, time_running}
            double value = (double)data[0];
            if (data[2] > 0 && data[2] < data[1])
            {
                value *= (double)data[1] / (double)data[2];
            }
            c->counts[i] = value;
        }
    }
}


static double counter_total(const Counters *c, int e)
{
    double total = 0.0;
    for (int t = 0; t < c->threads; t++)
    {
        total += c->counts[t * N_COUNTERS + e];
    }
    return total;
}


// print a table with one row per event and one column per thread (counts per run)
static void counters_print(const Counters *c, int repeats)
{
    printf("\ncache counters (user space, kernel only, average per run over %d run(s)):\n",
           repeats);
    printf("%-18s %16s", "event", "total");
    for (int t = 0; t < c->threads; t++)
    {
        printf("  %12s%-3d", "thread", t);
    }
    printf("\n");

    for (int e = 0; e < N_COUNTERS; e++)
    {
        printf("%-18s ", COUNTER_DESCS[e].name);
        if (c->open_errno[e] != 0)
        {
            printf("%16s  (%s)\n", "n/a", strerror(c->open_errno[e]));
            continue;
        }
        printf("%16.0f", counter_total(c, e) / repeats);
        for (int t = 0; t < c->threads; t++)
        {
            printf("  %15.0f", c->counts[t * N_COUNTERS + e] / repeats);
        }
        printf("\n");
    }

    // miss rates (only if both events were available)
    static const CounterId pairs[][2] = {
        {CNT_L1D_MISSES, CNT_L1D_LOADS},
        {CNT_LLC_MISSES, CNT_LLC_LOADS},
    };
    for (size_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]); p++)
    {
        CounterId miss = pairs[p][0];
        CounterId ref = pairs[p][1];
        if (c->open_errno[miss] || c->open_errno[ref]) continue;
        double total_ref = counter_total(c, ref);
        if (total_ref > 0)
        {
            printf("%-18s %15.2f%%\n", COUNTER_DESCS[miss].name,
                   100.0 * counter_total(c, miss) / total_ref);
        }
    }

    bool any_hw_missing = false;
    for (int e = 0; e < N_COUNTERS; e++)
    {
        if (c->open_errno[e] != 0 && COUNTER_DESCS[e].hardware)
        {
            any_hw_missing = true;
        }
    }
    if (any_hw_missing)
    {
        printf("note: some hardware events are not available (no PMU, e.g. in a VM, or\n"
               "      kernel.perf_event_paranoid > 2). Use 'make cachegrind' to simulate.\n");
    }
}


static void counters_close(Counters *c)
{
    for (int i = 0; i < c->threads * N_COUNTERS; i++)
    {
        if (c->fd[i] >= 0) close(c->fd[i]);
    }
    free(c->fd);
    free(c->counts);
}


////////////////////////////////////////////////////////////////////////////////
// COMMAND LINE
////////////////////////////////////////////////////////////////////////////////

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [N] [d] [options]\n"
        "  --bq Bq              query tile size (default %d)\n"
        "  --bk Bk              key/value tile size (default %d)\n"
        "  --variant V          simd | splitkv (default simd)\n"
        "  --threads T          number of OpenMP threads (default: OMP_NUM_THREADS)\n"
        "  --splits S           key/value splits for splitkv (default: automatic)\n"
        "  --repeat R           run the kernel R times, report best and mean (default 1)\n"
        "  --counters           count cache misses with perf_event_open\n"
        "  --check              compare with naive attention\n"
        "  --quiet              do not print the matrices\n",
        prog, DEFAULT_BQ, DEFAULT_BK);
}


// run the selected variant once
static void run_kernel(Variant variant, int N, int d, double Q[N][d], double K[N][d],
                       double V[N][d], double O[N][d], int Bq, int Bk, int splits)
{
    switch (variant)
    {
        case VARIANT_SIMD:
            flashattention_simd(N, d, Q, K, V, O, Bq, Bk);
            break;
        case VARIANT_SPLITKV:
            flashattention_splitkv(N, d, Q, K, V, O, Bq, Bk, splits);
            break;
    }
}


// MAIN FUNCTION
int main(int argc, char *argv[])
{
    int N = DEFAULT_N;
    int d = DEFAULT_D;
    int Bq = DEFAULT_BQ;
    int Bk = DEFAULT_BK;
    bool verbose = DEFAULT_VERBOSE;
    bool check = false;
    bool use_counters = false;
    Variant variant = VARIANT_SIMD;
    int threads = 0;
    int splits = 0;
    int repeats = 1;

    // positional arguments N and d (if they are numbers)
    int argi = 1;
    if (argi < argc && argv[argi][0] != '-') N = atoi(argv[argi++]);
    if (argi < argc && argv[argi][0] != '-') d = atoi(argv[argi++]);

    // options, in any order
    for (; argi < argc; argi++)
    {
        const char *a = argv[argi];
        bool has_value = argi + 1 < argc;

        if (strcmp(a, "--bq") == 0 && has_value) Bq = atoi(argv[++argi]);
        else if (strcmp(a, "--bk") == 0 && has_value) Bk = atoi(argv[++argi]);
        else if (strcmp(a, "--threads") == 0 && has_value) threads = atoi(argv[++argi]);
        else if (strcmp(a, "--splits") == 0 && has_value) splits = atoi(argv[++argi]);
        else if (strcmp(a, "--repeat") == 0 && has_value) repeats = atoi(argv[++argi]);
        else if (strcmp(a, "--variant") == 0 && has_value)
        {
            const char *v = argv[++argi];
            int found = -1;
            for (int i = 0; i < N_VARIANTS; i++)
            {
                if (strcmp(v, VARIANT_NAMES[i]) == 0)
                {
                    found = i;
                    break;
                }
            }
            if (found < 0)
            {
                fprintf(stderr, "Error: unknown variant '%s'\n", v);
                usage(argv[0]);
                return 1;
            }
            variant = (Variant)found;
        }
        else if (strcmp(a, "--quiet") == 0) verbose = false;
        else if (strcmp(a, "--check") == 0) check = true;
        else if (strcmp(a, "--counters") == 0) use_counters = true;
        else
        {
            fprintf(stderr, "Error: unknown or incomplete argument '%s'\n", a);
            usage(argv[0]);
            return 1;
        }
    }

    if (N <= 0 || d <= 0 || Bq <= 0 || Bk <= 0 || repeats <= 0)
    {
        fprintf(stderr, "Error: N, d, Bq, Bk and repeat must be positive.\n");
        return 1;
    }

    // thread count
    if (threads > 0) omp_set_num_threads(threads);

    // allocate Q, K, V, O
    size_t matrix_bytes = sizeof(double[N][d]);
    double (*Q)[d] = checked_malloc(matrix_bytes);
    double (*K)[d] = checked_malloc(matrix_bytes);
    double (*V)[d] = checked_malloc(matrix_bytes);
    double (*O)[d] = checked_malloc(matrix_bytes);

    // fill Q, K, V with the same random values as the other implementations
    srand(SEED);
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < d; j++)
        {
            Q[i][j] = (double)rand() / RAND_MAX;
            K[i][j] = (double)rand() / RAND_MAX;
            V[i][j] = (double)rand() / RAND_MAX;
        }
    }

    if (verbose)
    {
        print_matrix("Q", N, d, Q);
        print_matrix("K", N, d, K);
        print_matrix("V", N, d, V);
    }

    // Start the OpenMP threads before timing, so that thread creation is not
        // counted as kernel time. With --counters, this region also opens the counters.
    Counters counters;
    if (use_counters)
    {
        counters_open(&counters);
    }
    else
    {
        #pragma omp parallel
        {
            // empty: only creates the thread pool
        }
    }

    // run the kernel `repeats` times
    struct timespec start, end;
    double best_ms = INFINITY;
    double total_ms = 0.0;

    if (use_counters) counters_start(&counters);
    CACHEGRIND_START_INSTRUMENTATION;

    for (int r = 0; r < repeats; r++)
    {
        clock_gettime(CLOCK_MONOTONIC, &start);
        run_kernel(variant, N, d, Q, K, V, O, Bq, Bk, splits);
        clock_gettime(CLOCK_MONOTONIC, &end);

        double ms = elapsed_ms(start, end);
        total_ms += ms;
        if (ms < best_ms) best_ms = ms;
    }

    CACHEGRIND_STOP_INSTRUMENTATION;
    if (use_counters) counters_stop(&counters);

    // the actual number of splits used by splitkv (for the report)
    int n_qtiles = (N + Bq - 1) / Bq;
    int n_ktiles = (N + Bk - 1) / Bk;
    int splits_used = variant == VARIANT_SPLITKV
                          ? resolve_splits(n_qtiles, n_ktiles, omp_get_max_threads(), splits)
                          : 1;

    // one line per run, easy to parse for the benchmark scripts
    printf("variant=%s threads=%d splits=%d N=%d d=%d Bq=%d Bk=%d "
           "repeat=%d kernel_ms=%.3f mean_ms=%.3f\n",
           VARIANT_NAMES[variant], omp_get_max_threads(), splits_used, N, d, Bq, Bk, repeats,
           best_ms, total_ms / repeats);

    if (use_counters)
    {
        counters_print(&counters, repeats);
        counters_close(&counters);
    }

    if (verbose)
    {
        print_matrix("O", N, d, O);
    }

    // compare with naive attention
    int status = 0;
    if (check)
    {
        double (*R)[d] = checked_malloc(matrix_bytes);
        naive_attention(N, d, Q, K, V, R);

        double max_err = 0.0;
        for (int i = 0; i < N; i++)
        {
            for (int k = 0; k < d; k++)
            {
                double err = fabs(O[i][k] - R[i][k]);
                if (isnan(err)) max_err = INFINITY;  // a NaN in the output is a failure
                else if (err > max_err) max_err = err;
            }
        }
        bool ok = max_err <= CHECK_TOLERANCE;
        printf("check: max_abs_err=%.3e %s\n", max_err, ok ? "PASSED" : "FAILED");
        status = ok ? 0 : 2;
        free(R);
    }

    free(Q);
    free(K);
    free(V);
    free(O);

    return status;
}
