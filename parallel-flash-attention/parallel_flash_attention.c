// Parallel FlashAttention in C with OpenMP.
//
// Variants (--variant):
//   simple   parallel for over query tiles, scalar kernels (from simple-parallel-flash-attention)
//   simd     same parallelization, kernels vectorized with "omp simd" and 4-row blocking
//   splitkv  parallel over (query tile, key/value chunk) pairs with the simd kernels,
//            followed by a pass that merges the partial results of each query tile

// needed for clock_gettime
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define DEFAULT_N 10
#define DEFAULT_D 5
#define DEFAULT_BQ 32
#define DEFAULT_BK 64
#define SEED 42
// largest absolute error accepted by --check
#define CHECK_TOLERANCE 1e-9

typedef enum { VARIANT_SIMPLE, VARIANT_SIMD, VARIANT_SPLITKV } Variant;
static const char *VARIANT_NAMES[] = {"simple", "simd", "splitkv"};

// Temporary data of one query tile.
typedef struct
{
    double *scores; // Bq x Bk attention scores
    double *max;    // running maximum of each query row
    double *sum;    // running softmax denominator of each query row
    double *accum;  // Bq x d weighted sums of value rows
} Workspace;


// Return the smaller of a and b.
// Used to get the size of the last tile, which can be shorter than Bq or Bk.
static int smaller(int a, int b)
{
    return a < b ? a : b;
}


// Return end - start in milliseconds.
// Seconds and nanoseconds are converted separately; the nanosecond part is divided
// in floating point so that fractions of a millisecond are kept.
static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}


// malloc() that never returns NULL.
// On failure it prints the requested size to stderr and exits with status 1.
static void *checked_malloc(size_t bytes)
{
    void *p = malloc(bytes);
    if (p == NULL)
    {
        fprintf(stderr, "Error: out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}


// Print matrix M (N rows, d columns).
// Prints "name:", then one row per line with 6 decimals, then a blank line.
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


// Prepare the workspace before a query tile (or a key/value chunk in splitkv).
// For each of the first `rows` rows: max = -inf (no score seen yet), sum = 0,
// and the accum row is set to 0.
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


// Finish a query tile: O[q_start + i] = accum[i] / sum[i] for its q_rows rows.
// Each row is multiplied by 1 / sum[i] (one division per row), vectorized over d.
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
// KERNELS
// Q, K and V point to the first row of the current tile.
////////////////////////////////////////////////////////////////////////////////

// Scalar kernel: attention scores of one query tile against one key tile.
// For every query row i and key row j: scores[i][j] = scale * dot(Q[i], K[j]),
// with scale = 1 / sqrt(d). scores has row stride Bk; only the first k_rows
// columns of each row are written.
static void compute_scores(int d, const double *Q, const double *K, int q_rows,
                           int k_rows, int Bk, double scale, double *scores)
{
    for (int i = 0; i < q_rows; i++)
    {
        for (int j = 0; j < k_rows; j++)
        {
            double s = 0.0;
            for (int k = 0; k < d; k++)
            {
                s += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            }
            scores[(size_t)i * Bk + j] = s * scale;
        }
    }
}


// Scalar kernel: add one key/value tile to the running (online) softmax.
// For every query row:
//   1. find the largest score in this tile and the new running max
//   2. scale the old sum and accum by exp(old_max - new_max) (0 for the first tile)
//   3. for each key row j: w = exp(score - new_max); add w to sum and w * V[j] to accum
//   4. store the new running max
static void update_softmax(int d, const double *V, int q_rows, int k_rows,
                           int Bk, Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        double *s = work->scores + (size_t)i * Bk;
        double *acc = work->accum + (size_t)i * d;

        double tile_max = -INFINITY;
        for (int j = 0; j < k_rows; j++)
        {
            tile_max = fmax(tile_max, s[j]);
        }

        // rescale what was accumulated so far to the new maximum
        double new_max = fmax(work->max[i], tile_max);
        double alpha = work->sum[i] == 0.0 ? 0.0 : exp(work->max[i] - new_max);
        work->sum[i] *= alpha;
        for (int k = 0; k < d; k++)
        {
            acc[k] *= alpha;
        }

        for (int j = 0; j < k_rows; j++)
        {
            double w = exp(s[j] - new_max);
            work->sum[i] += w;
            for (int k = 0; k < d; k++)
            {
                acc[k] += w * V[(size_t)j * d + k];
            }
        }
        work->max[i] = new_max;
    }
}


// SIMD kernel: computes the same scores as compute_scores.
//   - the main loop takes 4 key rows at once: each element of the query row is
//     loaded once and used 4 times, and the 4 dot products run in one vectorized
//     pass over d ("omp simd reduction")
//   - a tail loop handles the last k_rows % 4 key rows one at a time
static void compute_scores_simd(int d, const double *restrict Q,
                                const double *restrict K, int q_rows, int k_rows,
                                int Bk, double scale, double *restrict scores)
{
    for (int i = 0; i < q_rows; i++)
    {
        const double *restrict q = Q + (size_t)i * d;
        double *restrict s = scores + (size_t)i * Bk;
        int j = 0;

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

        // leftover key rows when k_rows is not a multiple of 4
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


// SIMD kernel: same result as update_softmax, with vectorized loops.
// For every query row:
//   1. tile max with a vectorized max reduction
//   2. rescale sum and accum only if an earlier tile exists and the max went up
//   3. replace the scores with the weights exp(s - new_max) in place and add them to sum
//   4. add the weighted value rows to accum, 4 rows per pass over d (one load and
//      store of accum per 4 rows), then the remaining rows one at a time
static void update_softmax_simd(int d, const double *restrict V, int q_rows,
                                int k_rows, int Bk, Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        double *restrict s = work->scores + (size_t)i * Bk;
        double *restrict acc = work->accum + (size_t)i * d;

        double tile_max = -INFINITY;
        #pragma omp simd reduction(max:tile_max)
        for (int j = 0; j < k_rows; j++)
        {
            tile_max = s[j] > tile_max ? s[j] : tile_max;
        }

        // rescale only if earlier tiles exist and the maximum went up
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

        double tile_sum = 0.0;
        for (int j = 0; j < k_rows; j++)
        {
            s[j] = exp(s[j] - new_max);
            tile_sum += s[j];
        }
        work->sum[i] += tile_sum;
        work->max[i] = new_max;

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


// Compute attention of one query tile over key/value tiles kt_begin .. kt_end - 1.
//   1. reset the workspace
//   2. for each key/value tile: compute the scores, then update the online softmax
//      (simd selects the vectorized or the scalar kernels; the last tile can be
//      shorter than Bk)
// The result is left unnormalized in work (max, sum, accum). The caller either
// writes it to O or merges it with other chunks.
static void process_query_tile(int N, int d, const double *Q, const double *K,
                               const double *V, int q_start, int q_rows,
                               int kt_begin, int kt_end, int Bk, bool simd,
                               Workspace *work)
{
    double scale = 1.0 / sqrt((double)d);
    const double *q = Q + (size_t)q_start * d;

    reset_workspace(work, q_rows, d);

    for (int kt = kt_begin; kt < kt_end; kt++)
    {
        int k_start = kt * Bk;
        int k_rows = smaller(Bk, N - k_start);
        const double *k = K + (size_t)k_start * d;
        const double *v = V + (size_t)k_start * d;

        if (simd)
        {
            compute_scores_simd(d, q, k, q_rows, k_rows, Bk, scale, work->scores);
            update_softmax_simd(d, v, q_rows, k_rows, Bk, work);
        }
        else
        {
            compute_scores(d, q, k, q_rows, k_rows, Bk, scale, work->scores);
            update_softmax(d, v, q_rows, k_rows, Bk, work);
        }
    }
}


////////////////////////////////////////////////////////////////////////////////
// PARALLEL DRIVERS
////////////////////////////////////////////////////////////////////////////////

// Variants simple (simd = false) and simd (simd = true).
//   - the query tiles are divided among the threads with "omp parallel for"
//   - each iteration declares its workspace on the stack of the thread running it,
//     so threads never share scratch memory
//   - a thread runs its query tile over all key/value tiles, then writes the
//     finished rows to O; threads write different rows, so no locking is needed
void flashattention(int N, int d, double Q[N][d], double K[N][d],
                    double V[N][d], double O[N][d], int Bq, int Bk, bool simd)
{
    int n_ktiles = (N + Bk - 1) / Bk;

    #pragma omp parallel for
    for (int q_start = 0; q_start < N; q_start += Bq)
    {
        int q_rows = smaller(Bq, N - q_start);
        double scores_buf[Bq][Bk];
        double max_buf[Bq];
        double sum_buf[Bq];
        double accum_buf[Bq][d];
        Workspace work = {(double *)scores_buf, max_buf, sum_buf, (double *)accum_buf};

        process_query_tile(N, d, &Q[0][0], &K[0][0], &V[0][0], q_start, q_rows,
                           0, n_ktiles, Bk, simd, &work);
        write_output(N, d, O, q_start, q_rows, &work);
    }
}


// Number of key/value chunks per query tile for splitkv.
//   - requested > 0: use it
//   - requested <= 0: ceil(4 * threads / n_qtiles), about 4 tasks per thread so
//     that threads finishing early can pick up more work
// The result is clamped to [1, n_ktiles], so every chunk has at least one tile.
static int resolve_splits(int n_qtiles, int n_ktiles, int threads, int requested)
{
    int splits = requested > 0 ? requested : (4 * threads + n_qtiles - 1) / n_qtiles;
    if (splits < 1) splits = 1;
    if (splits > n_ktiles) splits = n_ktiles;
    return splits;
}


// Variant splitkv: parallel over query tiles and over chunks of key/value tiles.
//   1. choose the number of chunks S; with S == 1 run the simd variant instead
//   2. allocate a partial max m_s, sum l_s and accum a_s for every
//      (query tile, chunk) task
//   3. pass 1 ("omp parallel for collapse(2)"): each task runs process_query_tile
//      on its own range of key/value tiles and leaves the result in its own slot
//   4. pass 2 ("omp parallel for" over rows): merge the S partial results of a row
//          M = max_s m_s,  L = sum_s l_s * exp(m_s - M),  O = sum_s a_s * exp(m_s - M) / L
//   5. free the partial buffers
void flashattention_splitkv(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d], int Bq, int Bk,
                            int splits)
{
    int n_qtiles = (N + Bq - 1) / Bq;
    int n_ktiles = (N + Bk - 1) / Bk;

    splits = resolve_splits(n_qtiles, n_ktiles, omp_get_max_threads(), splits);
    if (splits == 1)
    {
        flashattention(N, d, Q, K, V, O, Bq, Bk, true);
        return;
    }

    size_t n_tasks = (size_t)n_qtiles * splits;
    double *part_max = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_sum = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_acc = checked_malloc(n_tasks * Bq * d * sizeof(double));

    // pass 1: partial attention of every (query tile, chunk) pair
    #pragma omp parallel for collapse(2)
    for (int qt = 0; qt < n_qtiles; qt++)
    {
        for (int sp = 0; sp < splits; sp++)
        {
            size_t task = (size_t)qt * splits + sp;
            int q_start = qt * Bq;
            int q_rows = smaller(Bq, N - q_start);
            // split the key/value tiles evenly; no chunk is empty since splits <= n_ktiles
            int kt_begin = (int)((long long)sp * n_ktiles / splits);
            int kt_end = (int)((long long)(sp + 1) * n_ktiles / splits);

            double scores_buf[Bq][Bk];
            Workspace work = {(double *)scores_buf, part_max + task * Bq,
                              part_sum + task * Bq, part_acc + task * Bq * d};

            process_query_tile(N, d, &Q[0][0], &K[0][0], &V[0][0], q_start, q_rows,
                               kt_begin, kt_end, Bk, true, &work);
        }
    }

    // pass 2: merge the chunks of each row
    #pragma omp parallel for
    for (int row = 0; row < N; row++)
    {
        size_t first = (size_t)(row / Bq) * splits;
        int i = row % Bq;
        double *restrict out = O[row];

        double M = -INFINITY;
        for (int sp = 0; sp < splits; sp++)
        {
            M = fmax(M, part_max[(first + sp) * Bq + i]);
        }

        double L = 0.0;
        for (int k = 0; k < d; k++)
        {
            out[k] = 0.0;
        }
        for (int sp = 0; sp < splits; sp++)
        {
            size_t task = first + sp;
            double c = exp(part_max[task * Bq + i] - M);
            const double *restrict a = part_acc + (task * Bq + i) * d;
            L += c * part_sum[task * Bq + i];

            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                out[k] += c * a[k];
            }
        }

        double inv_L = 1.0 / L;
        #pragma omp simd
        for (int k = 0; k < d; k++)
        {
            out[k] *= inv_L;
        }
    }

    free(part_max);
    free(part_sum);
    free(part_acc);
}


// Reference attention for --check: one thread, no tiling.
// For each query row i:
//   1. P[j] = scale * dot(Q[i], K[j]) for all N key rows, and the row max m
//   2. P[j] = exp(P[j] - m), summed into the denominator
//   3. O[i][k] = sum_j P[j] * V[j][k] / denominator
// Only one row of scores (N doubles) is kept at a time.
static void naive_attention(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d])
{
    double scale = 1.0 / sqrt((double)d);
    double *P = checked_malloc((size_t)N * sizeof(double));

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
            m = fmax(m, P[j]);
        }

        double denominator = 0.0;
        for (int j = 0; j < N; j++)
        {
            P[j] = exp(P[j] - m);
            denominator += P[j];
        }

        for (int k = 0; k < d; k++)
        {
            double o = 0.0;
            for (int j = 0; j < N; j++)
            {
                o += P[j] * V[j][k];
            }
            O[i][k] = o / denominator;
        }
    }

    free(P);
}


// Print the usage text with all options and their defaults to stderr.
static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [N] [d] [options]\n"
        "  --bq Bq       query tile size (default %d)\n"
        "  --bk Bk       key/value tile size (default %d)\n"
        "  --variant V   simple | simd | splitkv (default simd)\n"
        "  --threads T   number of OpenMP threads (default: OMP_NUM_THREADS)\n"
        "  --splits S    key/value splits for splitkv (default: automatic)\n"
        "  --repeat R    run the kernel R times, report best and mean (default 1)\n"
        "  --check       compare with naive attention\n"
        "  --quiet       do not print the matrices\n",
        prog, DEFAULT_BQ, DEFAULT_BK);
}


// Run the selected variant once: splitkv calls flashattention_splitkv,
// simple and simd call flashattention with the scalar or the vectorized kernels.
static void run_kernel(Variant variant, int N, int d, double Q[N][d], double K[N][d],
                       double V[N][d], double O[N][d], int Bq, int Bk, int splits)
{
    if (variant == VARIANT_SPLITKV)
        flashattention_splitkv(N, d, Q, K, V, O, Bq, Bk, splits);
    else
        flashattention(N, d, Q, K, V, O, Bq, Bk, variant == VARIANT_SIMD);
}


// Program entry.
//   1. read N and d, then the options; on bad input print the usage and return 1
//   2. set the thread count, allocate Q, K, V and O, fill Q, K, V from rand()
//      with seed 42 (same values as the other implementations)
//   3. print Q, K and V unless --quiet
//   4. start the OpenMP threads, then time the kernel `repeat` times (best and mean)
//   5. print the result line, and O unless --quiet
//   6. with --check, compare O with naive_attention; return 2 if the largest
//      error is above CHECK_TOLERANCE
int main(int argc, char *argv[])
{
    int N = DEFAULT_N, d = DEFAULT_D, Bq = DEFAULT_BQ, Bk = DEFAULT_BK;
    int threads = 0, splits = 0, repeats = 1;
    bool verbose = true, check = false;
    Variant variant = VARIANT_SIMD;

    // N and d come first, the options follow in any order
    int argi = 1;
    if (argi < argc && argv[argi][0] != '-') N = atoi(argv[argi++]);
    if (argi < argc && argv[argi][0] != '-') d = atoi(argv[argi++]);

    for (; argi < argc; argi++)
    {
        const char *a = argv[argi];
        bool has_value = argi + 1 < argc;

        if (strcmp(a, "--bq") == 0 && has_value) Bq = atoi(argv[++argi]);
        else if (strcmp(a, "--bk") == 0 && has_value) Bk = atoi(argv[++argi]);
        else if (strcmp(a, "--threads") == 0 && has_value) threads = atoi(argv[++argi]);
        else if (strcmp(a, "--splits") == 0 && has_value) splits = atoi(argv[++argi]);
        else if (strcmp(a, "--repeat") == 0 && has_value) repeats = atoi(argv[++argi]);
        else if (strcmp(a, "--quiet") == 0) verbose = false;
        else if (strcmp(a, "--check") == 0) check = true;
        else if (strcmp(a, "--variant") == 0 && has_value)
        {
            const char *v = argv[++argi];
            if (strcmp(v, "simple") == 0) variant = VARIANT_SIMPLE;
            else if (strcmp(v, "simd") == 0) variant = VARIANT_SIMD;
            else if (strcmp(v, "splitkv") == 0) variant = VARIANT_SPLITKV;
            else
            {
                fprintf(stderr, "Error: unknown variant '%s'\n", v);
                usage(argv[0]);
                return 1;
            }
        }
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
    if (threads > 0) omp_set_num_threads(threads);

    size_t matrix_bytes = sizeof(double[N][d]);
    double (*Q)[d] = checked_malloc(matrix_bytes);
    double (*K)[d] = checked_malloc(matrix_bytes);
    double (*V)[d] = checked_malloc(matrix_bytes);
    double (*O)[d] = checked_malloc(matrix_bytes);

    // same random values as the other implementations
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

    // create the OpenMP threads before timing so thread startup is not measured
    #pragma omp parallel
    {
    }

    double best_ms = INFINITY, total_ms = 0.0;
    for (int r = 0; r < repeats; r++)
    {
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        run_kernel(variant, N, d, Q, K, V, O, Bq, Bk, splits);
        clock_gettime(CLOCK_MONOTONIC, &end);

        double ms = elapsed_ms(start, end);
        total_ms += ms;
        best_ms = fmin(best_ms, ms);
    }

    int splits_used = 1;
    if (variant == VARIANT_SPLITKV)
    {
        splits_used = resolve_splits((N + Bq - 1) / Bq, (N + Bk - 1) / Bk,
                                     omp_get_max_threads(), splits);
    }
    printf("variant=%s threads=%d splits=%d N=%d d=%d Bq=%d Bk=%d "
           "repeat=%d kernel_ms=%.3f mean_ms=%.3f\n",
           VARIANT_NAMES[variant], omp_get_max_threads(), splits_used, N, d, Bq, Bk,
           repeats, best_ms, total_ms / repeats);

    if (verbose)
    {
        print_matrix("O", N, d, O);
    }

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
                // a NaN in the output counts as a failure
                max_err = isnan(err) ? INFINITY : fmax(max_err, err);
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
