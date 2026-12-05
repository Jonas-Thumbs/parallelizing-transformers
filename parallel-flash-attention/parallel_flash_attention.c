// Parallel FlashAttention in C with OpenMP.
//
// Choose how to divide the work with --variant.
// simple: give each thread a group of query rows.
// simd: divide the work the same way and do several calculations at once.
// splitkv: also divide the key and value rows, then combine the results.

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

// Scratch space for one group of query rows.
typedef struct
{
    double *scores; // Bq x Bk attention scores
    double *max;    // running maximum of each query row
    double *sum;    // running softmax denominator of each query row
    double *accum;  // Bq x d weighted sums of value rows
} Workspace;


// The last tile may have fewer rows than the requested tile size.
static int smaller(int a, int b)
{
    return a < b ? a : b;
}


// Convert the elapsed time to milliseconds, keeping fractional milliseconds.
static double elapsed_ms(struct timespec start, struct timespec end)
{
    return (end.tv_sec - start.tv_sec) * 1000.0 +
           (end.tv_nsec - start.tv_nsec) / 1000000.0;
}


// Stop with an error if there is no room for the requested allocation.
static void *checked_malloc(size_t bytes)
{
    // Ask for enough memory to hold the requested data.
    void *p = malloc(bytes);
    if (p == NULL)
    {
        fprintf(stderr, "Error: out of memory (%zu bytes)\n", bytes);
        exit(1);
    }
    return p;
}


// Print the matrix name, then one line per row.
static void print_matrix(const char *name, int N, int d, double M[N][d])
{
    // Print the label above the numbers so each matrix is easy to identify.
    printf("%s:\n", name);
    // Visit each row in order and print its columns from left to right.
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < d; j++)
        {
            // Put a space between numbers so they are easy to read.
            printf("%f ", M[i][j]);
        }
        // Start a new line once every column in this row has been printed.
        printf("\n");
    }
    // Leave a blank line before the next matrix or message.
    printf("\n");
}


// Start with an empty total and a score lower than any real score.
// Each query row keeps its own totals.
static void reset_workspace(Workspace *work, int rows, int d)
{
    for (int i = 0; i < rows; i++)
    {
        // Nothing has been seen or added for this row yet.
        work->max[i] = -INFINITY;
        work->sum[i] = 0.0;
        for (int k = 0; k < d; k++)
        {
            work->accum[(size_t)i * d + k] = 0.0;
        }
    }
}


// Divide each row by its total weight to get the final weighted average.
static void write_output(int N, int d, double O[N][d], int q_start,
                         int q_rows, const Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        // Divide once, then multiply each column by that same factor.
        double inv_sum = 1.0 / work->sum[i];
        // Find this row in the temporary buffer and in the full output matrix.
        const double *restrict acc = work->accum + (size_t)i * d;
        double *restrict out = O[q_start + i];

        #pragma omp simd
        for (int k = 0; k < d; k++)
        {
            out[k] = acc[k] * inv_sum;
        }
    }
}


// Tile calculations. Q, K and V start at the first row of their current tile.

// Compare every query row with every key row in this tile.
// Bk is the space reserved per score row, even in a shorter final tile.
static void compute_scores(int d, const double *Q, const double *K, int q_rows,
                           int k_rows, int Bk, double scale, double *scores)
{
    for (int i = 0; i < q_rows; i++)
    {
        for (int j = 0; j < k_rows; j++)
        {
            // Multiply matching entries and add them into one score.
            double s = 0.0;
            for (int k = 0; k < d; k++)
            {
                s += Q[(size_t)i * d + k] * K[(size_t)j * d + k];
            }
            scores[(size_t)i * Bk + j] = s * scale;
        }
    }
}


// Add this tile's weighted values to the running totals.
// Use the largest score seen so far to keep the exponentials small.
// If that largest score changes, adjust the earlier totals to match.
static void update_softmax(int d, const double *V, int q_rows, int k_rows,
                           int Bk, Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        // Each score row reserves Bk slots. Skip i rows to reach this query's scores.
        double *s = work->scores + (size_t)i * Bk;
        // Each running result has d columns. Find the one for this query row.
        double *acc = work->accum + (size_t)i * d;

        // Start below any real score so the first score can become the largest.
        double tile_max = -INFINITY;
        for (int j = 0; j < k_rows; j++)
        {
            // Keep the larger score each time. Only the k_rows filled slots are checked.
            tile_max = fmax(tile_max, s[j]);
        }

        // Put earlier weights on the same scale as the weights from this tile.
        double new_max = fmax(work->max[i], tile_max);
        double alpha = work->sum[i] == 0.0 ? 0.0 : exp(work->max[i] - new_max);
        work->sum[i] *= alpha;
        for (int k = 0; k < d; k++)
        {
            acc[k] *= alpha;
        }

        for (int j = 0; j < k_rows; j++)
        {
            // A higher score gives this value row more influence on the result.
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


// Compute scores for four key rows together so they can reuse the same query row.
// Handle any rows left over one at a time.
static void compute_scores_simd(int d, const double *restrict Q,
                                const double *restrict K, int q_rows, int k_rows,
                                int Bk, double scale, double *restrict scores)
{
    for (int i = 0; i < q_rows; i++)
    {
        // Skip i rows of d entries to find the current query row.
        const double *restrict q = Q + (size_t)i * d;
        // Each query has Bk slots reserved for its scores.
        double *restrict s = scores + (size_t)i * Bk;
        // Keep the key index so the next loop can pick up any leftover rows.
        int j = 0;

        for (; j + 4 <= k_rows; j += 4)
        {
            // Find the start of each of the four key rows in this group.
            const double *restrict k0 = K + (size_t)(j + 0) * d;
            const double *restrict k1 = K + (size_t)(j + 1) * d;
            const double *restrict k2 = K + (size_t)(j + 2) * d;
            const double *restrict k3 = K + (size_t)(j + 3) * d;
            // Start a separate score for each key row. All four use the same query.
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;

            // Keep a separate running score for each of the four keys.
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

        // Finish the key rows that did not fit into a group of four.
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


// Turn scores into weights in place and add them to each row's total.
// Add weighted values four rows at a time, then handle any leftover rows.
static void update_softmax_simd(int d, const double *restrict V, int q_rows,
                                int k_rows, int Bk, Workspace *work)
{
    for (int i = 0; i < q_rows; i++)
    {
        double *restrict s = work->scores + (size_t)i * Bk;
        // This row holds the running weighted sum for the current query.
        double *restrict acc = work->accum + (size_t)i * d;

        double tile_max = -INFINITY;
        // Find the largest score in this tile before turning scores into weights.
        #pragma omp simd reduction(max:tile_max)
        for (int j = 0; j < k_rows; j++)
        {
            tile_max = s[j] > tile_max ? s[j] : tile_max;
        }

        // Adjust earlier weights only when there are earlier weights and the top score rises.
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

        // Reuse the score buffer to store the weights for this tile.
        double tile_sum = 0.0;
        for (int j = 0; j < k_rows; j++)
        {
            s[j] = exp(s[j] - new_max);
            tile_sum += s[j];
        }
        work->sum[i] += tile_sum;
        work->max[i] = new_max;

        // Take four value rows at a time. Keep j so the next loop knows where to resume.
        int j = 0;
        for (; j + 4 <= k_rows; j += 4)
        {
            // Each row has d entries, so multiplying its row number by d finds its start.
            const double *restrict v0 = V + (size_t)(j + 0) * d;
            const double *restrict v1 = V + (size_t)(j + 1) * d;
            const double *restrict v2 = V + (size_t)(j + 2) * d;
            const double *restrict v3 = V + (size_t)(j + 3) * d;
            // Each value row contributes according to the weight at the same index.
            double w0 = s[j], w1 = s[j + 1], w2 = s[j + 2], w3 = s[j + 3];

            // Add all four rows to one output column at a time. Columns can run in parallel.
            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                acc[k] += w0 * v0[k] + w1 * v1[k] + w2 * v2[k] + w3 * v3[k];
            }
        }
        // Add any remaining value rows one at a time.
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


// Work through the assigned key and value tiles for this group of queries.
// Leave the totals in the workspace so the caller can finish or combine them.
static void process_query_tile(int N, int d, const double *Q, const double *K,
                               const double *V, int q_start, int q_rows,
                               int kt_begin, int kt_end, int Bk, bool simd,
                               Workspace *work)
{
    // Scale the scores so they do not grow too large as rows get wider.
    double scale = 1.0 / sqrt((double)d);
    const double *q = Q + (size_t)q_start * d;

    reset_workspace(work, q_rows, d);

    for (int kt = kt_begin; kt < kt_end; kt++)
    {
        // The final tile may end before it reaches the full tile size.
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


// Divide the tiles among the worker threads.

// Give each thread a group of query rows and its own scratch space.
// Each thread reads all keys and values and writes only its assigned output rows.
void flashattention(int N, int d, double Q[N][d], double K[N][d],
                    double V[N][d], double O[N][d], int Bq, int Bk, bool simd)
{
    int n_ktiles = (N + Bk - 1) / Bk;

    #pragma omp parallel for schedule(runtime)
    for (int q_start = 0; q_start < N; q_start += Bq)
    {
        // These buffers belong to this group of queries and are private to its worker.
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


// Use the requested split count when it is positive. Otherwise, aim for about
// four tasks per thread. Keep at least one tile in every split.
static int resolve_splits(int n_qtiles, int n_ktiles, int threads, int requested)
{
    int splits = requested > 0 ? requested : (4 * threads + n_qtiles - 1) / n_qtiles;
    if (splits < 1) splits = 1;
    if (splits > n_ktiles) splits = n_ktiles;
    return splits;
}


// Give threads separate slices of keys and values for the same query group.
// Save each slice's result, then combine the slices for every output row.
void flashattention_splitkv(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d], int Bq, int Bk,
                            int splits)
{
    int n_qtiles = (N + Bq - 1) / Bq;
    int n_ktiles = (N + Bk - 1) / Bk;

    splits = resolve_splits(n_qtiles, n_ktiles, omp_get_max_threads(), splits);
    // With one slice, each query group can write its result directly.
    if (splits == 1)
    {
        flashattention(N, d, Q, K, V, O, Bq, Bk, true);
        return;
    }

    // Each pair of a query group and a key/value slice gets its own result slot.
    size_t n_tasks = (size_t)n_qtiles * splits;
    double *part_max = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_sum = checked_malloc(n_tasks * Bq * sizeof(double));
    double *part_acc = checked_malloc(n_tasks * Bq * d * sizeof(double));

    // First, calculate the partial result for each query group and key/value slice.
    #pragma omp parallel for collapse(2)
    for (int qt = 0; qt < n_qtiles; qt++)
    {
        for (int sp = 0; sp < splits; sp++)
        {
            size_t task = (size_t)qt * splits + sp;
            int q_start = qt * Bq;
            int q_rows = smaller(Bq, N - q_start);

            // Divide the tiles as evenly as possible, with at least one tile per slice.
            int kt_begin = (int)((long long)sp * n_ktiles / splits);
            int kt_end = (int)((long long)(sp + 1) * n_ktiles / splits);

            double scores_buf[Bq][Bk];

            // Point this worker at its own scores and its reserved result slot.
            Workspace work = {(double *)scores_buf, part_max + task * Bq,
                              part_sum + task * Bq, part_acc + task * Bq * d};

            process_query_tile(N, d, &Q[0][0], &K[0][0], &V[0][0], q_start, q_rows,
                               kt_begin, kt_end, Bk, true, &work);
        }
    }

    // Once all partial results are ready, combine them one output row at a time.
    #pragma omp parallel for
    for (int row = 0; row < N; row++)
    {
        // Find the first slot for this query group and the row within that slot.
        size_t first = (size_t)(row / Bq) * splits;
        int i = row % Bq;
        double *restrict out = O[row];

        // Find one top score to use for all slices of this row.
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

            // Put this slice's weights and values on the shared scale before adding them.
            double c = exp(part_max[task * Bq + i] - M);
            const double *restrict a = part_acc + (task * Bq + i) * d;
            L += c * part_sum[task * Bq + i];

            #pragma omp simd
            for (int k = 0; k < d; k++)
            {
                out[k] += c * a[k];
            }
        }

        // Divide the combined values by the combined weight to finish the row.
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


// Check the parallel result with a direct calculation, one query row at a time.
// Keep only the scores for the current row to save memory.
static void naive_attention(int N, int d, double Q[N][d], double K[N][d],
                            double V[N][d], double O[N][d])
{
    double scale = 1.0 / sqrt((double)d);

    // Reserve one score per key. Reuse the same space for every query row.
    double *P = checked_malloc((size_t)N * sizeof(double));

    for (int i = 0; i < N; i++)
    {
        // Compare this query with every key and remember the largest score.
        double m = -INFINITY;
        for (int j = 0; j < N; j++)
        {
            // Start a fresh score for query row i and key row j.
            double s = 0.0;
            for (int k = 0; k < d; k++)
            {
                // Multiply the entries in the same column and add to the score.
                s += Q[i][k] * K[j][k];
            }

            // Scale and save this score so it can be turned into a weight later.
            P[j] = s * scale;

            // Keep the largest score so we can subtract it before taking exponentials.
            m = fmax(m, P[j]);
        }

        // Replace the scores with weights and add up the weights for this row.
        double denominator = 0.0;
        for (int j = 0; j < N; j++)
        {
            P[j] = exp(P[j] - m);
            denominator += P[j];
        }

        for (int k = 0; k < d; k++)
        {
            // Add the weighted values for this output column.
            // Start with zero before adding any values for this column.
            double o = 0.0;

            for (int j = 0; j < N; j++)
            {
                // Use the weight for row j to decide how much its value contributes.
                o += P[j] * V[j][k];
            }
            // Divide by the total weight and save the average in row i, column k.
            O[i][k] = o / denominator;
        }
    }

    free(P);
}


// Show the supported options and their defaults.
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
        "  --seed SEED   random seed for Q, K and V (default %u)\n"
        "  --quiet       do not print the matrices\n",
        prog, DEFAULT_BQ, DEFAULT_BK, (unsigned int)SEED);
}


// Run the requested attention variant once.
static void run_kernel(Variant variant, int N, int d, double Q[N][d], double K[N][d],
                       double V[N][d], double O[N][d], int Bq, int Bk, int splits)
{
    if (variant == VARIANT_SPLITKV)
        flashattention_splitkv(N, d, Q, K, V, O, Bq, Bk, splits);
    else
        flashattention(N, d, Q, K, V, O, Bq, Bk, variant == VARIANT_SIMD);
}


int main(int argc, char *argv[])
{
    int N = DEFAULT_N;
    int d = DEFAULT_D;
    int Bq = DEFAULT_BQ;
    int Bk = DEFAULT_BK;
    int threads = 0;
    int splits = 0;
    int repeats = 1;
    unsigned int seed = SEED;
    bool verbose = true;
    bool check = false;
    Variant variant = VARIANT_SIMD;

    // Read the optional dimensions before looking for named options.
    // argv[0] is the program name, so the first user argument is at index 1.
    int first_option = 1;

    if (first_option < argc && argv[first_option][0] != '-')
    {
        // Read the row count and advance to the next argument.
        N = atoi(argv[first_option++]);
    }
    if (first_option < argc && argv[first_option][0] != '-')
    {
        // Read the column count if the next argument is also a dimension.
        d = atoi(argv[first_option++]);
    }

    // The remaining arguments start where the optional dimensions ended.
    for (int i = first_option; i < argc; i++)
    {
        // Read the current option name, such as --seed or --quiet.
        const char *option = argv[i];

        // An option that takes a value needs another argument after it.
        bool has_value = i + 1 < argc;

        if (strcmp(option, "--bq") == 0 && has_value)
        {
            // Move to the next argument and use it as the number of query rows per tile.
            Bq = atoi(argv[++i]);
        }
        else if (strcmp(option, "--bk") == 0 && has_value)
        {
            // Set the number of key and value rows per tile.
            Bk = atoi(argv[++i]);
        }
        else if (strcmp(option, "--threads") == 0 && has_value)
        {
            // Read the requested number of worker threads.
            threads = atoi(argv[++i]);
        }
        else if (strcmp(option, "--splits") == 0 && has_value)
        {
            // Read how many pieces splitkv should divide the key and value tiles into.
            splits = atoi(argv[++i]);
        }
        else if (strcmp(option, "--repeat") == 0 && has_value)
        {
            // Read how many times to run the calculation for timing.
            repeats = atoi(argv[++i]);
        }
        else if (strcmp(option, "--seed") == 0)
        {
            // Use this number to make the random input matrices repeatable.
            // Read the seed as digits and check that it fits in an unsigned int.
            const char *value = ++i < argc ? argv[i] : "";
            char *end;
            unsigned long long parsed = strtoull(value, &end, 10);
            if (value[0] < '0' || value[0] > '9' || *end || parsed > (unsigned int)-1)
            {
                fprintf(stderr, "Error: --seed requires an unsigned integer.\n");
                return 1;
            }
            seed = (unsigned int)parsed;
        }
        else if (strcmp(option, "--quiet") == 0)
        {
            // Hide the matrices but still print the benchmark summary.
            verbose = false;
        }
        else if (strcmp(option, "--check") == 0)
        {
            // Compare the output with the reference calculation after timing.
            check = true;
        }
        else if (strcmp(option, "--variant") == 0 && has_value)
        {
            // Read the variant name from the next argument.
            const char *name = argv[++i];
            if (strcmp(name, "simple") == 0)
            {
                // Divide query rows among workers and use the basic calculation.
                variant = VARIANT_SIMPLE;
            }
            else if (strcmp(name, "simd") == 0)
            {
                // Divide the query rows the same way and process several entries together.
                variant = VARIANT_SIMD;
            }
            else if (strcmp(name, "splitkv") == 0)
            {
                // Also split up the key and value rows, then combine the results.
                variant = VARIANT_SPLITKV;
            }
            else
            {
                // The option was recognized, but the variant name was invalid.
                fprintf(stderr, "Error: unknown variant '%s'\n", name);
                usage(argv[0]);
                return 1;
            }
        }
        else
        {
            // Show the usage message for an unknown option or a missing value.
            fprintf(stderr, "Error: unknown or incomplete argument '%s'\n", option);
            usage(argv[0]);
            return 1;
        }
    }

    // Sizes and the number of benchmark runs must be positive.
    if (N <= 0 || d <= 0 || Bq <= 0 || Bk <= 0 || repeats <= 0)
    {
        fprintf(stderr, "Error: N, d, Bq, Bk and repeat must be positive.\n");
        return 1;
    }
    // Keep the thread count chosen by OpenMP unless the user gives a positive count.
    if (threads > 0)
    {
        omp_set_num_threads(threads);
    }

    // use static scheduling by default if none is specified
    if (getenv("OMP_SCHEDULE") == NULL)
    {
        omp_set_schedule(omp_sched_static, 0);
    }

    // The three inputs and the output all have N rows and d columns.
    size_t matrix_bytes = sizeof(double[N][d]);
    double (*Q)[d] = checked_malloc(matrix_bytes);
    double (*K)[d] = checked_malloc(matrix_bytes);
    double (*V)[d] = checked_malloc(matrix_bytes);
    double (*O)[d] = checked_malloc(matrix_bytes);

    // Start from the same random values whenever the seed is repeated.
    srand(seed);

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < d; j++)
        {
            // Divide by the largest possible random number to get a value from 0 to 1.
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

    // Start the worker threads before measuring the attention calculation.
    #pragma omp parallel
    {
    }

    // Keep both the fastest run and the total time for the average.
    double best_ms = INFINITY;
    double total_ms = 0.0;

    for (int r = 0; r < repeats; r++)
    {
        // Read the clock just before and just after the attention calculation.
        struct timespec start, end;
        clock_gettime(CLOCK_MONOTONIC, &start);
        run_kernel(variant, N, d, Q, K, V, O, Bq, Bk, splits);
        clock_gettime(CLOCK_MONOTONIC, &end);

        double ms = elapsed_ms(start, end);
        total_ms += ms;
        best_ms = fmin(best_ms, ms);
    }

    // Report the number of slices actually used by the selected variant.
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

    // Compare with the direct calculation when --check is set.
    int status = 0;

    if (check)
    {
        // Store the reference result separately so we can compare the two outputs.
        double (*R)[d] = checked_malloc(matrix_bytes);
        naive_attention(N, d, Q, K, V, R);

        // Check each cell and keep the largest difference.
        double max_err = 0.0;
        
        for (int i = 0; i < N; i++)
        {
            for (int k = 0; k < d; k++)
            {
                double err = fabs(O[i][k] - R[i][k]);
                // Treat an undefined difference as a failed check.
                max_err = isnan(err) ? INFINITY : fmax(max_err, err);
            }
        }
        bool ok = max_err <= CHECK_TOLERANCE;
        printf("check: max_abs_err=%.3e %s\n", max_err, ok ? "PASSED" : "FAILED");
        status = ok ? 0 : 2;
        free(R);
    }

    // Release the input and output matrices before exiting.
    free(Q);
    free(K);
    free(V);
    free(O);
    return status;
}
