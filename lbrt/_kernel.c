/* LittleBit kernel: multiply a +1/-1 matrix, stored 32 entries to a word, by float vectors.
 *
 *   Y[t][r] = sum_j sign(r, j) * X[t][j]     for t < n tokens, r < rows
 *   (bit 1 = -1, bit 0 = +1, lowest bit first, as in bits.py)
 *
 * No multiplications. For each token the inputs are cut into groups of 8. For a group we tabulate all 256
 * possible sign patterns once: table[b] = sum of the 8 inputs, each signed by one bit of b. Then every row
 * of the matrix needs just ONE table lookup and one add per 8 columns, instead of 8 sign flips and adds.
 * The tables cost 256 adds per 8 columns per token, shared by all rows, so the bigger the matrix the better.
 * A byte of a row is a group's pattern directly (assumes a little-endian CPU: x86, ARM, RISC-V all are).
 * Build: cc -O3 -shared -fPIC [-fopenmp] -o kernel.so _kernel.c
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void build_table(const float *x, int cols, int g, float *tab) {
    float v[8];
    for (int k = 0; k < 8; k++) v[k] = (8 * g + k < cols) ? x[8 * g + k] : 0.0f;   /* padding columns count as 0 */
    float s = 0.0f;
    for (int k = 0; k < 8; k++) s += v[k];
    tab[0] = s;
    for (int k = 0; k < 8; k++)
        for (int b = 0; b < (1 << k); b++) tab[b | (1 << k)] = tab[b] - 2.0f * v[k];
}

int lb_pm1_matmat(const uint32_t *packed, int rows, int cols, const float *X, int n, float *Y) {
    int words = (cols + 31) / 32;
    int groups = words * 4;
    float *T = (float *)malloc((size_t)groups * 256 * sizeof(float));
    if (!T) return 1;
    const uint8_t *bytes = (const uint8_t *)packed;
    for (int t = 0; t < n; t++) {
        const float *x = X + (long)t * cols;
        #pragma omp parallel for schedule(static)
        for (int g = 0; g < groups; g++) build_table(x, cols, g, T + (size_t)g * 256);
        float *y = Y + (long)t * rows;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; r++) {
            const uint8_t *row = bytes + (size_t)r * words * 4;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            for (int g = 0; g < groups; g += 4) {
                a0 += T[(size_t)(g + 0) * 256 + row[g + 0]];
                a1 += T[(size_t)(g + 1) * 256 + row[g + 1]];
                a2 += T[(size_t)(g + 2) * 256 + row[g + 2]];
                a3 += T[(size_t)(g + 3) * 256 + row[g + 3]];
            }
            y[r] = (a0 + a1) + (a2 + a3);
        }
    }
    free(T);
    return 0;
}

int lb_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}
