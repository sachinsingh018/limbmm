// limbmm: batched FP64-quality matrix multiply for GPUs with slow FP64. Integer math only. (working name)
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// For every b < batch:  C = alpha * A * B + beta * C,  with A of size M x K, B of size K x N, C of size M x N.
// Element (i,j) of matrix b sits at  X + b*xbs + i*xrs + j*xcs  (row, column and batch strides, counted in doubles).
// Any layout works: row-major has xcs = 1, column-major has xrs = 1, a transpose swaps the two.
// All pointers are GPU memory. C must not overlap itself, A or B (checked). beta = 0 means C is not read.
// Work is queued on `stream` (a cudaStream_t, 0 = default). Returns 0, or an error code explained by limbmm_error().
int limbmm_dgemm(int M, int N, int K, double alpha, const double* A, int64_t ars, int64_t acs, int64_t abs_,
                 const double* B, int64_t brs, int64_t bcs, int64_t bbs, double beta,
                 double* C, int64_t crs, int64_t ccs, int64_t cbs, int64_t batch, int device, void* stream);
const char* limbmm_error(void);
// Accuracy, for K <= 256, alpha = 1, beta = 0 and normal numbers, with u = 2^-53:
//   |error| <= (1+u) * K * u * max|row of A| * max|column of B| + u * |exact|
// The first part depends on the biggest values, not on the terms that are really added. Ordinary dgemm can be far better
// on badly scaled data: [1e20, 1] * [1e-20, 1] gives 0 here and 2 there.
// Testing only, for the calling thread: 0 = automatic, 1 = always the flexible kernel.
void limbmm_force(int mode);
#ifdef __cplusplus
}
#endif
