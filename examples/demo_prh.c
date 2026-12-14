/* examples/demo_prh.c — Minimal end-to-end C23 demonstration of PlatonicCore.
 *
 * Links against the freestanding zero-libc Lean 4.36.0 library `libplatonic_core.a`
 * (`nm -u` empty) and executes the certified 4-byte B8 subset O(8) aligning map on
 * an INT64_MIN/INT64_MAX 8D point cloud across K = 32 aligned views (N = 65,536).
 *
 * Machine-checked provenance:
 *   - Synthetic HoTT : PlatonicHoTT.rep_eq_of_equiv, PlatonicHoTT.transportProbe_ua_beta
 *   - Semantic bridge: PlatonicHoTT.Bridge.b8Equiv_transportProbe_beta
 *   - Analytic (R^n) : PlatonicAnalytic.gram_identifiability, PlatonicAnalytic.linearCKA_bounds
 */
#define _POSIX_C_SOURCE 200809L
#include "platonic_hott.h"
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint32_t sample_b8_pose(uint32_t shift, uint8_t sign_mask) {
  uint32_t p = 0;
  for (uint8_t i = 0; i < 8; ++i) p |= ((uint32_t)((i + shift) & 7u)) << (i * 3u);
  return p | ((uint32_t)sign_mask << 24u);
}

int main(void) {
  constexpr size_t N = 65536, K = 32;
  platonic_vec8_t *shape = calloc(N, sizeof(platonic_vec8_t));
  platonic_vec8_t *views = calloc(K * N, sizeof(platonic_vec8_t));
  int64_t *canon = calloc(N, sizeof(int64_t)), *brute = calloc(K * N, sizeof(int64_t));
  uint32_t poses[K];

  /* Seed point 0 with INT64_MIN/MAX edge cases; remaining points deterministically. */
  shape[0] = (platonic_vec8_t){{INT64_MIN, INT64_MAX, -1, 0, 1, INT64_MIN + 7, -42, INT64_MAX - 9}};
  for (size_t i = 1; i < N; ++i)
    for (int j = 0; j < 8; ++j) shape[i].v[j] = (int64_t)(i * 1315423911ull + (uint64_t)j * 2654435761ull);
  for (size_t k = 0; k < K; ++k) {
    poses[k] = sample_b8_pose((uint32_t)(k & 7u), (uint8_t)(k * 37u));
    if (platonic_hott_b8_valid_pose(poses[k]) != 1) return 1;
    platonic_hott_b8_materialize_view(poses[k], shape, N, views + k * N);
  }
  platonic_vec8_t w = {{INT64_MAX, INT64_MIN, 3, -5, INT64_MIN, 11, 13, -1}};

  uint64_t t0 = now_ns();
  for (size_t k = 0; k < K; ++k)
    platonic_hott_b8_transport_probe_batch(poses[k], w, views + k * N, N, brute + k * N);
  double ms_brute = (double)(now_ns() - t0) / 1e6;

  uint64_t t1 = now_ns();
  platonic_hott_b8_transport_probe_batch(platonic_hott_b8_id_pose(), w, shape, N, canon);
  double ms_shape = (double)(now_ns() - t1) / 1e6;

  for (size_t k = 0; k < K; ++k)
    for (size_t i = 0; i < N; ++i)
      if (brute[k * N + i] != canon[i]) return 2;

  printf("PlatonicHoTT C23 Demo (libplatonic_core.a, zero-libc, B8 subset O(8), N=%zu, K=%zu)\n", N, K);
  printf("  INT64_MIN/MAX point[0] score : %" PRId64 " (bit-exact across all %zu evaluations)\n", canon[0], K * N);
  printf("  Memory : %.2f MiB (brute-force) -> %.4f MiB (1 shape + %zu x 4B tags) [%.1fx]\n",
         (double)(K * N * sizeof(platonic_vec8_t)) / 1048576.0,
         (double)(N * sizeof(platonic_vec8_t) + K * sizeof(uint32_t)) / 1048576.0, K,
         (double)(K * N * sizeof(platonic_vec8_t)) / (double)(N * sizeof(platonic_vec8_t) + K * sizeof(uint32_t)));
  printf("  Compute: %.3f ms (all K views) -> %.3f ms (canonical-once) [%.1fx]\n", ms_brute, ms_shape, ms_brute / ms_shape);
  printf("  Proved : rep_eq_of_equiv | transportProbe_ua_beta | b8Equiv_transportProbe_beta | gram_identifiability\n");
  free(shape); free(views); free(canon); free(brute);
  return 0;
}
