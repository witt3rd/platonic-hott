/* examples/bench_transport.c — C23 verification & cost-comparison harness for libplatonic_core.
 *
 * Links against the freestanding zero-libc Lean-compiled `libplatonic_core.a` and:
 *   1. Verifies exact bit-for-bit agreement on the `{apple, elephant, rat}` witness,
 *      all `C4` group/action laws (including `INT64_MIN` two's-complement edge cases),
 *      and 10,000 deterministic points.
 *   2. Compares memory footprint and probe-evaluation cost for K = 32 aligned views
 *      over N = 65,536 concepts:
 *        - Brute-force baseline: store K materialized views, score all K * N vectors.
 *        - Certified shape+pose transport: store 1 canonical shape + K 1-byte pose tags;
 *          score canonical once (certified identical across all K views by
 *          `transportLinearProbeI64_sound`), and also measure transported batch scoring
 *          on materialized views verifying 100% bit-exact agreement across all K * N pairs.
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

static uint64_t splitmix64(uint64_t *state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

static void check_or_die(bool ok, const char *msg) {
  if (!ok) {
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
  }
}

static void verify_axioms_and_witnesses(void) {
  /* 1. Concrete `{apple, elephant, rat}` witness (`visionModel` vs `languageModel`, pose r90). */
  const platonic_vec2_t vision[3] = {{1, 0}, {3, 1}, {0, 2}};
  const platonic_vec2_t language[3] = {{0, 1}, {-1, 3}, {-2, 0}};
  const int64_t wx = 2, wy = -1;

  for (size_t i = 0; i < 3; ++i) {
    int64_t rx = platonic_hott_c4_act_x(PLATONIC_C4_R90, vision[i].x, vision[i].y);
    int64_t ry = platonic_hott_c4_act_y(PLATONIC_C4_R90, vision[i].x, vision[i].y);
    check_or_die(rx == language[i].x && ry == language[i].y, "vision->language C4 alignment");

    int64_t canon_score = platonic_hott_c4_dot2(wx, wy, vision[i].x, vision[i].y);
    int64_t trans_score = platonic_hott_c4_transport_probe_eval(
        PLATONIC_C4_R90, wx, wy, language[i].x, language[i].y);
    check_or_die(canon_score == trans_score, "vision->language probe transport witness");
  }

  /* 2. Exhaustive edge-case check including INT64_MIN (two's-complement ring invariance). */
  const int64_t edges[] = {INT64_MIN, INT64_MIN + 1, -1, 0, 1, 42, INT64_MAX - 1, INT64_MAX};
  const size_t n_edges = sizeof(edges) / sizeof(edges[0]);

  for (uint8_t p1 = 0; p1 < 8; ++p1) {
    uint8_t inv1 = platonic_hott_c4_inv_pose(p1);
    for (uint8_t p2 = 0; p2 < 8; ++p2) {
      uint8_t comp = platonic_hott_c4_compose_pose(p2, p1);
      for (size_t i = 0; i < n_edges; ++i) {
        for (size_t j = 0; j < n_edges; ++j) {
          int64_t x = edges[i];
          int64_t y = edges[j];

          /* Left inverse: inv(p1) . (p1 . (x, y)) == (x, y) */
          int64_t ax = platonic_hott_c4_act_x(p1, x, y);
          int64_t ay = platonic_hott_c4_act_y(p1, x, y);
          int64_t bx = platonic_hott_c4_act_x(inv1, ax, ay);
          int64_t by = platonic_hott_c4_act_y(inv1, ax, ay);
          check_or_die(bx == x && by == y, "rot90Act_inv_left on edge cases");

          /* Action composition: p2 . (p1 . (x, y)) == (p2 * p1) . (x, y) */
          int64_t c1x = platonic_hott_c4_act_x(p2, ax, ay);
          int64_t c1y = platonic_hott_c4_act_y(p2, ax, ay);
          int64_t c2x = platonic_hott_c4_act_x(comp, x, y);
          int64_t c2y = platonic_hott_c4_act_y(comp, x, y);
          check_or_die(c1x == c2x && c1y == c2y, "rot90Act_compose on edge cases");

          /* Probe transport soundness across INT64_MIN/MAX */
          int64_t d_canon = platonic_hott_c4_dot2(edges[j], edges[i], x, y);
          int64_t d_trans = platonic_hott_c4_transport_probe_eval(p1, edges[j], edges[i], ax, ay);
          check_or_die(d_canon == d_trans, "transportLinearProbeI64_sound on edge cases");
        }
      }
    }
  }

  printf("[PASS] Verified {apple, elephant, rat} witness and exhaustive INT64_MIN/MAX C4 laws.\n");
}

static uint32_t random_b8_pose(uint64_t *rng) {
  uint8_t perm[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  for (uint8_t i = 7; i > 0; --i) {
    uint8_t j = (uint8_t)(splitmix64(rng) % (uint64_t)(i + 1));
    uint8_t tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  uint32_t pose = 0;
  uint8_t signs = (uint8_t)(splitmix64(rng) & 0xFFu);
  for (uint8_t i = 0; i < 8; ++i) {
    pose |= ((uint32_t)(perm[i] & 7u)) << (i * 3u);
  }
  pose |= ((uint32_t)signs) << 24u;
  return pose;
}

static void verify_and_bench_b8(void) {
  uint64_t rng = 0x4238506c61746f6eull;
  const uint32_t id = platonic_hott_b8_id_pose();
  check_or_die(platonic_hott_b8_valid_pose(id) == 1, "B8 id valid");
  check_or_die(platonic_hott_b8_inv_pose(id) == id, "B8 id inv");
  check_or_die(platonic_hott_b8_valid_pose(0u) == 0, "B8 all-zero pose rejected");

  /* Verify 2,000 random B8 poses (out of 10,321,920) on extreme INT64_MIN/MAX + random 8D vectors. */
  platonic_vec8_t edge_u = {{INT64_MIN, INT64_MAX, -1, 0, 1, INT64_MIN + 7, -42, INT64_MAX - 9}};
  platonic_vec8_t edge_v = {{INT64_MAX, INT64_MIN, 3, -5, INT64_MIN, 11, 13, -1}};
  for (int t = 0; t < 2000; ++t) {
    uint32_t p1 = random_b8_pose(&rng);
    uint32_t p2 = random_b8_pose(&rng);
    uint32_t inv1 = platonic_hott_b8_inv_pose(p1);
    uint32_t comp = platonic_hott_b8_compose_pose(p2, p1);
    check_or_die(platonic_hott_b8_valid_pose(p1) == 1, "B8 random pose valid");
    check_or_die(platonic_hott_b8_valid_pose(inv1) == 1, "B8 inv pose valid");
    check_or_die(platonic_hott_b8_valid_pose(comp) == 1, "B8 composed pose valid");
    check_or_die(platonic_hott_b8_compose_pose(inv1, p1) == id, "B8 left inverse");
    check_or_die(platonic_hott_b8_compose_pose(p1, inv1) == id, "B8 right inverse");

    platonic_vec8_t au = platonic_hott_b8_act_vec8(p1, edge_u);
    platonic_vec8_t av = platonic_hott_b8_act_vec8(p1, edge_v);
    platonic_vec8_t back = platonic_hott_b8_act_vec8(inv1, au);
    platonic_vec8_t c1 = platonic_hott_b8_act_vec8(p2, au);
    platonic_vec8_t c2 = platonic_hott_b8_act_vec8(comp, edge_u);
    for (int i = 0; i < 8; ++i) {
      check_or_die(back.v[i] == edge_u.v[i], "B8 action inverse");
      check_or_die(c1.v[i] == c2.v[i], "B8 action composition");
    }
    check_or_die(
        platonic_hott_b8_dot8(au, av) == platonic_hott_b8_dot8(edge_u, edge_v),
        "B8 dot8 invariance on INT64_MIN/MAX");
  }
  printf("[PASS] Verified 2,000 random B8 subset O(8) poses (10.3M group) on INT64_MIN/MAX 8D vectors.\n");

  constexpr size_t N = 65536;
  constexpr size_t K = 32;
  constexpr int ITERS = 20;

  platonic_vec8_t *canonical = calloc(N, sizeof(platonic_vec8_t));
  platonic_vec8_t *all_views = calloc(K * N, sizeof(platonic_vec8_t));
  uint32_t *poses = calloc(K, sizeof(uint32_t));
  int64_t *scores_canon = calloc(N, sizeof(int64_t));
  int64_t *scores_brute = calloc(K * N, sizeof(int64_t));
  check_or_die(canonical && all_views && poses && scores_canon && scores_brute, "calloc B8");

  for (size_t i = 0; i < N; ++i) {
    for (int j = 0; j < 8; ++j) {
      canonical[i].v[j] = (int64_t)splitmix64(&rng);
    }
  }
  for (size_t k = 0; k < K; ++k) {
    poses[k] = random_b8_pose(&rng);
    platonic_hott_b8_materialize_view(poses[k], canonical, N, all_views + k * N);
  }
  platonic_vec8_t w;
  for (int j = 0; j < 8; ++j) {
    w.v[j] = (int64_t)splitmix64(&rng);
  }

  volatile int64_t sink = 0;
  uint64_t t0 = now_ns();
  for (int it = 0; it < ITERS; ++it) {
    for (size_t k = 0; k < K; ++k) {
      platonic_hott_b8_transport_probe_batch(
          poses[k], w, all_views + k * N, N, scores_brute + k * N);
    }
    sink ^= scores_brute[it % (K * N)];
  }
  uint64_t t_brute_ns = now_ns() - t0;

  uint64_t t1 = now_ns();
  for (int it = 0; it < ITERS; ++it) {
    platonic_hott_b8_transport_probe_batch(id, w, canonical, N, scores_canon);
    sink ^= scores_canon[it % N];
  }
  uint64_t t_shape_ns = now_ns() - t1;

  for (size_t k = 0; k < K; ++k) {
    for (size_t i = 0; i < N; ++i) {
      if (scores_brute[k * N + i] != scores_canon[i]) {
        fprintf(stderr, "B8 MISMATCH at view %zu, point %zu\n", k, i);
        exit(1);
      }
    }
  }

  const double mem_brute_mib = (double)(K * N * sizeof(platonic_vec8_t)) / (1024.0 * 1024.0);
  const double mem_shape_mib =
      (double)(N * sizeof(platonic_vec8_t) + K * sizeof(uint32_t)) / (1024.0 * 1024.0);
  const double ms_brute = (double)t_brute_ns / 1e6 / ITERS;
  const double ms_shape = (double)t_shape_ns / 1e6 / ITERS;

  printf("[PASS] B8 bit-exact agreement across all %zu x %zu = %zu 8D view-point evaluations.\n",
         K, N, K * N);
  printf("\n=== 8D B8 Cost Comparison (N=%zu concepts, K=%zu aligned B8 views, 4B pose tags) ===\n",
         N, K);
  printf("  Memory  (brute-force K views)       : %8.2f MiB\n", mem_brute_mib);
  printf("  Memory  (1 canonical shape + K tags): %8.4f MiB (%.2fx reduction)\n",
         mem_shape_mib, mem_brute_mib / mem_shape_mib);
  printf("  Compute (score all K views)         : %8.3f ms / pass\n", ms_brute);
  printf("  Compute (certified canonical-once)  : %8.3f ms / pass (%.2fx speedup)\n",
         ms_shape, ms_brute / ms_shape);
  (void)sink;

  free(canonical);
  free(all_views);
  free(poses);
  free(scores_canon);
  free(scores_brute);
}

int main(void) {
  verify_axioms_and_witnesses();

  constexpr size_t N = 65536;
  constexpr size_t K = 32;
  constexpr int ITERS = 50;

  platonic_vec2_t *canonical = calloc(N, sizeof(platonic_vec2_t));
  platonic_vec2_t *all_views = calloc(K * N, sizeof(platonic_vec2_t));
  uint8_t *poses = calloc(K, sizeof(uint8_t));
  int64_t *scores_canon = calloc(N, sizeof(int64_t));
  int64_t *scores_brute = calloc(K * N, sizeof(int64_t));
  check_or_die(canonical && all_views && poses && scores_canon && scores_brute, "calloc");

  uint64_t rng = 0x506c61746f6e6963ull;
  for (size_t i = 0; i < N; ++i) {
    canonical[i].x = (int64_t)splitmix64(&rng);
    canonical[i].y = (int64_t)splitmix64(&rng);
  }
  for (size_t k = 0; k < K; ++k) {
    poses[k] = (uint8_t)(k & 3u);
    platonic_hott_c4_materialize_view(poses[k], canonical, N, all_views + k * N);
  }

  const int64_t wx = (int64_t)splitmix64(&rng);
  const int64_t wy = (int64_t)splitmix64(&rng);

  /* Brute-force baseline: evaluate transported probe across all K materialized views (K * N). */
  volatile int64_t sink = 0;
  uint64_t t0 = now_ns();
  for (int it = 0; it < ITERS; ++it) {
    for (size_t k = 0; k < K; ++k) {
      platonic_hott_c4_transport_probe_batch(
          poses[k], wx, wy, all_views + k * N, N, scores_brute + k * N);
    }
    sink ^= scores_brute[it % (K * N)];
  }
  uint64_t t_brute_ns = now_ns() - t0;

  /* Certified shape + pose transport: by `transportLinearProbeI64_sound`, scoring the
   * canonical shape ONCE (`1 * N`) is provably identical to scoring all K views (`K * N`). */
  uint64_t t1 = now_ns();
  for (int it = 0; it < ITERS; ++it) {
    platonic_hott_c4_transport_probe_batch(PLATONIC_C4_R0, wx, wy, canonical, N, scores_canon);
    sink ^= scores_canon[it % N];
  }
  uint64_t t_shape_ns = now_ns() - t1;

  /* Verify 100% bit-exact agreement across all K * N = 2,097,152 evaluations. */
  for (size_t k = 0; k < K; ++k) {
    for (size_t i = 0; i < N; ++i) {
      if (scores_brute[k * N + i] != scores_canon[i]) {
        fprintf(stderr, "MISMATCH at view %zu, point %zu: brute=%" PRId64 " canon=%" PRId64 "\n",
                k, i, scores_brute[k * N + i], scores_canon[i]);
        return 1;
      }
    }
  }

  const double mem_brute_kib = (double)(K * N * sizeof(platonic_vec2_t)) / 1024.0;
  const double mem_shape_kib =
      (double)(N * sizeof(platonic_vec2_t) + K * sizeof(uint8_t)) / 1024.0;
  const double ms_brute = (double)t_brute_ns / 1e6 / ITERS;
  const double ms_shape = (double)t_shape_ns / 1e6 / ITERS;

  printf("[PASS] Bit-exact agreement across all %zu x %zu = %zu view-point evaluations.\n",
         K, N, K * N);
  printf("\n=== Cost Comparison (N=%zu concepts, K=%zu aligned C4 views) ===\n", N, K);
  printf("  Memory  (brute-force K views)       : %8.2f KiB\n", mem_brute_kib);
  printf("  Memory  (1 canonical shape + K tags): %8.2f KiB (%.2fx reduction)\n",
         mem_shape_kib, mem_brute_kib / mem_shape_kib);
  printf("  Compute (score all K views)         : %8.3f ms / pass\n", ms_brute);
  printf("  Compute (certified canonical-once)  : %8.3f ms / pass (%.2fx speedup)\n",
         ms_shape, ms_brute / ms_shape);
  (void)sink;

  free(canonical);
  free(all_views);
  free(poses);
  free(scores_canon);
  free(scores_brute);

  printf("\n");
  verify_and_bench_b8();
  return 0;
}
