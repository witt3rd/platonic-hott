/* include/platonic_hott.h — Public C23 ABI for PlatonicCore (freestanding, zero-libc).
 *
 * Every kernel declared here delegates directly to Lean 4.36.0-compiled C
 * (`PlatonicCore.Transport.TransportTypes`) verified in `PlatonicCoreProofs`
 * and dual-kernel checked with `nl-fast`.
 */
#ifndef PLATONIC_HOTT_H
#define PLATONIC_HOTT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 2D signed 64-bit embedding vector (two's-complement ring Z / 2^64 Z). */
typedef struct {
  int64_t x;
  int64_t y;
} platonic_vec2_t;

/* C4 pose tags (masked to low 2 bits): 0 = r0, 1 = r90, 2 = r180, 3 = r270. */
enum : uint8_t {
  PLATONIC_C4_R0 = 0u,
  PLATONIC_C4_R90 = 1u,
  PLATONIC_C4_R180 = 2u,
  PLATONIC_C4_R270 = 3u,
};

/* Group operations on 2-bit C4 pose tags (verified by rot90InvPose_sound, rot90ComposePose_sound). */
uint8_t platonic_hott_c4_inv_pose(uint8_t pose);
uint8_t platonic_hott_c4_compose_pose(uint8_t p2, uint8_t p1);

/* Exact orthogonal C4 action on Z / 2^64 Z (verified by rot90Act_compose, rot90Act_inv_left). */
int64_t platonic_hott_c4_act_x(uint8_t pose, int64_t x, int64_t y);
int64_t platonic_hott_c4_act_y(uint8_t pose, int64_t x, int64_t y);

/* Exact 2D dot-product kernel (verified C4-invariant by dot2I64_c4_invariant). */
int64_t platonic_hott_c4_dot2(int64_t x1, int64_t y1, int64_t x2, int64_t y2);

/* Evaluate linear probe (wx, wy) transported by `pose` on rotated point (px, py)
 * (verified by transportLinearProbeI64_sound). */
int64_t platonic_hott_c4_transport_probe_eval(
    uint8_t pose, int64_t wx, int64_t wy, int64_t px, int64_t py);

/* Materialize view `pose` from `n` canonical points into `out_view[0..n-1]`. */
void platonic_hott_c4_materialize_view(
    uint8_t pose, const platonic_vec2_t *canonical, size_t n, platonic_vec2_t *out_view);

/* Transport linear probe (wx, wy) ONCE to `pose`, then score `n` points in that pose. */
void platonic_hott_c4_transport_probe_batch(
    uint8_t pose, int64_t wx, int64_t wy, const platonic_vec2_t *points, size_t n, int64_t *out);

/* ============================================================================
 * 8D Hyperoctahedral Group B8 subset O(8) — 10,321,920 symmetries in 4 bytes!
 *
 * Packed `uint32_t` pose tag layout:
 *   - bits  0..23: 8 x 3-bit source lane indices (`srcLane(i) = invPerm(i)`)
 *   - bits 24..31: 8 sign bits (`negBit(i) = 1` negates output lane `i`)
 * Verified unconditionally over Z / 2^64 Z by `dotFinI64_signedPerm_invariant`.
 * ============================================================================ */

typedef struct {
  int64_t v[8];
} platonic_vec8_t;

/* Packed B8 identity pose (`0x00FAC688`). */
uint32_t platonic_hott_b8_id_pose(void);

/* Returns 1 iff `pose` encodes a valid bijection on {0..7}, else 0. */
uint8_t platonic_hott_b8_valid_pose(uint32_t pose);

/* Extract source lane (0..7) and sign bit (0..1) for output lane `i` (0..7). */
uint8_t platonic_hott_b8_src_lane(uint32_t pose, uint8_t i);
uint8_t platonic_hott_b8_neg_bit(uint32_t pose, uint8_t i);

/* Exact group inverse and composition (`p2 o p1`) on packed 4-byte B8 poses. */
uint32_t platonic_hott_b8_inv_pose(uint32_t pose);
uint32_t platonic_hott_b8_compose_pose(uint32_t p2, uint32_t p1);

/* Apply packed B8 orthogonal pose to an 8D int64_t vector. */
platonic_vec8_t platonic_hott_b8_act_vec8(uint32_t pose, platonic_vec8_t x);

/* Exact 8D int64_t dot product (B8-invariant over Z / 2^64 Z). */
int64_t platonic_hott_b8_dot8(platonic_vec8_t a, platonic_vec8_t b);

/* Materialize 8D view `pose` from `n` canonical 8D points into `out_view[0..n-1]`. */
void platonic_hott_b8_materialize_view(
    uint32_t pose, const platonic_vec8_t *canonical, size_t n, platonic_vec8_t *out_view);

/* Transport 8D linear probe `w` ONCE to `pose`, then score `n` 8D points in that pose. */
void platonic_hott_b8_transport_probe_batch(
    uint32_t pose, platonic_vec8_t w, const platonic_vec8_t *points, size_t n, int64_t *out);

#ifdef __cplusplus
}
#endif

#endif /* PLATONIC_HOTT_H */
