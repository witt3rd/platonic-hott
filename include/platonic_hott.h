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

#ifdef __cplusplus
}
#endif

#endif /* PLATONIC_HOTT_H */
