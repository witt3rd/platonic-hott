/* abi/platonic_hott.c — Freestanding C23 ABI shim over Lean-generated PlatonicCore C.
 *
 * Compiled with `-std=c23 -ffreestanding -nostdlib -nostdinc` (zero libc, zero heap).
 * All mathematical logic lives in `PlatonicCore/Transport/TransportTypes.lean` and is
 * proved in `PlatonicCoreProofs/Transport/TransportProofs.lean`.
 */
#include "platonic_hott.h"

/* Direct Lean @[export] symbols from PlatonicCore/Transport/TransportTypes.c. */
extern uint8_t platonic_c4_inv_pose(uint8_t pose);
extern uint8_t platonic_c4_compose_pose(uint8_t p2, uint8_t p1);
extern uint64_t platonic_c4_act_x(uint8_t pose, uint64_t x, uint64_t y);
extern uint64_t platonic_c4_act_y(uint8_t pose, uint64_t x, uint64_t y);
extern uint64_t platonic_c4_dot2(uint64_t x1, uint64_t y1, uint64_t x2, uint64_t y2);
extern uint64_t platonic_c4_transport_probe_eval(
    uint8_t pose, uint64_t wx, uint64_t wy, uint64_t px, uint64_t py);

uint8_t platonic_hott_c4_inv_pose(uint8_t pose) {
  return platonic_c4_inv_pose(pose);
}

uint8_t platonic_hott_c4_compose_pose(uint8_t p2, uint8_t p1) {
  return platonic_c4_compose_pose(p2, p1);
}

int64_t platonic_hott_c4_act_x(uint8_t pose, int64_t x, int64_t y) {
  return (int64_t)platonic_c4_act_x(pose, (uint64_t)x, (uint64_t)y);
}

int64_t platonic_hott_c4_act_y(uint8_t pose, int64_t x, int64_t y) {
  return (int64_t)platonic_c4_act_y(pose, (uint64_t)x, (uint64_t)y);
}

int64_t platonic_hott_c4_dot2(int64_t x1, int64_t y1, int64_t x2, int64_t y2) {
  return (int64_t)platonic_c4_dot2((uint64_t)x1, (uint64_t)y1, (uint64_t)x2, (uint64_t)y2);
}

int64_t platonic_hott_c4_transport_probe_eval(
    uint8_t pose, int64_t wx, int64_t wy, int64_t px, int64_t py) {
  return (int64_t)platonic_c4_transport_probe_eval(
      pose, (uint64_t)wx, (uint64_t)wy, (uint64_t)px, (uint64_t)py);
}

void platonic_hott_c4_materialize_view(
    uint8_t pose, const platonic_vec2_t *canonical, size_t n, platonic_vec2_t *out_view) {
  for (size_t i = 0; i < n; ++i) {
    uint64_t cx = (uint64_t)canonical[i].x;
    uint64_t cy = (uint64_t)canonical[i].y;
    out_view[i].x = (int64_t)platonic_c4_act_x(pose, cx, cy);
    out_view[i].y = (int64_t)platonic_c4_act_y(pose, cx, cy);
  }
}

void platonic_hott_c4_transport_probe_batch(
    uint8_t pose, int64_t wx, int64_t wy, const platonic_vec2_t *points, size_t n, int64_t *out) {
  /* Transport probe weights ONCE for the entire batch (certified by transportLinearProbeI64_sound). */
  uint64_t twx = platonic_c4_act_x(pose, (uint64_t)wx, (uint64_t)wy);
  uint64_t twy = platonic_c4_act_y(pose, (uint64_t)wx, (uint64_t)wy);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (int64_t)platonic_c4_dot2(twx, twy, (uint64_t)points[i].x, (uint64_t)points[i].y);
  }
}
