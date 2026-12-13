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

/* Direct Lean @[export] symbols from PlatonicCore/Transport/SignedPermTypes.c. */
extern uint32_t platonic_b8_pack_lane(uint8_t i, uint8_t src, uint8_t sign);
extern uint8_t platonic_b8_valid_pose(uint32_t pose);
extern uint8_t platonic_b8_src_lane(uint32_t pose, uint8_t i);
extern uint8_t platonic_b8_neg_bit(uint32_t pose, uint8_t i);
extern uint64_t platonic_b8_apply_sign(uint8_t neg_bit, uint64_t val);
extern uint32_t platonic_b8_inv_pose(uint32_t pose);
extern uint32_t platonic_b8_compose_pose(uint32_t p2, uint32_t p1);

void platonic_hott_c4_transport_probe_batch(
    uint8_t pose, int64_t wx, int64_t wy, const platonic_vec2_t *points, size_t n, int64_t *out) {
  /* Transport probe weights ONCE for the entire batch (certified by transportLinearProbeI64_sound). */
  uint64_t twx = platonic_c4_act_x(pose, (uint64_t)wx, (uint64_t)wy);
  uint64_t twy = platonic_c4_act_y(pose, (uint64_t)wx, (uint64_t)wy);
  for (size_t i = 0; i < n; ++i) {
    out[i] = (int64_t)platonic_c4_dot2(twx, twy, (uint64_t)points[i].x, (uint64_t)points[i].y);
  }
}

uint32_t platonic_hott_b8_id_pose(void) {
  uint32_t p = 0;
  for (uint8_t i = 0; i < 8; ++i) {
    p |= platonic_b8_pack_lane(i, i, 0);
  }
  return p;
}

uint8_t platonic_hott_b8_valid_pose(uint32_t pose) {
  return platonic_b8_valid_pose(pose);
}

uint8_t platonic_hott_b8_src_lane(uint32_t pose, uint8_t i) {
  return platonic_b8_src_lane(pose, i);
}

uint8_t platonic_hott_b8_neg_bit(uint32_t pose, uint8_t i) {
  return platonic_b8_neg_bit(pose, i);
}

uint32_t platonic_hott_b8_inv_pose(uint32_t pose) {
  return platonic_b8_inv_pose(pose);
}

uint32_t platonic_hott_b8_compose_pose(uint32_t p2, uint32_t p1) {
  return platonic_b8_compose_pose(p2, p1);
}

platonic_vec8_t platonic_hott_b8_act_vec8(uint32_t pose, platonic_vec8_t x) {
  platonic_vec8_t out;
  for (uint8_t i = 0; i < 8; ++i) {
    uint8_t src = platonic_b8_src_lane(pose, i);
    uint8_t neg = platonic_b8_neg_bit(pose, i);
    out.v[i] = (int64_t)platonic_b8_apply_sign(neg, (uint64_t)x.v[src]);
  }
  return out;
}

int64_t platonic_hott_b8_dot8(platonic_vec8_t a, platonic_vec8_t b) {
  uint64_t acc = 0;
  for (uint8_t i = 0; i < 8; ++i) {
    acc += (uint64_t)a.v[i] * (uint64_t)b.v[i];
  }
  return (int64_t)acc;
}

void platonic_hott_b8_materialize_view(
    uint32_t pose, const platonic_vec8_t *canonical, size_t n, platonic_vec8_t *out_view) {
  uint8_t src[8];
  uint8_t neg[8];
  for (uint8_t j = 0; j < 8; ++j) {
    src[j] = platonic_b8_src_lane(pose, j);
    neg[j] = platonic_b8_neg_bit(pose, j);
  }
  for (size_t i = 0; i < n; ++i) {
    for (uint8_t j = 0; j < 8; ++j) {
      out_view[i].v[j] = (int64_t)platonic_b8_apply_sign(neg[j], (uint64_t)canonical[i].v[src[j]]);
    }
  }
}

void platonic_hott_b8_transport_probe_batch(
    uint32_t pose, platonic_vec8_t w, const platonic_vec8_t *points, size_t n, int64_t *out) {
  /* Transport 8D probe weights ONCE for the entire batch (certified by dotFinI64_signedPerm_invariant). */
  platonic_vec8_t tw = platonic_hott_b8_act_vec8(pose, w);
  for (size_t i = 0; i < n; ++i) {
    out[i] = platonic_hott_b8_dot8(tw, points[i]);
  }
}
