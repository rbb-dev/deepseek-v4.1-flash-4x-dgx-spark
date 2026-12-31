// How long the ring's RC queue pairs keep resending an unacknowledged packet before they give up (comm/ring.cpp
// connect_link), without a device: the rule alone, so that comm/tests/qp_retry_test.cpp holds it on the host.
//
// Each expiry uses up one of retry_cnt retries; the next one
// ends the work request with IBV_WC_RETRY_EXC_ERR
// (C9-142/143). A CA may raise t to its own minimum (C9-140),
// and adaptive retransmission may end the queue pair earlier.
// So the time before the error is a range: retry_budget_s()
// the least of the documented totals (Ttr * retry_cnt),
// retry_budget_max_s() the most (4 Ttr * (retry_cnt + 1)),
// both for the t set here. A link may be gone with traffic in
// flight for at least the lower bound. t = 0 means no timeout
// and is never used; retry_cnt is a 3-bit field, 7 its largest
// value.
#pragma once
#include <cmath>
#include <cstdlib>

namespace comm {

constexpr int kAckTimeoutDefault = 14;
constexpr int kAckTimeoutMin = 1, kAckTimeoutMax = 31;
constexpr int kRetryCnt = 7;

// One try's wait for exponent t (1..31), in seconds.
inline double ack_timeout_s(int t) { return 4.096e-6 * std::ldexp(1.0, t); }

// The least time without an acknowledgement after which the queue pair may report the error: Ttr * retry_cnt.
inline double retry_budget_s(int t, int retry = kRetryCnt) { return ack_timeout_s(t) * retry; }

// The most: every expiry detected at 4 Ttr, retry_cnt + 1 of them (IBA C9-141/142), for exponent t as set.
inline double retry_budget_max_s(int t, int retry = kRetryCnt) { return 4.0 * ack_timeout_s(t) * (retry + 1); }

// The smallest exponent whose least budget covers a link gone for `outage_s` seconds; -1 if none does.
inline int ack_timeout_for(double outage_s, int retry = kRetryCnt) {
  for (int t = kAckTimeoutMin; t <= kAckTimeoutMax; t++)
    if (retry_budget_s(t, retry) >= outage_s) return t;
  return -1;
}

// The exponent a ring uses: `opt` when it is set (>= 0), else DSGB10_RING_ACK_TIMEOUT (`env`, may be null), else the
// default. -1 when the value given is not a whole number in 1..31.
inline int resolve_ack_timeout(int opt, const char* env) {
  long v = kAckTimeoutDefault;
  if (opt >= 0) {
    v = opt;
  } else if (env && *env) {
    char* end = nullptr;
    v = std::strtol(env, &end, 10);
    if (*end) return -1;
  }
  return v >= kAckTimeoutMin && v <= kAckTimeoutMax ? (int)v : -1;
}

// The RoCE traffic class every queue pair's packets carry. Its top six bits are the DSCP and its low two bits the ECN field
// (the card may set the ECN field itself when its congestion control is on): 0 sends DSCP 0; 106 is DSCP 26 with ECT(0), the
// class a RoCE fabric usually gives lossless flow control (PFC) and ECN. Returns `opt` when it is set (>= 0), else DSGB10_RDMA_TC (`env`, may be null), else 0; -1 when
// the value given is not a whole number in 0..255.
inline int resolve_tclass(int opt, const char* env) {
  long v = 0;
  if (opt >= 0) {
    v = opt;
  } else if (env && *env) {
    char* end = nullptr;
    v = std::strtol(env, &end, 10);
    if (*end || *env == '-' || *env == '+' || *env == ' ') return -1;
  }
  return v >= 0 && v <= 255 ? (int)v : -1;
}
inline int tclass_dscp(int tc) { return tc >> 2; }
inline int tclass_ecn(int tc) { return tc & 3; }

}  // namespace comm
