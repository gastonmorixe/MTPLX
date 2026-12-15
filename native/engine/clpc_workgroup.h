// F3 (opt-in): one AudioWorkIntervalCreate workgroup interval around the
// qwen4.verify encode, so CLPC sees a short deadline for the host burst.
//
// Opaque on purpose: no OS types here, so the header is safe to include from
// ARC Objective-C++ and from plain C++.  All OS state is file-static in
// clpc_workgroup.cpp: one workgroup, one owner thread and one set of counters
// per process, shared by every Engine.
//
// Enabled only with MTPLX_CLPC_WORKGROUP=1 (read once) on AC power (checked
// once).  Every call is a no-op otherwise, and a no-op off the owner thread.
#pragma once

#include <cstdint>

// Env read once (std::call_once), plus the AC power check once.
bool clpc_enabled();
// Stores pthread_self() as the owner thread.  The first bind wins.
void clpc_bind_owner_thread();
// Joins lazily and starts one interval.  0 = skipped, else the deadline ticks.
uint64_t clpc_interval_begin();
void clpc_interval_end(uint64_t deadline);
// Finishes an open interval and leaves the workgroup.  Idempotent, owner
// thread only.
void clpc_leave();
void clpc_counters(uint64_t* joins, uint64_t* starts, uint64_t* misses);

struct ClpcIntervalScope {
  uint64_t d = 0;
  explicit ClpcIntervalScope(bool on) : d(on ? clpc_interval_begin() : 0) {}
  ~ClpcIntervalScope() {
    if (d) {
      clpc_interval_end(d);
    }
  }
  ClpcIntervalScope(const ClpcIntervalScope&) = delete;
  ClpcIntervalScope& operator=(const ClpcIntervalScope&) = delete;
};
