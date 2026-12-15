// F3 (opt-in): one workgroup interval around the qwen4.verify encode, so
// CLPC sees a short deadline for the host burst, or a precedence raise.
//
// Opaque on purpose: no OS types here, so the header is safe to include from
// ARC Objective-C++ and from plain C++.  All OS state is file-static in
// clpc_workgroup.cpp: one workgroup, one owner thread and one set of counters
// per process, shared by every Engine.
//
// Armed by MTPLX_CLPC_ARM (any value, also "off"), read once.  The workgroup runs only for wg and wg_iv on AC
// power (checked once).  Every call is a no-op when not armed, and a no-op off
// the owner thread.
#pragma once

#include <cstdint>
#include <climits>

// MTPLX_CLPC_ARM: off | wg | wg_iv | pri55, read once.  Unknown is off.
enum ClpcArm : int { kClpcArmOff = 0, kClpcArmWg = 1, kClpcArmWgIv = 2, kClpcArmPri = 3 };
int clpc_arm();
// True when MTPLX_CLPC_ARM is set (any value, also "off" or unknown).
bool clpc_armed();
// Workgroup create status (wg and wg_iv).  Not ok means the arm runs stock.
enum ClpcCreate : int {
  kClpcCreateNotTried = 0,
  kClpcCreateOk = 1,
  kClpcCreateNoSymbol = 2,       // dlsym of the create function failed
  kClpcCreateNull = 3,           // the create function returned null
  kClpcCreateNoJoinSymbols = 4,  // join, leave, start or finish missing
};
// pri_rc before the one call, and the answer of a call when the arm is not pri55.
constexpr int kClpcPriNotCalled = INT32_MIN;
constexpr int kClpcPriNotArmed = -1;
// Work interval flags status (wg and wg_iv, after create).
enum ClpcWi : int { kClpcWiNotTried = 0, kClpcWiOk = 1, kClpcWiUnavailable = 2, kClpcWiFailed = 3 };
// True for the wg and wg_iv arms on AC power (checked once).
bool clpc_enabled();
// Stores pthread_self() as the owner thread (armed only).  The first bind
// wins.  It notes the thread id and name (names it "mtplx-decode" when it has
// no name) and takes the first sample.
void clpc_bind_owner_thread();
// Joins lazily and starts one interval.  0 = skipped, else the deadline ticks.
uint64_t clpc_interval_begin();
void clpc_interval_end(uint64_t deadline);
// Finishes an open interval and leaves the workgroup.  Idempotent, owner
// thread only.
void clpc_leave();
void clpc_counters(uint64_t* joins, uint64_t* starts, uint64_t* misses);
// pri55 only: one thread_policy_set(THREAD_PRECEDENCE_POLICY, importance) on
// the calling thread.  Later calls return the first rc and do nothing.
int clpc_pri_apply(int importance);

struct ClpcStatus {
  int arm = kClpcArmOff;
  int create_status = kClpcCreateNotTried;
  bool latched_off = false;
  uint64_t decode_tid = 0;        // pthread_threadid_np of the decode thread
  uint32_t decode_mach_port = 0;  // pthread_mach_thread_np of the decode thread
  char decode_name[64] = {0};
  int pri_rc = kClpcPriNotCalled;
  int pri_importance = 0;
  int pri_min = -1;  // pth_curpri over the window, -1 = no sample
  int pri_max = -1;
  int pri_last = -1;
  int maxpri = -1;   // pth_maxpriority
  int policy = -1;   // pth_policy
  int qos = -1;      // pthread_get_qos_class_np of the decode thread
  uint64_t samples = 0;
  int wi_status = kClpcWiNotTried;
  uint32_t wi_flags = 0;
  int wi_rc = 0;
};
void clpc_status(ClpcStatus* out);
// One thread_info sample of the decode thread, from any thread (armed only).
void clpc_decode_sample();
// Starts a new min/max window (request start), then samples.
void clpc_window_reset();
// Threads of this task named caulk* or AudioToolbox*, and unnamed threads in
// the real-time band (curpri >= 97, not timeshare).  One task_threads walk.
void clpc_audio_helpers(int* named, int* unnamed_rt);
// Probe only: one tracked step (begin, sleep, end) on the calling thread.
void clpc_probe_step(uint64_t sleep_us);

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
