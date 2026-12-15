// F3 (opt-in) process singleton: one AudioWorkIntervalCreate workgroup, one
// owner thread, three counters.  Plain C++ (no ARC): the workgroup handle is a
// void* that is created once and never released.
//
// State machine, owner thread only:
//   kIdle --join ok--> kJoined --start ok--> kInInterval --finish ok--> kJoined
//   kJoined/kInInterval --leave--> kIdle
//   any non-zero rc --> kDisabled (terminal latch, always left unjoined)
// A leave runs only after a successful join, so os_workgroup_leave never sees
// a malformed token (that aborts the process).

#include "clpc_workgroup.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/ps/IOPowerSources.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <pthread.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// OS_CLOCK_MACH_ABSOLUTE_TIME in <os/clock.h> (os_clockid_t is uint32_t).
constexpr uint32_t kClockMachAbsoluteTime = 32;
constexpr uint64_t kDefaultDeadlineUs = 1400;  // 1.40 ms

// Signatures from <os/workgroup_object.h>, <os/workgroup_interval.h> and
// AudioToolbox/AudioWorkInterval.h, with every handle and token as void*.
using AudioWorkIntervalCreateFn = void* (*)(const char* name, uint32_t clock, void* attr);
using WorkgroupJoinFn = int (*)(void* wg, void* token_out);
using WorkgroupLeaveFn = void (*)(void* wg, void* token);
using IntervalStartFn = int (*)(void* wg, uint64_t start, uint64_t deadline, void* data);
using IntervalFinishFn = int (*)(void* wg, void* data);

enum State : int { kIdle = 0, kJoined = 1, kInInterval = 2, kDisabled = 3 };

// Set once inside g_enabled_once.
std::once_flag g_enabled_once;
bool g_enabled = false;
uint64_t g_deadline_ticks = 0;

// Owner thread: first bind wins.
std::once_flag g_owner_once;
pthread_t g_owner;
std::atomic<bool> g_owner_set{false};

// Owner-thread-only state.
State g_state = kIdle;
void* g_wg = nullptr;  // created once, never released
alignas(8) unsigned char g_token[64];  // os_workgroup_join_token_s is 40 bytes on LP64
bool g_symbols_tried = false;
AudioWorkIntervalCreateFn g_create = nullptr;
WorkgroupJoinFn g_join = nullptr;
WorkgroupLeaveFn g_leave = nullptr;
IntervalStartFn g_start = nullptr;
IntervalFinishFn g_finish = nullptr;

std::atomic<uint64_t> g_clpc_joins{0};
std::atomic<uint64_t> g_interval_starts{0};
std::atomic<uint64_t> g_interval_misses{0};

std::atomic<bool> g_logged_off_owner_begin{false};
std::atomic<bool> g_logged_off_owner_leave{false};
std::atomic<bool> g_logged_no_owner{false};
std::atomic<bool> g_logged_nested{false};

void log_once(std::atomic<bool>& flag, const char* msg, int rc = 0) {
  if (flag.exchange(true, std::memory_order_relaxed)) {
    return;
  }
  if (rc != 0) {
    std::fprintf(stderr, "[clpc] %s (rc=%d)\n", msg, rc);
  } else {
    std::fprintf(stderr, "[clpc] %s\n", msg);
  }
}

// Each failure below can happen at most once: it latches kDisabled.
void fail(const char* msg, int rc = 0) {
  g_state = kDisabled;
  if (rc != 0) {
    std::fprintf(stderr, "[clpc] %s (rc=%d), disabled\n", msg, rc);
  } else {
    std::fprintf(stderr, "[clpc] %s, disabled\n", msg);
  }
}

bool on_ac_power() {
  CFTypeRef info = IOPSCopyPowerSourcesInfo();
  if (info == nullptr) {
    std::fprintf(stderr, "[clpc] IOPSCopyPowerSourcesInfo returned null\n");
    return false;
  }
  CFStringRef type = IOPSGetProvidingPowerSourceType(info);  // Get rule: not owned
  const bool ac = type != nullptr &&
      CFStringCompare(type, CFSTR(kIOPMACPowerKey), 0) == kCFCompareEqualTo;
  CFRelease(info);
  return ac;
}

void init_enabled() {
  const char* env = std::getenv("MTPLX_CLPC_WORKGROUP");
  if (env == nullptr || std::strcmp(env, "1") != 0) {
    return;
  }
  if (!on_ac_power()) {
    std::fprintf(stderr, "[clpc] MTPLX_CLPC_WORKGROUP=1 but not on AC power, disabled\n");
    return;
  }
  uint64_t deadline_us = kDefaultDeadlineUs;
  if (const char* d = std::getenv("MTPLX_CLPC_WORKGROUP_DEADLINE_US")) {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(d, &end, 10);
    if (end != d && *end == '\0' && v > 0 && v <= 1'000'000ull) {
      deadline_us = v;
    } else {
      std::fprintf(stderr, "[clpc] bad MTPLX_CLPC_WORKGROUP_DEADLINE_US=%s, using %llu\n", d,
                   (unsigned long long)kDefaultDeadlineUs);
    }
  }
  mach_timebase_info_data_t tb{};
  if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.numer == 0 || tb.denom == 0) {
    std::fprintf(stderr, "[clpc] mach_timebase_info failed, disabled\n");
    return;
  }
  // ticks = ns * denom / numer
  g_deadline_ticks = deadline_us * 1000ull * tb.denom / tb.numer;
  if (g_deadline_ticks == 0) {
    g_deadline_ticks = 1;
  }
  g_enabled = true;
  std::fprintf(stderr, "[clpc] enabled: deadline %llu us (%llu ticks)\n",
               (unsigned long long)deadline_us, (unsigned long long)g_deadline_ticks);
}

bool on_owner_thread(std::atomic<bool>& off_owner_logged, const char* what) {
  if (!g_owner_set.load(std::memory_order_acquire)) {
    log_once(g_logged_no_owner, "no owner thread bound, skipped");
    return false;
  }
  if (!pthread_equal(pthread_self(), g_owner)) {
    log_once(off_owner_logged, what);
    return false;
  }
  return true;
}

bool load_symbols() {
  if (g_symbols_tried) {
    return g_create && g_join && g_leave && g_start && g_finish;
  }
  g_symbols_tried = true;
  void* audio = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY);
  if (audio == nullptr) {
    const char* err = dlerror();
    std::fprintf(stderr, "[clpc] dlopen AudioToolbox failed: %s\n", err ? err : "?");
    return false;
  }
  g_create = reinterpret_cast<AudioWorkIntervalCreateFn>(dlsym(audio, "AudioWorkIntervalCreate"));
  g_join = reinterpret_cast<WorkgroupJoinFn>(dlsym(RTLD_DEFAULT, "os_workgroup_join"));
  g_leave = reinterpret_cast<WorkgroupLeaveFn>(dlsym(RTLD_DEFAULT, "os_workgroup_leave"));
  g_start = reinterpret_cast<IntervalStartFn>(dlsym(RTLD_DEFAULT, "os_workgroup_interval_start"));
  g_finish =
      reinterpret_cast<IntervalFinishFn>(dlsym(RTLD_DEFAULT, "os_workgroup_interval_finish"));
  if (!(g_create && g_join && g_leave && g_start && g_finish)) {
    std::fprintf(stderr, "[clpc] missing symbol: create=%d join=%d leave=%d start=%d finish=%d\n",
                 g_create != nullptr, g_join != nullptr, g_leave != nullptr, g_start != nullptr,
                 g_finish != nullptr);
    return false;
  }
  return true;
}

}  // namespace

bool clpc_enabled() {
  std::call_once(g_enabled_once, init_enabled);
  return g_enabled;
}

void clpc_bind_owner_thread() {
  if (!clpc_enabled()) {
    return;
  }
  std::call_once(g_owner_once, [] {
    g_owner = pthread_self();
    g_owner_set.store(true, std::memory_order_release);
  });
}

uint64_t clpc_interval_begin() {
  if (!clpc_enabled()) {
    return 0;
  }
  if (!on_owner_thread(g_logged_off_owner_begin, "interval begin off the owner thread, skipped")) {
    return 0;
  }
  if (g_state == kDisabled) {
    return 0;
  }
  if (g_state == kInInterval) {
    // A second start without finish is an error (workgroup_interval.h): skip.
    log_once(g_logged_nested, "interval already open, nested begin skipped");
    return 0;
  }
  if (g_wg == nullptr) {
    if (!load_symbols()) {
      fail("symbols unavailable");
      return 0;
    }
    g_wg = g_create("mtplx.verify", kClockMachAbsoluteTime, nullptr);
    if (g_wg == nullptr) {
      fail("AudioWorkIntervalCreate returned null");
      return 0;
    }
  }
  if (g_state == kIdle) {
    std::memset(g_token, 0, sizeof(g_token));
    const int rc = g_join(g_wg, g_token);
    if (rc != 0) {
      // Also EALREADY.  Not joined, so no leave.
      fail("os_workgroup_join failed", rc);
      return 0;
    }
    g_state = kJoined;
    g_clpc_joins.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t now = mach_absolute_time();
  const uint64_t deadline = now + g_deadline_ticks;
  const int rc = g_start(g_wg, now, deadline, nullptr);
  if (rc != 0) {
    g_leave(g_wg, g_token);  // joined, so the token is valid
    fail("os_workgroup_interval_start failed", rc);
    return 0;
  }
  g_state = kInInterval;
  g_interval_starts.fetch_add(1, std::memory_order_relaxed);
  return deadline;
}

void clpc_interval_end(uint64_t deadline) {
  // Only reached with a deadline from begin, on the same (owner) thread.
  if (!g_owner_set.load(std::memory_order_acquire) || !pthread_equal(pthread_self(), g_owner)) {
    return;
  }
  if (g_state != kInInterval) {
    return;
  }
  if (mach_absolute_time() > deadline) {
    g_interval_misses.fetch_add(1, std::memory_order_relaxed);
  }
  const int rc = g_finish(g_wg, nullptr);
  if (rc != 0) {
    g_leave(g_wg, g_token);
    fail("os_workgroup_interval_finish failed", rc);
    return;
  }
  g_state = kJoined;
}

void clpc_leave() {
  if (!clpc_enabled()) {
    return;
  }
  if (!on_owner_thread(g_logged_off_owner_leave, "leave off the owner thread, skipped")) {
    return;
  }
  if (g_state == kInInterval) {
    const int rc = g_finish(g_wg, nullptr);
    if (rc != 0) {
      g_leave(g_wg, g_token);
      fail("os_workgroup_interval_finish failed in leave", rc);
      return;
    }
    g_state = kJoined;
  }
  if (g_state == kJoined) {
    g_leave(g_wg, g_token);
    g_state = kIdle;
  }
}

void clpc_counters(uint64_t* joins, uint64_t* starts, uint64_t* misses) {
  if (joins) {
    *joins = g_clpc_joins.load(std::memory_order_relaxed);
  }
  if (starts) {
    *starts = g_interval_starts.load(std::memory_order_relaxed);
  }
  if (misses) {
    *misses = g_interval_misses.load(std::memory_order_relaxed);
  }
}
