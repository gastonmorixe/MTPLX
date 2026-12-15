// F3 (opt-in) process singleton: one workgroup, one owner thread, three
// counters.  Plain C++ (no ARC): the workgroup handle is a void* that is
// created once and never released.
//
// Arms (MTPLX_CLPC_ARM, read once here and once in mtplx/engine/clpc.py):
//   off    stock, every call here is a no-op
//   wg     workgroup from AudioWorkIntervalCreate (AudioToolbox, dlopen)
//   wg_iv  workgroup from os_workgroup_interval_create (SPI, dlsym), no
//          AudioToolbox call.  A missing symbol or a null workgroup latches
//          the arm off (stock) and sets the create status.
//   pri55  no workgroup: one THREAD_PRECEDENCE_POLICY call on the owner
//          thread (clpc_pri_apply)
// Any set arm, also "off", is "armed": the owner thread is bound and named,
// and its scheduler state (thread_info THREAD_EXTENDED_INFO, QoS) is sampled
// at bind, at each tracked encode and on request (clpc_decode_sample).  Unset
// (and no alias) is the stock path: nothing here is called.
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
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <unistd.h>

#include <atomic>
#include <climits>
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

// Set once inside g_arm_once.
std::once_flag g_arm_once;
int g_arm = kClpcArmOff;
bool g_armed = false;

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
std::atomic<int> g_create_status{kClpcCreateNotTried};
std::atomic<bool> g_latched_off{false};

// The decode (owner) thread, noted once at bind.
std::atomic<uint64_t> g_decode_tid{0};
std::atomic<uint32_t> g_decode_port{0};
char g_decode_name[64] = {0};  // written once before g_decode_tid is set

// Decode thread samples.  min/max are over the window since clpc_window_reset.
std::atomic<int> g_pri_min{INT_MAX};
std::atomic<int> g_pri_max{-1};
std::atomic<int> g_pri_last{-1};
std::atomic<int> g_maxpri{-1};
std::atomic<int> g_policy{-1};
std::atomic<int> g_qos{-1};
std::atomic<uint64_t> g_samples{0};

// Work interval flags of the workgroup (wg, wg_iv), read once after create.
std::atomic<int> g_wi_status{kClpcWiNotTried};
std::atomic<uint32_t> g_wi_flags{0};
std::atomic<int> g_wi_rc{0};

// pri55: the kern_return_t of the one thread_policy_set call.
std::atomic<bool> g_pri_called{false};
std::atomic<int> g_pri_rc{kClpcPriNotCalled};
std::atomic<int> g_pri_importance{0};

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
  g_latched_off.store(true, std::memory_order_relaxed);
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

void init_arm() {
  const char* arm = std::getenv("MTPLX_CLPC_ARM");
  if (arm != nullptr && arm[0] != '\0') {
    g_armed = true;
    if (std::strcmp(arm, "off") == 0) {
      g_arm = kClpcArmOff;
    } else if (std::strcmp(arm, "wg") == 0) {
      g_arm = kClpcArmWg;
    } else if (std::strcmp(arm, "wg_iv") == 0) {
      g_arm = kClpcArmWgIv;
    } else if (std::strcmp(arm, "pri55") == 0) {
      g_arm = kClpcArmPri;
    } else {
      std::fprintf(stderr, "[clpc] unknown MTPLX_CLPC_ARM=%s, off\n", arm);
      g_arm = kClpcArmOff;
    }
  }
}

void atomic_min(std::atomic<int>& a, int v) {
  int cur = a.load(std::memory_order_relaxed);
  while (v < cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
  }
}

void atomic_max(std::atomic<int>& a, int v) {
  int cur = a.load(std::memory_order_relaxed);
  while (v > cur && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
  }
}

// One thread_info on the decode thread.  The port from pthread_mach_thread_np
// holds no extra reference, so there is nothing to release, and any thread of
// the task can read it.
void sample_decode() {
  if (!g_owner_set.load(std::memory_order_acquire)) {
    return;
  }
  const mach_port_t port = g_decode_port.load(std::memory_order_relaxed);
  if (port == MACH_PORT_NULL) {
    return;
  }
  thread_extended_info_data_t info{};
  mach_msg_type_number_t count = THREAD_EXTENDED_INFO_COUNT;
  if (thread_info(port, THREAD_EXTENDED_INFO, reinterpret_cast<thread_info_t>(&info), &count) !=
      KERN_SUCCESS) {
    return;
  }
  atomic_min(g_pri_min, info.pth_curpri);
  atomic_max(g_pri_max, info.pth_curpri);
  g_pri_last.store(info.pth_curpri, std::memory_order_relaxed);
  g_maxpri.store(info.pth_maxpriority, std::memory_order_relaxed);
  g_policy.store(info.pth_policy, std::memory_order_relaxed);
  qos_class_t qos = QOS_CLASS_UNSPECIFIED;
  int rel = 0;
  if (pthread_get_qos_class_np(g_owner, &qos, &rel) == 0) {
    g_qos.store(static_cast<int>(qos), std::memory_order_relaxed);
  }
  g_samples.fetch_add(1, std::memory_order_relaxed);
}

// Owner thread, once at bind: tid, port and name (the stock name is kept).
void note_decode_thread() {
  uint64_t tid = 0;
  pthread_threadid_np(nullptr, &tid);
  char name[64] = {0};
  pthread_getname_np(pthread_self(), name, sizeof(name));
  if (name[0] == '\0') {
    pthread_setname_np("mtplx-decode");
    pthread_getname_np(pthread_self(), name, sizeof(name));
  }
  std::memcpy(g_decode_name, name, sizeof(g_decode_name));
  g_decode_name[sizeof(g_decode_name) - 1] = '\0';
  const uint32_t port = pthread_mach_thread_np(pthread_self());
  g_decode_port.store(port, std::memory_order_relaxed);
  g_decode_tid.store(tid, std::memory_order_release);
  std::fprintf(stderr, "[clpc] decode thread tid=%llu mach_port=0x%x name=%s\n",
               (unsigned long long)tid, port, g_decode_name);
}

// SPI and private symbols, looked up at runtime.
using CopyPortFn = int (*)(void* wg, mach_port_t* port_out);
using WiFlagsFn = int (*)(mach_port_t port, uint32_t* flags_out);

void read_wi_flags() {
  auto copy_port = reinterpret_cast<CopyPortFn>(dlsym(RTLD_DEFAULT, "os_workgroup_copy_port"));
  auto get_flags =
      reinterpret_cast<WiFlagsFn>(dlsym(RTLD_DEFAULT, "work_interval_get_flags_from_port"));
  if (copy_port == nullptr || get_flags == nullptr) {
    g_wi_status.store(kClpcWiUnavailable, std::memory_order_relaxed);
    std::fprintf(stderr, "[clpc] wi flags unavailable: copy_port=%d get_flags=%d\n",
                 copy_port != nullptr, get_flags != nullptr);
    return;
  }
  mach_port_t port = MACH_PORT_NULL;
  int rc = copy_port(g_wg, &port);
  if (rc != 0 || port == MACH_PORT_NULL) {
    g_wi_rc.store(rc, std::memory_order_relaxed);
    g_wi_status.store(kClpcWiFailed, std::memory_order_relaxed);
    std::fprintf(stderr, "[clpc] os_workgroup_copy_port failed rc=%d\n", rc);
    return;
  }
  uint32_t flags = 0;
  rc = get_flags(port, &flags);
  mach_port_deallocate(mach_task_self(), port);  // copy_port gives a send right
  g_wi_rc.store(rc, std::memory_order_relaxed);
  if (rc != 0) {
    g_wi_status.store(kClpcWiFailed, std::memory_order_relaxed);
    std::fprintf(stderr, "[clpc] work_interval_get_flags_from_port failed rc=%d\n", rc);
    return;
  }
  g_wi_flags.store(flags, std::memory_order_relaxed);
  g_wi_status.store(kClpcWiOk, std::memory_order_relaxed);
  std::fprintf(stderr, "[clpc] work interval flags 0x%x\n", flags);
}

void init_enabled() {
  const int arm = clpc_arm();
  if (arm != kClpcArmWg && arm != kClpcArmWgIv) {
    return;
  }
  if (!on_ac_power()) {
    std::fprintf(stderr, "[clpc] workgroup arm set but not on AC power, disabled\n");
    return;
  }
  uint64_t deadline_us = kDefaultDeadlineUs;
  if (const char* d = std::getenv("MTPLX_CLPC_DEADLINE_US")) {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(d, &end, 10);
    if (end != d && *end == '\0' && v > 0 && v <= 1'000'000ull) {
      deadline_us = v;
    } else {
      std::fprintf(stderr, "[clpc] bad MTPLX_CLPC_DEADLINE_US=%s, using %llu\n", d,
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
  std::fprintf(stderr, "[clpc] enabled: arm %s, deadline %llu us (%llu ticks)\n",
               arm == kClpcArmWgIv ? "wg_iv" : "wg", (unsigned long long)deadline_us,
               (unsigned long long)g_deadline_ticks);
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
  if (g_arm == kClpcArmWgIv) {
    // SPI, not in the public header: os_workgroup_interval_create(name, clock,
    // attr).  Same shape as AudioWorkIntervalCreate.  No AudioToolbox call.
    g_create = reinterpret_cast<AudioWorkIntervalCreateFn>(
        dlsym(RTLD_DEFAULT, "os_workgroup_interval_create"));
  } else if (g_arm == kClpcArmWg) {
    // AudioToolbox loads only in the wg arm.
    void* audio =
        dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY);
    if (audio == nullptr) {
      const char* err = dlerror();
      std::fprintf(stderr, "[clpc] dlopen AudioToolbox failed: %s\n", err ? err : "?");
      return false;
    }
    g_create =
        reinterpret_cast<AudioWorkIntervalCreateFn>(dlsym(audio, "AudioWorkIntervalCreate"));
  } else {
    return false;
  }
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

int clpc_arm() {
  std::call_once(g_arm_once, init_arm);
  return g_arm;
}

bool clpc_armed() {
  std::call_once(g_arm_once, init_arm);
  return g_armed;
}

bool clpc_enabled() {
  std::call_once(g_enabled_once, init_enabled);
  return g_enabled;
}

void clpc_bind_owner_thread() {
  if (!clpc_armed()) {
    return;
  }
  std::call_once(g_owner_once, [] {
    note_decode_thread();
    g_owner = pthread_self();
    g_owner_set.store(true, std::memory_order_release);
    sample_decode();
  });
}

uint64_t clpc_interval_begin() {
  if (!clpc_armed()) {
    return 0;
  }
  if (!on_owner_thread(g_logged_off_owner_begin, "interval begin off the owner thread, skipped")) {
    return 0;
  }
  // Every arm: one thread_info per tracked encode.
  sample_decode();
  if (!clpc_enabled()) {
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
      g_create_status.store(g_create == nullptr ? kClpcCreateNoSymbol : kClpcCreateNoJoinSymbols,
                            std::memory_order_relaxed);
      fail("symbols unavailable");
      return 0;
    }
    g_wg = g_create("mtplx.verify", kClockMachAbsoluteTime, nullptr);
    if (g_wg == nullptr) {
      g_create_status.store(kClpcCreateNull, std::memory_order_relaxed);
      fail(g_arm == kClpcArmWgIv ? "os_workgroup_interval_create returned null"
                                 : "AudioWorkIntervalCreate returned null");
      return 0;
    }
    g_create_status.store(kClpcCreateOk, std::memory_order_relaxed);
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
  if (g_wi_status.load(std::memory_order_relaxed) == kClpcWiNotTried) {
    read_wi_flags();  // once, after the first successful start
  }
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

int clpc_pri_apply(int importance) {
  if (clpc_arm() != kClpcArmPri) {
    return kClpcPriNotArmed;
  }
  if (g_pri_called.exchange(true)) {
    return g_pri_rc.load(std::memory_order_relaxed);
  }
  thread_precedence_policy_data_t policy{};
  policy.importance = importance;
  const mach_port_t self = mach_thread_self();
  const kern_return_t kr =
      thread_policy_set(self, THREAD_PRECEDENCE_POLICY, reinterpret_cast<thread_policy_t>(&policy),
                        THREAD_PRECEDENCE_POLICY_COUNT);
  mach_port_deallocate(mach_task_self(), self);
  g_pri_importance.store(importance, std::memory_order_relaxed);
  g_pri_rc.store(kr, std::memory_order_relaxed);
  uint64_t tid = 0;
  pthread_threadid_np(nullptr, &tid);
  std::fprintf(stderr,
               "[clpc] pri55: thread_policy_set(PRECEDENCE, importance=%d) rc=%d tid=%llu\n",
               importance, kr, (unsigned long long)tid);
  if (g_owner_set.load(std::memory_order_acquire) && pthread_equal(pthread_self(), g_owner)) {
    sample_decode();
  }
  return kr;
}

void clpc_status(ClpcStatus* out) {
  if (out == nullptr) {
    return;
  }
  out->arm = clpc_arm();
  out->create_status = g_create_status.load(std::memory_order_relaxed);
  out->latched_off = g_latched_off.load(std::memory_order_relaxed);
  out->decode_tid = g_decode_tid.load(std::memory_order_acquire);
  out->decode_mach_port = g_decode_port.load(std::memory_order_relaxed);
  if (out->decode_tid != 0) {
    std::memcpy(out->decode_name, g_decode_name, sizeof(out->decode_name));
  }
  out->pri_rc = g_pri_rc.load(std::memory_order_relaxed);
  out->pri_importance = g_pri_importance.load(std::memory_order_relaxed);
  const int pmin = g_pri_min.load(std::memory_order_relaxed);
  out->pri_min = pmin == INT_MAX ? -1 : pmin;
  out->pri_max = g_pri_max.load(std::memory_order_relaxed);
  out->pri_last = g_pri_last.load(std::memory_order_relaxed);
  out->maxpri = g_maxpri.load(std::memory_order_relaxed);
  out->policy = g_policy.load(std::memory_order_relaxed);
  out->qos = g_qos.load(std::memory_order_relaxed);
  out->samples = g_samples.load(std::memory_order_relaxed);
  out->wi_status = g_wi_status.load(std::memory_order_relaxed);
  out->wi_flags = g_wi_flags.load(std::memory_order_relaxed);
  out->wi_rc = g_wi_rc.load(std::memory_order_relaxed);
}

void clpc_decode_sample() {
  if (clpc_armed()) {
    sample_decode();
  }
}

void clpc_window_reset() {
  if (!clpc_armed()) {
    return;
  }
  g_pri_min.store(INT_MAX, std::memory_order_relaxed);
  g_pri_max.store(-1, std::memory_order_relaxed);
  sample_decode();
}

void clpc_audio_helpers(int* named, int* unnamed_rt) {
  int n = 0, rt = 0;
  thread_act_array_t threads = nullptr;
  mach_msg_type_number_t count = 0;
  if (task_threads(mach_task_self(), &threads, &count) == KERN_SUCCESS) {
    for (mach_msg_type_number_t i = 0; i < count; ++i) {
      thread_extended_info_data_t info{};
      mach_msg_type_number_t c = THREAD_EXTENDED_INFO_COUNT;
      if (thread_info(threads[i], THREAD_EXTENDED_INFO, reinterpret_cast<thread_info_t>(&info),
                      &c) == KERN_SUCCESS) {
        info.pth_name[sizeof(info.pth_name) - 1] = '\0';
        if (std::strncmp(info.pth_name, "caulk", 5) == 0 ||
            std::strncmp(info.pth_name, "AudioToolbox", 12) == 0) {
          ++n;
        } else if (info.pth_name[0] == '\0' && info.pth_policy != POLICY_TIMESHARE &&
                   info.pth_curpri >= 97) {
          ++rt;  // BASEPRI_RTQUEUES: a real-time band thread with no name
        }
      }
      mach_port_deallocate(mach_task_self(), threads[i]);
    }
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads),
                  count * sizeof(thread_act_t));
  }
  if (named) {
    *named = n;
  }
  if (unnamed_rt) {
    *unnamed_rt = rt;
  }
}

void clpc_probe_step(uint64_t sleep_us) {
  ClpcIntervalScope scope(clpc_armed());
  if (sleep_us > 0) {
    usleep(static_cast<useconds_t>(sleep_us));
  }
}
