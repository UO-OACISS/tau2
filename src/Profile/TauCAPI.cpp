/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 1997  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/***************************************************************************
**	File 		: TauCAPI.C					  **
**	Description 	: TAU Profiling Package API wrapper for C	  **
**	Contact		: tau-team@cs.uoregon.edu 		 	  **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau      **
***************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>

#ifdef TAU_DOT_H_LESS_HEADERS
#include <sstream>
#include <iostream>
#include <vector>
#include <mutex>
using namespace std;
#else /* TAU_DOT_H_LESS_HEADERS */
#include <sstream.h>
#include <iostream.h>
#endif /* TAU_DOT_H_LESS_HEADERS */
#include <mutex>

#include <Profile/Profiler.h>
#include <Profile/TauSampling.h>
#include <Profile/TauMetrics.h>
#include <Profile/TauSnapshot.h>
#include <Profile/TauTrace.h>
#include <Profile/TauBacktrace.h>
#include <ctype.h>

#if (!defined(TAU_WINDOWS))
/* Needed for fork */
#include <sys/types.h>
#include <unistd.h>
#endif /* TAU_WINDOWS */

#if defined(TAUKTAU)
#include <Profile/KtauProfiler.h>
#endif //TAUKTAU

#ifdef TAU_EPILOG
#include "elg_trc.h"

#ifdef TAU_SCALASCA
extern "C" {
void esd_enter (elg_ui4 rid);
void esd_exit (elg_ui4 rid);
}
#endif /* SCALASCA */
#endif /* TAU_EPILOG */

#ifdef TAU_VAMPIRTRACE
#include <Profile/TauVampirTrace.h>
#endif /* TAU_VAMPIRTRACE */

#ifdef TAU_SCOREP
#include <Profile/TauSCOREP.h>
#endif

#ifdef TAU_BEACON
#include <Profile/TauBeacon.h>
#endif /* TAU_BEACON */

#ifdef DEBUG_LOCK_PROBLEMS
#include <execinfo.h>
#endif
#if !defined(TAU_WINDOWS) && !defined(TAU_ANDROID) && !defined(_AIX) && !defined(TAU_NEC_SX)
#include <execinfo.h>
#endif

#include <Profile/TauPin.h>
#include <Profile/TauPluginInternals.h>
#include <Profile/TauPluginCPPTypes.h>

#ifdef TAU_CUPTI
#include <Profile/CuptiLayer.h>
#include <Profile/CuptiPCSampling.h>
#endif //TAU_CUPTI
#include <atomic>
#include <cstdint>

using namespace tau;

extern "C" void Tau_shutdown(void);
//extern "C" void Tau_disable_collector_api();
extern int Tau_get_count_for_pvar(int index);
extern "C" long Tau_get_message_send_path(void);
extern "C" long Tau_get_message_recv_path(void);
extern "C" size_t Tau_util_return_hash_of_string(const char *name);
extern "C" void Tau_util_invoke_async_callback(unsigned int id, void * data);

extern unsigned int plugin_id_counter;
extern std::list < std::string > regex_list;
#ifdef TAU_UNWIND
bool Tau_unwind_unwindTauContext(int tid, unsigned long *addresses);
#endif

/* These are needed so that TauGpu.cpp can let the rest of TAU know that
 * it has been initialized.  PthreadLayer.cpp needs to know whether a
 * CUDA/CUPTI thread should be monitored - if it starts before TAU is
 * initialized, then we could have problems.  This prevents that. */
bool _tau_gpu_initialized = false;
bool& Tau_gpu_initialized(void) { return _tau_gpu_initialized; }
void Tau_gpu_initialized(bool init) { _tau_gpu_initialized = init; }

#define TAU_GEN_CONTEXT_EVENT(e, msg) TauContextUserEvent* e () { \
	static TauContextUserEvent ce(msg); return &ce; }

TAU_GEN_CONTEXT_EVENT(TheHeapMemoryEntryEvent,"Heap Memory Used (KB) at Entry")
TAU_GEN_CONTEXT_EVENT(TheHeapMemoryExitEvent,"Heap Memory Used (KB) at Exit")
TAU_GEN_CONTEXT_EVENT(TheHeapMemoryIncreaseEvent,"Increase in Heap Memory (KB)")
TAU_GEN_CONTEXT_EVENT(TheHeapMemoryDecreaseEvent,"Decrease in Heap Memory (KB)")

extern "C" void * Tau_get_profiler(const char *fname, const char *type, TauGroup_t group, const char *gr_name);

/*The padding is probably irrelevant for the dynamic (vector) implementation. Keeping for reference.*/
/* An array of this struct is shared by all threads.
 * To make sure we don't have false sharing, the struct is 64 bytes in size,
 * so that it fits exactly in one (or two) cache lines. That way, when one
 * thread updates its data in the array, it won't invalidate the cache line
 * for other threads. This is very important with timers, as all threads are
 * entering timers at the same time, and every thread will invalidate the
 * cache line otherwise.
 */
//#if !(defined(CRAYCC) || defined(TAU_NEC_SX))
//union Tau_thread_status_flags
//{
  /* Padding structures is tricky because compilers pad unexpectedly
   * and word sizes differ.
   *
   * You can see this in this example program:
   *   struct A {
   *     char c;
   *     char d;
   *     int i;
   *   };
   *   struct B {
   *     char c;
   *     int i;
   *     char d;
   *   };
   *   int main() {
   *     cout << sizeof(A) << endl;
   *     cout << sizeof(B) << endl;
   *   }
   *
   * Depending on your compiler, you'll get two different sizes.
   * The only sure way to see this structure padded to 64 bytes is to calculate
   * the pad at compile time as below.
   *
   * Use an anonymous struct container and allow the compiler to place members
   * where it likes.  IT IS CRITICALLY IMPORTANT that the members are ordered
   * largest to smallest, i.e. doubles before floats.  The "int i" member of
   * struct B in the above example could be misaligned.  This idiom is very
   * dangerous in an I/O situation, but for this application it should be safe.
   */
/*  struct {
    Profiler * Tau_global_stack;
    int Tau_global_stackdepth;
    int Tau_global_stackpos;
    int Tau_global_insideTAU;
    int Tau_is_thread_fake_for_task_api;
    int lightsOut;
  };

  char _pad[64];
};
#else*/
struct Tau_thread_status_flags {
  Profiler * Tau_global_stack = NULL;
  int Tau_global_stackdepth = 0;
  int Tau_global_stackpos = -1;
  int Tau_global_insideTAU = 0;
  int Tau_is_thread_fake_for_task_api = 0;
  int Tau_fake_thread_uses_cpu_metric = 0;
  int lightsOut = 0;
};
//#endif

#define STACK_DEPTH_INCREMENT 100
 struct CAPIThreadList : vector<Tau_thread_status_flags *>{
      CAPIThreadList(){
         //printf("Creating CapiThreadList at %p\n", this);
      }
     virtual ~CAPIThreadList(){
         //printf("Destroying CapiThreadList at %p, with size %ld\n", this, this->size());
         Tau_destructor_trigger();
     }
   };

//static CAPIThreadList Tau_thread_flags;
CAPIThreadList & TheCAPIThreadList() {
    static CAPIThreadList threadList;
    return threadList;
}

//static thread_local bool locallock=false;
std::mutex CAPIVectorMutex;
void checkTCAPIVector(int tid){
    if (tid < 0) {
      TAU_ASSERT(tid >= 0, "Negative thread id passed to checkTCAPIVector");
      return;
    }
    const size_t utid = static_cast<size_t>(tid);
    std::lock_guard<std::mutex> guard(CAPIVectorMutex);
    while(TheCAPIThreadList().size()<=utid){
      TheCAPIThreadList().push_back(new Tau_thread_status_flags());
    }
 }


static std::unordered_set<std::string> g_exclusion_patterns;
static std::mutex g_exclusion_patterns_mutex;
static std::mutex g_event_modification_mutex;

static thread_local int flag_cache_tid = -1;
static thread_local Tau_thread_status_flags* flag_cache = NULL;

/* Non-blocking, allocation-free lookup for async sampling signal handlers. */
static inline Tau_thread_status_flags* getTauThreadFlagSignalSafe(int tid) {
    if (tid < 0) {
        return NULL;
    }
    if (flag_cache != NULL && tid == flag_cache_tid) {
        return flag_cache;
    }
    const size_t utid = static_cast<size_t>(tid);
    std::unique_lock<std::mutex> guard(CAPIVectorMutex, std::try_to_lock);
    if (!guard.owns_lock() || utid >= TheCAPIThreadList().size()) {
        return NULL;
    }
    return TheCAPIThreadList()[utid];
}

static inline Tau_thread_status_flags& getTauThreadFlag(int tid){
    if (tid < 0) {
        TAU_ASSERT(tid >= 0, "Negative thread id passed to getTauThreadFlag");
        tid = 0;
    }

    if (flag_cache != NULL && tid == flag_cache_tid) {
        return *flag_cache;
    }

    const size_t utid = static_cast<size_t>(tid);
    Tau_thread_status_flags* FlagOut;
    {
        std::lock_guard<std::mutex> guard(CAPIVectorMutex);
        while(TheCAPIThreadList().size()<=utid){
            TheCAPIThreadList().push_back(new Tau_thread_status_flags());
        }
        FlagOut = TheCAPIThreadList()[utid];
    }
    // Use a non-registering thread-ID check: under OpenMP without Pthreads,
    // unsafeThreadId() lazily registers foreign threads (e.g., CUPTI activity
    // threads) and starts a top-level timer, which re-enters TauCAPI and can
    // deadlock callers holding outer locks (or CAPIVectorMutex).
    if (RtsLayer::isCurrentThread(tid)) {
        flag_cache = FlagOut;
        flag_cache_tid = tid;
    }
    return *FlagOut;//*TheCAPIThreadList()[tid];
}
//static inline void SetTauThreadFlag

#if defined (TAU_USE_TLS)
__thread int _Tau_global_insideTAU = 0;
#elif defined (TAU_USE_DTLS)
__declspec(thread) int _Tau_global_insideTAU = 0;
#elif defined (TAU_USE_PGS)
#include "TauPthreadGlobal.h"
#endif
/* Process-wide shutdown latch indicating TAU is finalizing.
 * Uses a plain atomic rather than dynamic ELF TLS (__tls_get_addr) so
 * free_wrapper() can query it safely when invoked re-entrantly from
 * glibc's _dl_update_slotinfo() during TLS DTV updates, and so all
 * threads observe shutdown immediately. */
static std::atomic<int> lightsOut{0};
/* This is the ONE flag that indicates whether thread 0 has exited. */
static bool tauIsDestroyed = false;

bool& Tau_is_destroyed(void) {
    return tauIsDestroyed;
}

static void Tau_stack_checkInit() {
  static bool init = false;
  if (init) return;
  init = true;
}

extern "C" int Tau_global_getLightsOut() {
  return lightsOut.load(std::memory_order_acquire);
}

extern "C" void Tau_global_setLightsOut() {
  // Disable profiling from here on out
  Tau_global_incr_insideTAU();
  lightsOut.store(1, std::memory_order_release);
}

/* the task API does not have a real thread associated with the tid */
extern "C" int Tau_is_thread_fake(int tid) {
  if (flag_cache != NULL && tid == flag_cache_tid) {
    return flag_cache->Tau_is_thread_fake_for_task_api;
  }
#ifndef TAU_WINDOWS
  if (Tau_sampling_in_handler()) {
    Tau_thread_status_flags * flags = getTauThreadFlagSignalSafe(tid);
    return flags ? flags->Tau_is_thread_fake_for_task_api : 0;
  }
#endif
  return getTauThreadFlag(tid).Tau_is_thread_fake_for_task_api;
}

extern "C" void Tau_set_thread_fake(int tid) {
  getTauThreadFlag(tid).Tau_is_thread_fake_for_task_api = 1;
  //printf("Thread %d is fake!\n", tid);
  //Tau_print_simple_backtrace(tid);
}

extern "C" int Tau_is_fake_thread_use_cpu_metric(int tid) {
  return getTauThreadFlag(tid).Tau_fake_thread_uses_cpu_metric;
}

extern "C" void Tau_set_fake_thread_use_cpu_metric(int tid) {
  getTauThreadFlag(tid).Tau_fake_thread_uses_cpu_metric = 1;
  //printf("Thread %d uses CPU metric!\n", tid);
}

extern "C" void Tau_stack_initialization() {
  Tau_stack_checkInit();
}

extern "C" int Tau_global_get_insideTAU() {
  Tau_stack_checkInit();
  //printf("checking TAU: %d\n", _Tau_global_insideTAU); fflush(stdout);
#if defined (TAU_USE_TLS) || (TAU_USE_DTLS)
  return _Tau_global_insideTAU;
#elif defined(TAU_USE_PGS)
  return (TauGlobal::getInstance().getValue())->insideTAU;
#else
  int tid = RtsLayer::unsafeLocalThreadId();
#ifndef TAU_WINDOWS
  if (Tau_sampling_in_handler()) {
    Tau_thread_status_flags * flags = getTauThreadFlagSignalSafe(tid);
    return flags ? flags->Tau_global_insideTAU : 1;
  }
#endif
  return getTauThreadFlag(tid).Tau_global_insideTAU;
#endif
}

extern "C" int Tau_global_incr_insideTAU()
{
  /* Push memory-wrapper suppression before touching dynamic TLS so glibc's
   * __tls_get_addr() / _dl_update_slotinfo() cannot re-enter wrapped
   * malloc/free. Because suppression is a per-thread nesting counter, any
   * interrupting signal handler that also enters insideTAU leaves this frame's
   * suppression intact on return. */
#if defined(__GNUC__) || defined(__clang__)
  if (__atomic_load_n(&tau_memory_wrapper_active, __ATOMIC_ACQUIRE)) Tau_memory_wrapper_push_suppress();
#else
  if (tau_memory_wrapper_active) Tau_memory_wrapper_push_suppress();
#endif
  std::atomic_signal_fence(std::memory_order_seq_cst);
#if !defined(TAU_USE_TLS) && !defined(TAU_USE_DTLS)
  Tau_stack_checkInit();
#endif
#if defined (TAU_USE_TLS) || (TAU_USE_DTLS)
  //printf("enter TAU: %d -> %d\n", _Tau_global_insideTAU, _Tau_global_insideTAU+1); fflush(stdout);
  return ++_Tau_global_insideTAU;
#elif defined(TAU_USE_PGS)
  struct _tau_global_data *tmp = TauGlobal::getInstance().getValue();
  return ++(tmp->insideTAU);
#else
  int tid = RtsLayer::unsafeLocalThreadId();

  volatile int * insideTAU = &getTauThreadFlag(tid).Tau_global_insideTAU; //TODO: Confirm this is correct with the new getter function reutnring a reference
  *insideTAU = *insideTAU + 1;
  return *insideTAU;
#endif
}

extern "C" int Tau_global_decr_insideTAU()
{
  int retval;
#if !defined(TAU_USE_TLS) && !defined(TAU_USE_DTLS)
  Tau_stack_checkInit();
#endif
#if defined (TAU_USE_TLS) || (TAU_USE_DTLS)
  //printf("exit TAU: %d -> %d\n", _Tau_global_insideTAU, _Tau_global_insideTAU-1); fflush(stdout);
  retval = --_Tau_global_insideTAU;
#elif defined(TAU_USE_PGS)
  struct _tau_global_data *tmp = TauGlobal::getInstance().getValue();
  retval = --(tmp->insideTAU);
#else
  int tid = RtsLayer::unsafeLocalThreadId();

  volatile int * insideTAU = &getTauThreadFlag(tid).Tau_global_insideTAU;
  *insideTAU = *insideTAU - 1;
  retval = *insideTAU;
#endif
  TAU_ASSERT(retval >= 0, "Thread has decremented the insideTAU counter past 0");
  std::atomic_signal_fence(std::memory_order_seq_cst);
#if defined(__GNUC__) || defined(__clang__)
  if (__atomic_load_n(&tau_memory_wrapper_active, __ATOMIC_ACQUIRE)) Tau_memory_wrapper_pop_suppress();
#else
  if (tau_memory_wrapper_active) Tau_memory_wrapper_pop_suppress();
#endif
  return retval;
}

extern "C" Profiler *TauInternal_CurrentProfiler(int tid) {
  Tau_thread_status_flags * flags;
  if (flag_cache != NULL && tid == flag_cache_tid) {
    flags = flag_cache;
  } else {
#ifndef TAU_WINDOWS
    flags = Tau_sampling_in_handler()
        ? getTauThreadFlagSignalSafe(tid)
        : &getTauThreadFlag(tid);
#else
    flags = &getTauThreadFlag(tid);
#endif
  }
  if (flags == NULL || flags->Tau_global_stackpos < 0 || flags->Tau_global_stack == NULL) {
    return NULL;
  }
  return &(flags->Tau_global_stack[flags->Tau_global_stackpos]);
}

extern "C" Profiler *TauInternal_ParentProfiler(int tid) {
  int pos = getTauThreadFlag(tid).Tau_global_stackpos-1;
  if (pos < 0) {
    return NULL;
  }
  return &(getTauThreadFlag(tid).Tau_global_stack[pos]);
}

extern "C" char *TauInternal_CurrentCallsiteTimerName(int tid) {
  if(TauInternal_CurrentProfiler(tid) != NULL)
    if(TauInternal_CurrentProfiler(tid)->ThisFunction != NULL)
      return TauInternal_CurrentProfiler(tid)->ThisFunction->Name;
  return NULL;
}

static void Tau_check_runtime_triggers(FunctionInfo *current_function) {
if (!current_function) {
    return;
  }
//printf("Name Check: %s\n",current_function->GetName());
/*if (strcmp(current_function->GetName(), "cycleTracking(MonteCarlo*) [{/home/wspear/Code/Quicksilver/src/main.cc} {139,0}]") == 0) {
	printf("TEST NAME MATCH! Calls: %ld\n",current_function->GetCalls(0));
	if(current_function->GetCalls(0)==2){
		printf("TEST DIS MATCH\n");
		Tau_exclude_function(current_function);
	}

	if(current_function->GetCalls(0)==8){
		printf("TEST EN MATCH");
                Tau_include_function(current_function);
        }
}*/
}
/*  // Get the values from our TauEnv functions.
  const char *disable_trigger = TauEnv_get_runtime_disable_trigger();
  const char *enable_trigger  = TauEnv_get_runtime_enable_trigger();

  if (!disable_trigger && !enable_trigger) {
    return;
  }

  const char *disable_target  = TauEnv_get_runtime_disable_target();
  const char *enable_target   = TauEnv_get_runtime_enable_target();

  // --- Handle DISABLE Logic ---
  if (disable_trigger && disable_target) {
    if (strcmp(current_function->GetName(), disable_trigger) == 0) {
      FunctionInfo *target_function = RtsLayer::getFunctionInfo(disable_target);
      if (target_function) {
        Tau_exclude_function(target_function);
        TAU_VERBOSE("TAU: Runtime trigger '%s' fired. Disabling event '%s'.\n",
                    disable_trigger, disable_target);
      }
    }
  }

  // --- Handle ENABLE Logic ---
  if (enable_trigger && enable_target) {
    if (strcmp(current_function->GetName(), enable_trigger) == 0) {
      FunctionInfo *target_function = RtsLayer::getFunctionInfo(enable_target);
      if (target_function) {
        Tau_enable_event(target_function);
        TAU_VERBOSE("TAU: Runtime trigger '%s' fired. Enabling event '%s'.\n",
                    enable_trigger, enable_target);
      }
    }
  }

*/
//}

//#define REPORT_ENTRY_EXIT 1
#ifdef REPORT_ENTRY_EXIT
///////////////////////////////////////////////////////////////////////////
static void reportEntryExit (bool entry, FunctionInfo *caller, int tid) {
    // Tau_global_stackpos starts at -1.
    int position = getTauThreadFlag(tid).Tau_global_stackpos + 1;
    // This function is called by Tau_stop_timer before the timer is popped
    if (!entry) position--;
    std::string tabs{""};
    if (position > 0) {
        std::string _tabs(position, ' ');
        tabs = _tabs;
    }
    static std::mutex mtx_;
    std::lock_guard<std::mutex> lck (mtx_);
    TAU_VERBOSE("%06u %03d %02d %s%s: %s\n", RtsLayer::getTid(), tid, position, tabs.c_str(),
        (entry ? "Entry" : "Exit "), caller->GetName());
    fflush(stderr);
    //Tau_print_simple_backtrace(tid);
}
#endif

///////////////////////////////////////////////////////////////////////////
/* Shared implementation for Tau_start_timer and Tau_resume_timer.
 * When resume=true the call count is NOT incremented (see Profiler::Start). */
static void Tau_start_timer_impl(void *functionInfo, int phase, int tid, bool resume) {
  FunctionInfo *fi = (FunctionInfo *) functionInfo;
#ifdef REPORT_ENTRY_EXIT
  if (!resume) reportEntryExit(true, fi, tid);
#endif

  // Don't start throttled timers
  if (fi && fi->IsThrottled()) return;
  if (Tau_global_getLightsOut()) return;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  // Hoist once: env_ebs_enabled is an init-time constant
  const int ebs_enabled = TauEnv_get_ebs_enabled();

#ifdef TAU_UNWIND
  /* Only capture the start address on a genuine entry, not a resume. */
  if (!resume && TauEnv_get_region_addresses()) {
    unsigned long unwound_addresses[TAU_SAMP_NUM_ADDRESSES];
    if(fi->StartAddr == 0) {
      int unwind_ret = Tau_unwind_unwindTauContext(tid, unwound_addresses);
      if(unwind_ret && unwound_addresses[0] >= 2) {
          fi->StartAddr = unwound_addresses[2];
      }
    }
  }
#endif

#ifndef TAU_WINDOWS
#ifndef _AIX
  if (ebs_enabled) {
    Tau_sampling_suspend(tid);
  }
#endif /* _AIX */
#endif

#ifdef TAU_TRACK_IDLE_THREADS
  if (!resume && tid != 0) {
    Tau_create_top_level_timer_if_necessary_task(tid);
  }
#endif

#ifdef TAU_EPILOG
  esd_enter(fi->GetFunctionId());
#ifndef TAU_WINDOWS
#ifndef _AIX
  if (TauEnv_get_ebs_enabled()) {
    Tau_sampling_resume(tid);
  }
#endif /* _AIX */
#endif /* TAU_WINDOWS */
  return;
#endif // TAU_EPILOG

#ifdef TAU_VAMPIRTRACE
  uint64_t TimeStamp = vt_pform_wtime();
#ifdef TAU_VAMPIRTRACE_5_12_API
  vt_enter(VT_CURRENT_THREAD, (uint64_t *) &TimeStamp, fi->GetFunctionId());
#else
  vt_enter((uint64_t *) &TimeStamp, fi->GetFunctionId());
#endif /* TAU_VAMPIRTRACE_5_12_API */
#ifndef TAU_WINDOWS
#ifndef _AIX
  if (TauEnv_get_ebs_enabled()) {
    Tau_sampling_resume(tid);
  }
#endif /* _AIX */
#endif /* TAU_WINDOWS */
  return;
#endif

#ifdef TAU_SCOREP
  SCOREP_Tau_EnterRegion(fi->GetFunctionId());
#endif

  Tau_thread_status_flags& flags = getTauThreadFlag(tid);

  flags.Tau_global_stackpos++; /* push */

  if (flags.Tau_global_stackpos >= flags.Tau_global_stackdepth) {
    int oldDepth = flags.Tau_global_stackdepth;
    int newDepth = oldDepth + STACK_DEPTH_INCREMENT;

    Profiler *newStack = (Profiler *) calloc(newDepth, sizeof(Profiler));
    if (oldDepth > 0) {
      memcpy(newStack, flags.Tau_global_stack, oldDepth*sizeof(Profiler));
    }
    TAU_VERBOSE("Growing stack: depth=%d, size=%ld\n", newDepth, newDepth*sizeof(Profiler));

    int tmpDepth=oldDepth;
    Profiler *fixP = &(newStack[oldDepth]);
    while(tmpDepth>0){
    	tmpDepth--;
    	fixP->ParentProfiler=&(newStack[tmpDepth]);
    	fixP=fixP->ParentProfiler;
    }

    free(flags.Tau_global_stack);

    flags.Tau_global_stack = newStack;
    flags.Tau_global_stackdepth = newDepth;
  }

  Profiler *p = &(flags.Tau_global_stack[flags.Tau_global_stackpos]);

  p->MyProfileGroup_ = fi->GetProfileGroup();
  p->ThisFunction = fi;
  p->needToRecordStop = 0;

#ifdef TAU_MPITRACE
  p->RecordEvent = false; /* by default, we don't record this event */
#endif /* TAU_MPITRACE */

#ifdef TAU_PROFILEPHASE
  if (phase) {
    p->SetPhase(true);
  } else {
    p->SetPhase(false);
  }
#endif /* TAU_PROFILEPHASE */

#ifdef TAU_DEPTH_LIMIT
  static int userspecifieddepth = TauEnv_get_depth_limit();
  int mydepth = flags.Tau_global_stackpos;
  if (mydepth >= userspecifieddepth) {
#ifndef TAU_WINDOWS
#ifndef _AIX
    if (ebs_enabled) {
      Tau_sampling_resume(tid);
    }
#endif /* _AIX */
#endif
    return;
  }
#endif /* TAU_DEPTH_LIMIT */

  /* Read heap usage before starting the timer so memory bookkeeping overhead
   * does not inflate user function timing and throttle decisions. */
  const bool trackHeap = TauEnv_get_track_memory_heap();
  double heapmem = 0.0;
  if (trackHeap) {
    heapmem = Tau_max_RSS();
  }

  /* Pre-set ParentProfiler so that the context-event calls below can correctly
   * traverse the call-path chain.  TauContextUserEvent::FormulateContextComparisonArray
   * walks current->ParentProfiler, which is not set until Profiler::Start_impl()
   * runs.  We set it here to the identical value Start_impl assigns as its very
   * first operation (TauInternal_ParentProfiler(tid) = &stack[stackpos-1]).
   * Start_impl's own assignment is idempotent — it will overwrite with the same
   * pointer.  The stack is not reallocated between this point and Start_impl's
   * entry, so the pointer is stable. */
  p->ParentProfiler = TauInternal_ParentProfiler(tid);

  /* Memory Profiling — emit context events BEFORE starting the clock so that
   * the mutex acquisition and map lookup inside TriggerEvent are not charged to
   * the application function's measured runtime or throttle per-call average. */
  if (trackHeap) {
    TAU_CONTEXT_EVENT(TheHeapMemoryEntryEvent(), heapmem);
    p->heapmem = heapmem;
  }

  if (TauEnv_get_track_memory_headroom()) {
    TAU_REGISTER_CONTEXT_EVENT(memEvent, "Memory Headroom Available (MB) at Entry");
    TAU_CONTEXT_EVENT(memEvent, Tau_estimate_free_memory());
  }

#ifdef TAU_PROFILEMEMORY
  p->ThisFunction->GetMemoryEvent()->TriggerEvent(Tau_max_RSS());
#endif /* TAU_PROFILEMEMORY */

#ifdef TAU_PROFILEHEADROOM
  p->ThisFunction->GetHeadroomEvent()->TriggerEvent(Tau_estimate_free_memory());
#endif /* TAU_PROFILEHEADROOM */

  if (resume) p->Resume(tid); else p->Start(tid);

#ifndef TAU_WINDOWS
#ifndef _AIX
  if (ebs_enabled) {
    Tau_sampling_resume(tid);
    if (TauEnv_get_ebs_unwind_depth() == 0) {
      Tau_sampling_event_start(tid, p->address);
    }
  }
#endif /* _AIX */
#endif
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_start_timer(void *functionInfo, int phase, int tid) {
  Tau_start_timer_impl(functionInfo, phase, tid, false);
}

///////////////////////////////////////////////////////////////////////////
/* Tau_resume_timer: like Tau_start_timer but does NOT increment the call
 * count.  Used by the OMPT layer to re-push function timers onto the stack
 * after an OpenMP task is resumed from suspension. */
extern "C" void Tau_resume_timer(void *functionInfo, int phase, int tid) {
  Tau_start_timer_impl(functionInfo, phase, tid, true);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_lite_start_timer(void *functionInfo, int phase)
{
  FunctionInfo *fi = (FunctionInfo *)functionInfo;
  // Don't start throttled timers
  if (fi->IsThrottled()) return;
  if (Tau_global_getLightsOut()) return;

  if (TauEnv_get_lite_enabled()) {
    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;

    int tid = RtsLayer::myThread();
    // Cache the per-thread flags reference once to avoid repeated TLS resolution.
    Tau_thread_status_flags& flags = getTauThreadFlag(tid);
    // move the stack pointer
    //printf("Incrementing stack pointer at 521 for tid:%d\n",tid);
    flags.Tau_global_stackpos++; /* push */
    Profiler *pp = TauInternal_ParentProfiler(tid);
    if (fi) {
      fi->IncrNumCalls(tid);    // increment number of calls
    }
    if (pp && pp->ThisFunction) {
      pp->ThisFunction->IncrNumSubrs(tid);    // increment parent's child calls
    }

    if (flags.Tau_global_stackpos >= flags.Tau_global_stackdepth) {
      int oldDepth = flags.Tau_global_stackdepth;
      int newDepth = oldDepth + STACK_DEPTH_INCREMENT;
      // Use calloc for zero-init consistency with Tau_start_timer.
      Profiler *newStack = (Profiler *)calloc(newDepth, sizeof(Profiler));
      if (oldDepth > 0) {
        memcpy(newStack, flags.Tau_global_stack, oldDepth * sizeof(Profiler));
      }
      // Fix up ParentProfiler pointers that now point into the freed old stack.
      // Without this fixup, every existing Profiler in the new stack has a
      // dangling ParentProfiler (same bug fixed in Tau_start_timer's realloc path).
      int tmpDepth = oldDepth;
      Profiler *fixP = &(newStack[oldDepth]);
      while (tmpDepth > 0) {
        tmpDepth--;
        fixP->ParentProfiler = &(newStack[tmpDepth]);
        fixP = fixP->ParentProfiler;
      }
      free(flags.Tau_global_stack);
      flags.Tau_global_stack = newStack;
      flags.Tau_global_stackdepth = newDepth;
      // Re-fetch pp: it pointed into the old (now freed) stack.
      pp = TauInternal_ParentProfiler(tid);
    }
    Profiler *p = &(flags.Tau_global_stack[flags.Tau_global_stackpos]);
    // Record metrics in reverse order so wall clock metrics are recorded after PAPI, etc.
    RtsLayer::getUSecD(tid, p->StartTime, 1);

    p->MyProfileGroup_ = fi->GetProfileGroup();
    p->ThisFunction = fi;
    p->ParentProfiler = pp;

    // if this function is not already on the callstack, put it
    if (fi->GetAlreadyOnStack(tid) == false) {
      p->AddInclFlag = true;
      fi->SetAlreadyOnStack(true, tid);
    } else {
      p->AddInclFlag = false;
    }

  } else {    // not lite - default
    Tau_start_timer(functionInfo, phase, Tau_get_thread());
  }
}





///////////////////////////////////////////////////////////////////////////
static void reportOverlap (FunctionInfo *stack, FunctionInfo *caller, int tid) {
    fprintf(stderr, "[%d:%d][%d:%d] TAU: Runtime overlap: found %s (%p) on the stack, but stop called on %s (%p)\n",
    RtsLayer::getPid(), RtsLayer::getTid(), RtsLayer::myNode(), RtsLayer::myThread(),
    stack->GetName(), stack, caller->GetName(), caller);
#if !defined(TAU_WINDOWS) && !defined(TAU_ANDROID) && !defined(_AIX) && !defined(TAU_NEC_SX)
    if(TauEnv_get_ebs_enabled()) {
        Tau_sampling_stop_sampling();
    }
    void* callstack[128];
    int i, frames = backtrace(callstack, 128);
    char** strs = backtrace_symbols(callstack, frames);
    for (i = 0; i < frames; ++i) {
        fprintf(stderr,"%s\n", strs[i]);
    }
    free(strs);
#endif
    fprintf(stderr,"Timer Stack:\n");
    int position = getTauThreadFlag(tid).Tau_global_stackpos; /* pop */
    while (position > 0) {
        auto profiler = &(getTauThreadFlag(tid).Tau_global_stack[position]);
        auto fi = profiler->ThisFunction;
        fprintf(stderr,"%s\n", fi->GetName());
        position--;
     }
	 abort();
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_stop_timer(void *function_info, int tid ) {
  FunctionInfo *fi = (FunctionInfo *) function_info;
#ifdef REPORT_ENTRY_EXIT
  reportEntryExit(false, fi, tid);
#endif

  // Don't stop throttled timers
  if (fi->IsThrottled()) return;
  //if (Tau_global_getLightsOut()) return;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  const int ebs_enabled = TauEnv_get_ebs_enabled();

#ifdef TAU_UNWIND
  if(TauEnv_get_region_addresses()) {
    unsigned long unwound_addresses[TAU_SAMP_NUM_ADDRESSES];
    if(fi->StopAddr == 0) {
      int unwind_ret = Tau_unwind_unwindTauContext(tid, unwound_addresses);
      if(unwind_ret && unwound_addresses[0] >= 2) {
          fi->StopAddr = unwound_addresses[2];
      }
    }
  }
#endif

  double currentHeap = 0.0;
  bool enableHeapTracking;

  Profiler *profiler;
#ifndef TAU_WINDOWS
#ifndef _AIX
  if (ebs_enabled) {
    Tau_sampling_suspend(tid);
  }
#endif /* _AIX */
#endif

  /********************************************************************************/
  /*** Extras ***/
  /********************************************************************************/

  /*** Memory Profiling ***/
  enableHeapTracking = TauEnv_get_track_memory_heap();

  /* NOTE: The headroom-at-exit context event has been moved to AFTER
   * profiler->Stop() (see below) so its Tau_estimate_free_memory() syscall and
   * TriggerEvent mutex/map overhead are not charged to the measured function. */

  /********************************************************************************/
  /*** Extras ***/
  /********************************************************************************/


#ifdef TAU_EPILOG
  esd_exit(fi->GetFunctionId());
#ifndef TAU_WINDOWS
#ifndef _AIX
    if (TauEnv_get_ebs_enabled()) {
      Tau_sampling_resume(tid);
    }
#endif /* _AIX */
#endif
  return;
#endif

#ifdef TAU_VAMPIRTRACE
  uint64_t TimeStamp = vt_pform_wtime();

#ifdef TAU_VAMPIRTRACE_5_12_API
  vt_exit(VT_CURRENT_THREAD, (uint64_t *)&TimeStamp);
#else
  vt_exit((uint64_t *)&TimeStamp);
#endif /* TAU_VAMPIRTRACE_5_12_API */

#ifndef TAU_WINDOWS
#ifndef _AIX
    if (TauEnv_get_ebs_enabled()) {
      Tau_sampling_resume(tid);
    }
#endif /* _AIX */
#endif
  return;
#endif

#ifdef TAU_SCOREP
  SCOREP_Tau_ExitRegion(fi->GetFunctionId());
#endif

  // Cache the per-thread flags reference once (see getTauThreadFlag caching rationale in start_timer)
  Tau_thread_status_flags& flags = getTauThreadFlag(tid);

  if (flags.Tau_global_stackpos < 0) {
#ifndef TAU_WINDOWS
#ifndef _AIX
    if (ebs_enabled) {
      Tau_sampling_resume(tid);
    }
#endif /* _AIX */
#endif
    return;
  }

  profiler = &(flags.Tau_global_stack[flags.Tau_global_stackpos]);

  /* Check for overlapping timers */
  while (profiler->ThisFunction != fi) {
    /* We might have an inconsistent stack because of throttling. If one thread
     * throttles a routine while it is on the top of the stack of another thread
     * it will remain there until a stop is called on its parent. Check for this
     * condition before printing a overlap error message. */
    if (profiler->ThisFunction->IsThrottled()) {
      profiler->Stop();
      flags.Tau_global_stackpos--; /* pop */
      profiler = &(flags.Tau_global_stack[flags.Tau_global_stackpos]);
    } else {
#ifdef __PIN__ /* PIN can't resolve exits very well - it is not guaranteed */
      TAU_VERBOSE("[%d:%d] PIN: Stopping %s instead of %s\n", RtsLayer::myNode(), RtsLayer::myThread(), profiler->ThisFunction->GetName(), fi->GetName());
      TAU_VERBOSE("[%d:%d] PIN: %s return not found by PIN, stopping it instead of %s\n", RtsLayer::myNode(), RtsLayer::myThread(), profiler->ThisFunction->GetName(), fi->GetName());
      profiler->ThisFunction->SetType("[IGNORE - Return not found by PIN]");
      profiler->Stop();
      flags.Tau_global_stackpos--; /* pop */
      profiler = &(flags.Tau_global_stack[flags.Tau_global_stackpos]);
#else
      reportOverlap(profiler->ThisFunction, fi, tid);
#endif
    }
  }

#ifdef TAU_DEPTH_LIMIT
  static int userspecifieddepth = TauEnv_get_depth_limit();
  int mydepth = flags.Tau_global_stackpos;
  if (mydepth >= userspecifieddepth) {
    flags.Tau_global_stackpos--; /* pop */
#ifndef TAU_WINDOWS
#ifndef _AIX
    if (ebs_enabled) {
      Tau_sampling_resume(tid);
    }
#endif /* _AIX */
#endif
    return;
  }
#endif /* TAU_DEPTH_LIMIT */

  profiler->Stop(tid);

  /* Perform heap sampling after stopping the timer so this bookkeeping is not
   * charged to the application function's measured runtime. */
  if (enableHeapTracking) {
    currentHeap = Tau_max_RSS();
    TAU_CONTEXT_EVENT(TheHeapMemoryExitEvent(), currentHeap);
    if (profiler->heapmem) {
      double oldheap = profiler->heapmem;
      double difference = currentHeap - oldheap;
      if (difference > 0) {
        TAU_CONTEXT_EVENT(TheHeapMemoryIncreaseEvent(), difference);
      } else if (difference < 0) {
        TAU_CONTEXT_EVENT(TheHeapMemoryDecreaseEvent(), -difference);
      }
    }
  }

  /* Emit the headroom-at-exit context event after stopping the clock so its
   * Tau_estimate_free_memory() syscall and TriggerEvent mutex/map overhead are
   * not charged to the measured function.  The function is still on the profiler
   * stack (stackpos has not been decremented yet), so context attribution is
   * identical to the original placement before profiler->Stop(). */
  if (TauEnv_get_track_memory_headroom()) {
    TAU_REGISTER_CONTEXT_EVENT(memEvent, "Memory Headroom Available (MB) at Exit");
    TAU_CONTEXT_EVENT(memEvent, Tau_estimate_free_memory());
  }

  flags.Tau_global_stackpos--;

#ifndef TAU_WINDOWS
#ifndef _AIX
  if (ebs_enabled) {
    Tau_sampling_resume(tid);
  }
#endif /* _AIX */
#endif
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_lite_stop_timer(void *function_info)
{
  FunctionInfo *fi = (FunctionInfo *)function_info;
  // Don't stop throttled timers
  if (fi->IsThrottled()) {
      //...unless it is already on the stack.
      Profiler *profiler;
      int tid = RtsLayer::myThread();
      profiler = (Profiler *)&(getTauThreadFlag(tid).Tau_global_stack[getTauThreadFlag(tid).Tau_global_stackpos]);
      // if this timer isn't on the top of the stack, stop it.
      if (profiler && profiler->ThisFunction != fi) {
          return;
      }
  }
  if (Tau_global_getLightsOut()) return;

  if (TauEnv_get_lite_enabled()) {
    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;

    int tid = RtsLayer::myThread();
    double timeStamp[TAU_MAX_COUNTERS] = { 0 };
    double delta[TAU_MAX_COUNTERS] = { 0 };
    RtsLayer::getUSecD(tid, timeStamp);

    Profiler *profiler;
    profiler = (Profiler *)&(getTauThreadFlag(tid).Tau_global_stack[getTauThreadFlag(tid).Tau_global_stackpos]);

    for (int k = 0; k < Tau_Global_numCounters; k++) {
      delta[k] = timeStamp[k] - profiler->StartTime[k];
    }

    if (profiler && profiler->ThisFunction != fi) { /* Check for overlapping timers */
      reportOverlap(profiler->ThisFunction, fi, tid);
    }
    if (profiler && profiler->AddInclFlag == true) {
      fi->SetAlreadyOnStack(false, tid);    // while exiting
      fi->AddInclTime(delta, tid);    // ok to add both excl and incl times
    } else {
      //printf("Couldn't add incl time: profiler= %p, profiler->AddInclFlag=%d\n", profiler, profiler->AddInclFlag);
    }
    fi->AddExclTime(delta, tid);
    Profiler *pp = TauInternal_ParentProfiler(tid);

    if (pp) {
      pp->ThisFunction->ExcludeTime(delta, tid);
    } else {
      //printf("Tau_lite_stop: parent profiler = 0x0: Function name = %s, StoreData?\n", fi->GetName());
      TauProfiler_StoreData(tid);
    }
    getTauThreadFlag(tid).Tau_global_stackpos--; /* pop */
  } else {
    Tau_stop_timer(function_info, Tau_get_thread());
  }
}

extern "C" Profiler * Tau_get_current_profiler(void) {
    int tid = RtsLayer::myThread();
    return &(getTauThreadFlag(tid).Tau_global_stack[getTauThreadFlag(tid).Tau_global_stackpos]);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_stop_current_timer_task(int tid)
{
  if (getTauThreadFlag(tid).Tau_global_stackpos >= 0) {
    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;

    Profiler * profiler = &(getTauThreadFlag(tid).Tau_global_stack[getTauThreadFlag(tid).Tau_global_stackpos]);
    /* We might have an inconstant stack because of throttling. If one thread
     * throttles a routine while it is on the top of the stack of another thread
     * it will remain there until a stop is called on its parent. Check for this
     * condition before printing a overlap error message. */
    while (!(profiler->ThisFunction->GetProfileGroup() & RtsLayer::TheProfileMask()) &&
            (getTauThreadFlag(tid).Tau_global_stackpos >= 0))
    {
      profiler->Stop();
      getTauThreadFlag(tid).Tau_global_stackpos--; /* pop */
      profiler = &(getTauThreadFlag(tid).Tau_global_stack[getTauThreadFlag(tid).Tau_global_stackpos]);
    }

    FunctionInfo * functionInfo = profiler->ThisFunction;
    Tau_stop_timer(functionInfo, tid);
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_stop_current_timer()
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  Tau_stop_current_timer_task(RtsLayer::myThread());
}

///////////////////////////////////////////////////////////////////////////

extern "C" int Tau_show_profiles()
{
  int num_threads = 0;
  {
    std::lock_guard<std::mutex> guard(CAPIVectorMutex);
    num_threads = (int)TheCAPIThreadList().size();
  }
  for (int tid = 0; tid < num_threads; ++tid) {
    int pos = getTauThreadFlag(tid).Tau_global_stackpos;
    while (pos >= 0) {
      Profiler * p = &(getTauThreadFlag(tid).Tau_global_stack[pos]);
      TAU_VERBOSE(" *** Alfred Profile (%d:%d:%d) :  %s\n", Tau_get_node(), tid, pos, p->ThisFunction->Name);
      pos--;
    }
  }

  return 0;
}

/* Used by SOS plugin to start all currently running timers
 * because "tracing" is not enabled until after some timers
 * are started. */
extern Profiler * Tau_get_timer_at_stack_depth(int pos) {
    return &(getTauThreadFlag(RtsLayer::myThread()).Tau_global_stack[pos]);
}

extern Profiler * Tau_get_timer_at_stack_depth_task(int pos, int tid) {
    return &(getTauThreadFlag(tid).Tau_global_stack[pos]);
}

extern "C" void Tau_stop_all_timers(int tid)
{
  TauInternalFunctionGuard protects_this_function;
  // prevent this thread from coming entering twice (from exit and from stop)
  static thread_local bool in_here{false};
  if (in_here) return;
  in_here = true;
  /* Thread 0 can stop other threads' timers, and they could try to do
     the same thing at the same time. So lock. */
  static std::mutex mtx;
  std::lock_guard<std::mutex> lck (mtx);

  //Make sure even throttled routines are stopped.
  while (getTauThreadFlag(tid).Tau_global_stackpos >= 0) {
    int stackpos = getTauThreadFlag(tid).Tau_global_stackpos;
    Profiler * p = getTauThreadFlag(tid).Tau_global_stack + stackpos;
    Tau_stop_timer(p->ThisFunction, tid);
    // Make sure the stack is shrinking
    // Throttling in multi-thread is very goofy right now so this can happen
    if (getTauThreadFlag(tid).Tau_global_stackpos == stackpos) {
      getTauThreadFlag(tid).Tau_global_stackpos--;
    }
  }
  in_here = false;
}


#ifdef TAU_TRACK_IDLE_THREADS
//Prevent Profile::Stop from internally stopping all threads when using OpenMP
//if TAU is already closing all threads
static bool thread_local tauStoppingAllThreads = false;

//Prevent Profile::Stop from internally stopping all threads when using OpenMP
//if TAU is already closing all threads
extern "C" bool Tau_check_Stopping_All_Threads(){
        return tauStoppingAllThreads;
}

#endif /* TAU_TRACK_IDLE_THREADS */


inline void Tau_profile_exit_threads(int begin_index)
{
  if(!TheSafeToDumpData()) {
    return;
  }
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  // Stop the collector API. The main thread may exit with running
  // worker threads. When those threads try to exit, they will
  // try to stop timers that aren't running.
#ifdef TAU_OPENMP
  //Tau_disable_collector_api();
#endif

//Prevent Profile::Stop from internally stopping all threads when using OpenMP
//if TAU is already closing all threads

#ifdef TAU_TRACK_IDLE_THREADS
  if(begin_index == 0)
      tauStoppingAllThreads = true;
#endif /* TAU_TRACK_IDLE_THREADS */
#ifdef TAU_ANDROID
  bool su = JNIThreadLayer::IsMgmtThread();
#endif

   int num_threads = 0;
   {
     std::lock_guard<std::mutex> guard(CAPIVectorMutex);
     num_threads = (int)TheCAPIThreadList().size();
   }
   for (int tid = num_threads - 1; tid >= begin_index; --tid) {
#ifdef TAU_ANDROID
    if (su) {
      JNIThreadLayer::SuThread(tid);
    }
#endif
    Tau_stop_all_timers(tid);
  }
}

extern "C" void Tau_profile_exit_most_threads()
{
  Tau_profile_exit_threads(1);
  // DO NOT call Tau_shutdown() - thread 0 is still active
}

extern "C" void Tau_profile_exit_all_threads()
{
  /* Set up an atomic flag to make sure we only do this once,
   * as it gets called from many, many destructors. */
  static std::atomic<bool> done{false};
  if (done.exchange(true, std::memory_order_acq_rel)) { return; }
  // Guard teardown work (GPU flush, timer exit, shutdown) when entered
  // directly from atexit or Comp_gnu::runOnExit outside Tau_destructor_trigger.
  TauInternalFunctionGuard protects_this_function;
  // because this function gets called from the preload shutdown (static
  // global destructor) make sure CUPTI processing is finished.
  Tau_flush_gpu_activity();
  Tau_profile_exit_threads(0);
  Tau_shutdown();
}


extern "C" void Tau_profile_exit()
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  int tid = RtsLayer::myThread();
  Tau_stop_all_timers(tid);
  if (tid == 0) {
    Tau_shutdown();
  }
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_exit(const char * msg) {
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  /*Invoke plugins only if both plugin path and plugins are specified
  *    *Do this first, because the plugin can write TAU_METADATA as recommendations to the user*/
  if(Tau_plugins_enabled.function_finalize) {
    Tau_plugin_event_function_finalize_data_t plugin_data;
    plugin_data.junk = -1;
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_FUNCTION_FINALIZE, "*", &plugin_data);
  }

#if defined(TAU_CUPTI) || defined(TAU_ENABLE_ROCM) || defined(TAU_JULIA)
  Tau_profile_exit_all_threads();
#elif defined(TAU_OPENMP)
  Tau_profile_exit_most_threads();
#else
  Tau_profile_exit();
#endif

#ifdef TAUKTAU
  KtauProfiler::PutKtauProfiler();
#endif /* TAUKTAU */

#ifdef RENCI_STFF
  RenciSTFF::cleanup();
#endif // RENCI_STFF
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_init_ref(int* argc, char ***argv) {
  TauInternalFunctionGuard protects_this_function;
  RtsLayer::ProfileInit(*argc, *argv);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_init(int argc, char **argv) {
  TauInternalFunctionGuard protects_this_function;
  RtsLayer::ProfileInit(argc, argv);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_post_init(void) {
  /*Invoke plugins only if both plugin path and plugins are specified*/
  if(Tau_plugins_enabled.post_init) {
    Tau_plugin_event_post_init_data_t plugin_data;
    plugin_data.tid = Tau_get_thread();
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_POST_INIT, "*", &plugin_data);
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_node(int node) {
  TauInternalFunctionGuard protects_this_function;
  if (node >= 0) TheSafeToDumpData()=1;
  RtsLayer::setMyNode(node);
  atexit(Tau_destructor_trigger);
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_get_node(void) {
  TauInternalFunctionGuard protects_this_function;
  return RtsLayer::myNode();
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_context(int context) {
  TauInternalFunctionGuard protects_this_function;
  RtsLayer::setMyContext(context);
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_get_context(void) {
  TauInternalFunctionGuard protects_this_function;
  return RtsLayer::myContext();
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_thread(int threadId) {
  // Placeholder, probably shouldn't be a legal operation
  // Recommend we deprecate TAU_SET_THREAD
  cerr << "TAU: ERROR: Unsafe and deprecated call to TAU_SET_THREAD!" << endl;
}

/* Helper functions for fixing threading */

/* Forward declaration */
extern "C" void Tau_create_top_level_timer_if_necessary_task(int tid);

#if (!defined(TAU_WINDOWS))
#ifdef __APPLE__
/* SYS_gettid doesn't work on stupid OSX, so we'll fake it. All we really want
   to know is whether this is the main thread (thread 0) or not. If it is, its
   thread ID will match the process ID. Unfortunately, using the
   pthread_threadid_np call on apple doesn't work either. */
long tau_gettid(void) {
    static std::atomic<long> threads{0};
    static thread_local long me{threads++};
    long pid = getpid();
    return pid+me;
}
#else
#include <sys/syscall.h>
#define tau_gettid() syscall(SYS_gettid)
#endif
bool validate_thread() {
    long pid = getpid();
    long tid = tau_gettid();
    int tau_tid = RtsLayer::myThread();
    if (tau_tid == 0 && pid != tid) {
        TAU_VERBOSE("Registering thread! %ld != %ld, so need new thread\n", pid, tid);
        Tau_register_thread();
        /* Task variant takes tid directly and does not call 
        Tau_get_thread(). Avoids recursive initialization loop. */
        Tau_create_top_level_timer_if_necessary_task(RtsLayer::myThread());
    }
    return true;
}
#else
bool validate_thread() {return false;} // do nothing
#endif

//////////////////////////////////////////////////////////////////////
extern "C" int Tau_get_thread(void) {
  TauInternalFunctionGuard protects_this_function;
  thread_local static bool do_once = validate_thread();
  return RtsLayer::myThread();
}

#ifdef TAU_CUPTI
class cupti_buffer_tracking {
public:
    cupti_buffer_tracking() {
        created = 0;
        processed = 0;
    }
    int open_buffers(void) {
        return created - processed;
    }
    int created;
    int processed;
};

cupti_buffer_tracking& Tau_get_cupti_buffer_tracker(void) {
    static cupti_buffer_tracking tracker;
    return tracker;
}

void Tau_cupti_buffer_created(void) {
    Tau_get_cupti_buffer_tracker().created++;
    //printf("BUFFERS! Created: %d, processed: %d\n", Tau_get_cupti_buffer_tracker().created, Tau_get_cupti_buffer_tracker().processed);
    //fflush(stdout);
}

void Tau_cupti_buffer_processed(void) {
    Tau_get_cupti_buffer_tracker().processed++;
    //printf("BUFFERS! Created: %d, processed: %d\n", Tau_get_cupti_buffer_tracker().created, Tau_get_cupti_buffer_tracker().processed);
    //fflush(stdout);
}
#endif //TAU_CUPTI

#ifdef TAU_ENABLE_ROCTRACER
extern void Tau_roctracer_flush_tracing(void);
#endif /* TAU_ENABLE_ROCTRACER */

#if defined(TAU_ENABLE_ROCPROFILER) || defined(TAU_ENABLE_ROCPROFILERV2)
extern void Tau_rocprofiler_pool_flush(void);
#endif

#if defined(TAU_ENABLE_ROCPROFILERSDK)
extern void Tau_rocprofsdk_flush(void);
#endif

#ifdef TAU_USE_OMPT_5_0
extern void Tau_ompt_flush_trace(void);
#endif

#ifdef TAU_LEVEL_ZERO_FLUSH
extern void Tau_L0new_flush(void);
#endif


#if defined(TAU_ENABLE_ROCM) && !defined(TAU_ENABLE_ROCPROFILERSDK)
extern void TauFlushRocmEventsIfNecessary(void);
#endif /* TAU_ENABLE_ROCM && !TAU_ENABLE_ROCPROFILERSDK*/


extern "C" void Tau_flush_gpu_activity(void) {
   TAU_VERBOSE("TAU: flushing asynchronous GPU events...\n");
#ifdef TAU_CUPTI
    static bool did_once = false;
    if (RtsLayer::myThread() != 0) return;
    if (Tau_init_check_initialized() &&
        !Tau_global_getLightsOut()) {
        if (Tau_get_cupti_buffer_tracker().created > Tau_get_cupti_buffer_tracker().processed) {
            if (RtsLayer::myNode() == 0) {
                if (did_once) {
                    TAU_VERBOSE("TAU: ...still flushing asynchronous CUDA events...\n");
                } else {
                    TAU_VERBOSE("TAU: flushing asynchronous CUDA events...\n");
                    did_once = true;
                }
            }
            cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_NONE);
        }
    }
#ifdef TAU_CUPTIPC
    if(TauEnv_get_tauCuptiPC())
    {
      cupti_pcsampling_exit();
    }
#endif //TAU_CUPTIPC
#endif //TAU_CUPTI
#if defined(TAU_ENABLE_ROCPROFILER) || defined(TAU_ENABLE_ROCPROFILERV2)
   Tau_rocprofiler_pool_flush();
#endif
#if defined(TAU_ENABLE_ROCPROFILERSDK)
   Tau_rocprofsdk_flush();
#endif
#ifdef TAU_ENABLE_ROCTRACER
   TAU_VERBOSE("TAU: flushing asynchronous ROCM/HIP events...\n");
   Tau_roctracer_flush_tracing();
#endif /* TAU_ENABLE_ROCTRACER */
#if defined(TAU_ENABLE_ROCM) && !defined(TAU_ENABLE_ROCPROFILERSDK)
  TauFlushRocmEventsIfNecessary();
#endif /* TAU_ENABLE_ROCM && !TAU_ENABLE_ROCPROFILERSDK*/
#ifdef TAU_USE_OMPT_5_0
   Tau_ompt_flush_trace();
#endif
#ifdef TAU_LEVEL_ZERO_FLUSH
  Tau_L0new_flush();
#endif
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_dump(void) {
  TauInternalFunctionGuard protects_this_function;

  Tau_flush_gpu_activity();
  /*Invoke plugins only if both plugin path and plugins are specified*/
  if(Tau_plugins_enabled.dump) {
    Tau_plugin_event_dump_data_t plugin_data;
    plugin_data.tid = RtsLayer::myThread();
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_DUMP, "*", &plugin_data);
  } else {
    TauProfiler_DumpData();
  }

  return 0;
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_invoke_plugin_phase_entry(void *functionInfo) {
  TauInternalFunctionGuard protects_this_function;
  FunctionInfo *fi = (FunctionInfo *) functionInfo;

  if(Tau_plugins_enabled.phase_entry) {
    Tau_plugin_event_phase_entry_data_t plugin_data;
    plugin_data.phase_name = fi->GetName();
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_PHASE_ENTRY, fi->GetName(), &plugin_data);
  }

  return 0;

}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_invoke_plugin_phase_exit(void *functionInfo) {
  TauInternalFunctionGuard protects_this_function;
  FunctionInfo *fi = (FunctionInfo *) functionInfo;

  if(Tau_plugins_enabled.phase_exit) {
    Tau_plugin_event_phase_exit_data_t plugin_data;
    plugin_data.phase_name = fi->GetName();
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_PHASE_EXIT, fi->GetName(), &plugin_data);
  }

  return 0;

}

/* Plugin API */
extern "C" size_t Tau_create_trigger(const char *name) {
  static size_t trigger_counter = 0;
  TauInternalFunctionGuard protects_this_function;

  static std::mutex mtx;
  std::lock_guard<std::mutex> lck (mtx);
  size_t retval =  trigger_counter;
  trigger_counter++;

  return retval;
}

extern "C" void Tau_trigger(size_t id, void * data) {
  TauInternalFunctionGuard protects_this_function;
  Tau_util_invoke_callbacks_for_trigger_event(TAU_PLUGIN_EVENT_TRIGGER, id, data);
}

/* This mutex is used to control access to the plugin triggers */
std::mutex & TriggerMutex() {
  static std::mutex mtx;
  return mtx;
}

extern "C" void Tau_enable_plugin_for_specific_event(int ev, const char *name, unsigned int id)
{
  TauInternalFunctionGuard protects_this_function;
  size_t hash = Tau_util_return_hash_of_string(name);
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].insert(id);
  if(plugins_for_ompt_event[ev].is_ompt())
    plugins_for_ompt_event[ev].insert(id);

}

extern "C" void Tau_disable_plugin_for_specific_event(int ev, const char *name, unsigned int id)
{
  TauInternalFunctionGuard protects_this_function;
  size_t hash = Tau_util_return_hash_of_string(name);
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].erase(id);
  if(plugins_for_ompt_event[ev].is_ompt())
    plugins_for_ompt_event[ev].erase(id);

}

extern "C" void Tau_disable_all_plugins_for_specific_event(int ev, const char *name)
{
  TauInternalFunctionGuard protects_this_function;
  size_t hash = Tau_util_return_hash_of_string(name);
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].clear();
  if(plugins_for_ompt_event[ev].is_ompt())
    plugins_for_ompt_event[ev].clear();
}

extern "C" void Tau_enable_all_plugins_for_specific_event(int ev, const char *name)
{
  TauInternalFunctionGuard protects_this_function;
  size_t hash = Tau_util_return_hash_of_string(name);
  PluginKey key(ev, hash);

  std::lock_guard<std::mutex> lck (TriggerMutex());
  for(unsigned int i = 0 ; i < plugin_id_counter; i++) {
    Tau_get_plugins_for_named_specific_event()[key].insert(i);
  }

  if(plugins_for_ompt_event[ev].is_ompt()) {
    for(unsigned int i = 0 ; i < plugin_id_counter; i++) {
        plugins_for_ompt_event[ev].insert(i);
    }
  }

}

extern "C" void Tau_enable_plugin_for_trigger_event(int ev, size_t hash, unsigned int id)
{
  TauInternalFunctionGuard protects_this_function;
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].insert(id);

}

extern "C" void Tau_disable_plugin_for_trigger_event(int ev, size_t hash, unsigned int id)
{
  TauInternalFunctionGuard protects_this_function;
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].erase(id);

}

extern "C" void Tau_disable_all_plugins_for_trigger_event(int ev, size_t hash)
{
  TauInternalFunctionGuard protects_this_function;
  PluginKey key(ev, hash);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  Tau_get_plugins_for_named_specific_event()[key].clear();
}

extern "C" void Tau_enable_all_plugins_for_trigger_event(int ev, size_t hash)
{
  TauInternalFunctionGuard protects_this_function;
  PluginKey key(ev, hash);

  std::lock_guard<std::mutex> lck (TriggerMutex());
  for(unsigned int i = 0 ; i < plugin_id_counter; i++) {
    Tau_get_plugins_for_named_specific_event()[key].insert(i);
  }
}

extern "C" void Tau_add_regex(const char * r)
{
  TauInternalFunctionGuard protects_this_function;
  std::string s(r);
  std::lock_guard<std::mutex> lck (TriggerMutex());
  regex_list.push_back(s);
}

/* Plugin API */

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_dump_prefix(const char *prefix) {
  TauInternalFunctionGuard protects_this_function;
  for (int i = 0 ; i < RtsLayer::getTotalThreads() ; i++)
    TauProfiler_DumpData(false, i, prefix);
  return 0;
}

extern x_uint64 TauTraceGetTimeStamp(int tid);

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_get_current_stack_depth(int tid) {
  return getTauThreadFlag(tid).Tau_global_stackpos;
}
///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_dump_callpaths() {
  TauInternalFunctionGuard protects_this_function;

  int tid;
  long pos;
  int pid = RtsLayer::myNode();

  const char *dirname = TauEnv_get_profiledir();

  //Create temp write to file.
  char filename[1024];
  snprintf(filename, sizeof(filename), "%s/callpaths.%d",dirname, pid);

  FILE* fp;
  if ((fp = fopen (filename, "a+")) == NULL) {
    char errormsg[1064];
    snprintf(errormsg, sizeof(errormsg), "Error: Could not create %s",filename);
    perror(errormsg);
    return 1;
  }

  fprintf(fp, "Thread\tStack\tCalls\tIncl.\tExcl.\tName\tTimestamp:\t%llu\n", TauTraceGetTimeStamp(0));
  for (tid = 0 ; tid < RtsLayer::getTotalThreads() ; tid++) {
    pos = getTauThreadFlag(tid).Tau_global_stackpos;
	TauProfiler_updateIntermediateStatistics(tid);
    while (pos >= 0) {
	  Profiler profiler = getTauThreadFlag(tid).Tau_global_stack[pos];
	  FunctionInfo *fi = profiler.ThisFunction;
      fprintf(fp, "%d\t%ld\t%ld\t%.f\t%.f\t\"%s\"\n", tid, pos, fi->GetCalls(tid), fi->getDumpInclusiveValues(tid)[0], fi->getDumpExclusiveValues(tid)[0], fi->Name);
      pos--;
    }
  }

  fclose(fp);
  return 0;
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_dump_prefix_task(const char *prefix, int taskid) {
  TauInternalFunctionGuard protects_this_function;
  TauProfiler_DumpData(false, taskid, prefix);
  return 0;
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_dump_incr(void) {
  TauInternalFunctionGuard protects_this_function;
  TauProfiler_DumpData(true);
  return 0;
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_purge(void) {
  TauProfiler_PurgeData();
}

extern "C" void Tau_the_function_list(const char ***functionList, int *num) {
  TauProfiler_theFunctionList(functionList, num);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_dump_function_names() {
  TauProfiler_dumpFunctionNames();
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_counter_names(const char ***counterList, int *num) {
  TauProfiler_theCounterList(counterList, num);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_function_values(const char **inFuncs, int numOfFuncs,
					double ***counterExclusiveValues,
					double ***counterInclusiveValues,
					int **numOfCalls, int **numOfSubRoutines,
					const char ***counterNames, int *numOfCounters) {
  TauProfiler_getFunctionValues(inFuncs,numOfFuncs,counterExclusiveValues,counterInclusiveValues,
				numOfCalls,numOfSubRoutines,counterNames,numOfCounters);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_event_names(const char ***eventList, int *num) {
  TauProfiler_getUserEventList(eventList, num);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_event_vals(const char **inUserEvents, int numUserEvents,
				  int **numEvents, double **max, double **min,
				  double **mean, double **sumSqr) {
  TauProfiler_getUserEventValues(inUserEvents, numUserEvents, numEvents, max, min,
				 mean, sumSqr);
}



///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_dump_function_values(const char **functionList, int num) {
  TauProfiler_dumpFunctionValues(functionList,num);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_dump_function_values_incr(const char **functionList, int num) {
  TauProfiler_dumpFunctionValues(functionList,num,true);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_register_thread(void) {
//#if defined(PTHREADS)
  if (RtsLayer::myNode() != -1) {
    int tmp = RtsLayer::RegisterThread();
    TAU_VERBOSE("[TauCAPI]: Tau_register_thread, mynode %d, tid %d of %d\n", RtsLayer::myNode(), RtsLayer::myThread(), tmp);
  }
  else {
    TAU_VERBOSE("[TauCAPI]: Tau_register_thread, do not register thread, mynode %i, tid %i\n", RtsLayer::myNode(), RtsLayer::getTid());
  }

// #else
//   RtsLayer::RegisterThread();
// #endif
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_register_fork(int nodeid, enum TauFork_t opcode) {
  RtsLayer::RegisterFork(nodeid, opcode);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_enable_instrumentation(void) {
  TauEnv_set_active_profiling(1);
  RtsLayer::TheEnableInstrumentation() = true;
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_disable_instrumentation(void) {
  TauEnv_set_active_profiling(1);
  RtsLayer::TheEnableInstrumentation() = false;
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_shutdown(void) {
  TAU_VERBOSE("Tau_shutdown!\n");
  Tau_memory_wrapper_disable();
  if (!TheUsingCompInst()) {
    RtsLayer::TheShutdown() = true;
    RtsLayer::TheEnableInstrumentation() = false;
  }
}


///////////////////////////////////////////////////////////////////////////
extern "C" TauGroup_t Tau_enable_group_name(char const * group) {
  return RtsLayer::enableProfileGroupName(group);
}


///////////////////////////////////////////////////////////////////////////
extern "C" TauGroup_t Tau_disable_group_name(char const * group) {
  return RtsLayer::disableProfileGroupName(group);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_profile_set_group_name(void *ptr, const char *groupname) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  f->SetPrimaryGroupName(groupname);
}

extern "C" void Tau_profile_set_name(void *ptr, const char *name) {
  TauInternalFunctionGuard protects_this_function;
  FunctionInfo *f = (FunctionInfo*)ptr;
  f->Name = strdup(name);
}

extern "C" void Tau_profile_set_type(void *ptr, const char *type) {
  TauInternalFunctionGuard protects_this_function;
  FunctionInfo *f = (FunctionInfo*)ptr;
  f->Type = strdup(type);
}

extern "C" void Tau_profile_set_group(void *ptr, TauGroup_t group) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  f->SetProfileGroup(group);
}

extern "C" const char *Tau_profile_get_group_name(void *ptr) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  return f->GroupName;
}

extern "C" const char *Tau_profile_get_name(void *ptr) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  return f->Name;
}

extern "C" const char *Tau_profile_get_type(void *ptr) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  return f->Type;
}

extern "C" TauGroup_t Tau_profile_get_group(void *ptr) {
  FunctionInfo *f = (FunctionInfo*)ptr;
  return f->GetProfileGroup();
}

///////////////////////////////////////////////////////////////////////////
extern "C" TauGroup_t Tau_get_profile_group(char * group) {
  return RtsLayer::getProfileGroup(group);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_enable_group(TauGroup_t group) {
  TauEnv_set_active_profiling(1);
  RtsLayer::enableProfileGroup(group);
}


///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_disable_group(TauGroup_t group) {
  TauEnv_set_active_profiling(1);
  RtsLayer::disableProfileGroup(group);
}


///////////////////////////////////////////////////////////////////////////
extern "C" TauGroup_t Tau_enable_all_groups(void) {
  TauEnv_set_active_profiling(1);
  return RtsLayer::enableAllGroups();
}


///////////////////////////////////////////////////////////////////////////
extern "C" TauGroup_t Tau_disable_all_groups(void) {
  TauEnv_set_active_profiling(1);
  return RtsLayer::disableAllGroups();
}

///////////////////////////////////////////////////////////////////////////
extern "C" int Tau_is_shutdown(void) {
  return RtsLayer::TheShutdown();
}



///////////////////////////////////////////////////////////////////////////
extern "C" int tau_totalnodes(int set_or_get, int value)
{
  static int nodes = 1;
  if (set_or_get == 1) {
    nodes = value;
  }
  return nodes;
}



#if (defined(TAU_MPI) || defined(TAU_SHMEM) || defined(TAU_DMAPP) || defined(TAU_UPC) || defined(TAU_GPI) )



#ifdef TAU_SYSTEMWIDE_TRACK_MSG_SIZE_AS_CTX_EVENT
#define TAU_GEN_EVENT(e, msg) TauContextUserEvent* e () { \
        static TauContextUserEvent ce(msg); return &ce; }
#undef TAU_EVENT
#define TAU_EVENT(event,data) Tau_context_userevent(event, data);
#else
#define TAU_GEN_EVENT(e, msg) TauUserEvent* e () { \
	static TauUserEvent u(msg); return &u; }
#endif /* TAU_SYSTEMWIDE_TRACK_MSG_SIZE_AS_CTX_EVENT */



TAU_GEN_EVENT(TheSendEvent,"Message size sent to all nodes")
TAU_GEN_EVENT(TheRecvEvent,"Message size received from all nodes")
TAU_GEN_EVENT(TheBcastEvent,"Message size for broadcast")
TAU_GEN_EVENT(TheReduceEvent,"Message size for reduce")
TAU_GEN_EVENT(TheReduceScatterEvent,"Message size for reduce-scatter")
TAU_GEN_EVENT(TheScanEvent,"Message size for scan")
TAU_GEN_EVENT(TheAllReduceEvent,"Message size for all-reduce")
TAU_GEN_EVENT(TheAlltoallEvent,"Message size for all-to-all")
TAU_GEN_EVENT(TheScatterEvent,"Message size for scatter")
TAU_GEN_EVENT(TheScattervEvent,"Message size for scatterv")
TAU_GEN_EVENT(TheGatherEvent,"Message size for gather")
TAU_GEN_EVENT(TheGathervEvent,"Message size for gatherv")
TAU_GEN_EVENT(TheAllgatherEvent,"Message size for all-gather")
TAU_GEN_CONTEXT_EVENT(TheWaitEvent,"Message size received in wait")


//MPI-3
TAU_GEN_EVENT(TheIReduceEvent,"Message size for ireduce")
TAU_GEN_EVENT(TheIbcastEvent,"Message size for ibroadcast")
TAU_GEN_EVENT(TheIgatherEvent,"Message size for igather")
TAU_GEN_EVENT(TheIgathervEvent,"Message size for igatherv")
TAU_GEN_EVENT(TheIscatterEvent,"Message size for iscatter")
TAU_GEN_EVENT(TheIscattervEvent,"Message size for iscatterv")
TAU_GEN_EVENT(TheIallgatherEvent,"Message size for iall-gather")
TAU_GEN_EVENT(TheIallgathervEvent,"Message size for iall-gatherv")
TAU_GEN_EVENT(TheIalltoallEvent,"Message size for iall-to-all")
TAU_GEN_EVENT(TheIalltoallvEvent,"Message size for iall-to-allv")
TAU_GEN_EVENT(TheIalltoallwEvent,"Message size for iall-to-allw")
TAU_GEN_EVENT(TheIallreduceEvent,"Message size for iall-reduce")
TAU_GEN_EVENT(TheIreducescatterEvent,"Message size for ireduce-scatter")
TAU_GEN_EVENT(TheIscanEvent,"Message size for iscan")
TAU_GEN_EVENT(TheIexscanEvent,"Message size for iexscan")
TAU_GEN_EVENT(TheNallgatherEvent,"Message size for neighbor-all-gather")
TAU_GEN_EVENT(TheNallgathervEvent,"Message size for neighbor-all-gatherv")
TAU_GEN_EVENT(TheNalltoallEvent,"Message size for neighbor-all-to-all")
TAU_GEN_EVENT(TheNalltoallvEvent,"Message size for neighbor-all-to-allv")
TAU_GEN_EVENT(TheNalltoallwEvent,"Message size for neighbor-all-to-allw")
TAU_GEN_EVENT(TheInallgatherEvent,"Message size for ineighbor-all-gather")
TAU_GEN_EVENT(TheInallgathervEvent,"Message size for ineighbor-all-gatherv")
TAU_GEN_EVENT(TheInalltoallEvent,"Message size for ineighbor-all-to-all")
TAU_GEN_EVENT(TheInalltoallvEvent,"Message size for ineighbor-all-to-allv")
TAU_GEN_EVENT(TheInalltoallwEvent,"Message size for ineighbor-all-to-allw")
TAU_GEN_EVENT(TheReducescatterblockEvent,"Message size for reduce-scatter-block")
TAU_GEN_EVENT(TheIreducescatterblockEvent,"Message size for ireduce-scatter-block")


//MPI-4
TAU_GEN_EVENT(TheIsendrecvEvent,"Message size for isendrecv")
TAU_GEN_EVENT(TheIsendrecvrepEvent,"Message size for isendrecv_replace")
TAU_GEN_EVENT(TheAllgathercEvent,"Message size for all-gatherc")
TAU_GEN_EVENT(TheIallgathercEvent,"Message size for all-igatherc")
TAU_GEN_EVENT(TheAllgathervcEvent,"Message size for all-gathervc")
TAU_GEN_EVENT(TheIallgathervcEvent,"Message size for iall-gathervc")
TAU_GEN_EVENT(TheAllreducecEvent,"Message size for all-reducec")
TAU_GEN_EVENT(TheIallreducecEvent,"Message size for iall-reducec")
TAU_GEN_EVENT(TheAlltoallcEvent,"Message size for all-to-allc")
TAU_GEN_EVENT(TheIalltoallcEvent,"Message size for iall-to-allc")
TAU_GEN_EVENT(TheAlltoallvcEvent,"Message size for all-to-allvc")
TAU_GEN_EVENT(TheIalltoallvcEvent,"Message size for iall-to-allvc")
TAU_GEN_EVENT(TheAlltoallwcEvent,"Message size for all-to-allwc")
TAU_GEN_EVENT(TheIalltoallwcEvent,"Message size for iall-to-allwc")
TAU_GEN_EVENT(TheBcastcEvent,"Message size for broadcastc")
TAU_GEN_EVENT(TheIbcastcEvent,"Message size for ibroadcastc")
TAU_GEN_EVENT(TheGathercEvent,"Message size for gatherc")
TAU_GEN_EVENT(TheIgathercEvent,"Message size for igatherc")
TAU_GEN_EVENT(TheGathervcEvent,"Message size for gathervc")
TAU_GEN_EVENT(TheIgathervcEvent,"Message size for igathervc")
TAU_GEN_EVENT(TheReducecEvent,"Message size for reducec")
TAU_GEN_EVENT(TheIreducecEvent,"Message size for ireducec")
TAU_GEN_EVENT(TheReducescattercEvent,"Message size for reduce-scatterc")
TAU_GEN_EVENT(TheIreducescattercEvent,"Message size for ireduce-scatterc")
TAU_GEN_EVENT(TheScancEvent,"Message size for scanc")
TAU_GEN_EVENT(TheIscancEvent,"Message size for iscanc")
TAU_GEN_EVENT(TheScattercEvent,"Message size for scatterc")
TAU_GEN_EVENT(TheIscattercEvent,"Message size for iscatterc")
TAU_GEN_EVENT(TheScattervcEvent,"Message size for scattervc")
TAU_GEN_EVENT(TheIscattervcEvent,"Message size for iscattervc")
TAU_GEN_EVENT(TheSendcEvent,"Message size for sendc")
TAU_GEN_EVENT(TheIsendcEvent,"Message size for isendc")
TAU_GEN_EVENT(TheRecvcEvent,"Message size for recvc")
TAU_GEN_EVENT(TheIrecvcEvent,"Message size for irecvc")
TAU_GEN_EVENT(TheSendrecvcEvent,"Message size for sendrecvc")
TAU_GEN_EVENT(TheIsendrecvcEvent,"Message size for isendrecvc")
TAU_GEN_EVENT(TheSsendcEvent,"Message size for ssendc")
TAU_GEN_EVENT(TheIssendcEvent,"Message size for issendc")
TAU_GEN_EVENT(TheReducescatterblockcEvent,"Message size for reduce-scatter-blockc")
TAU_GEN_EVENT(TheIreducescatterblockcEvent,"Message size for ireduce-scatter-blockc")

TAU_GEN_EVENT(TheNallgathercEvent,"Message size for neighbor--all-gatherc")
TAU_GEN_EVENT(TheInallgathercEvent,"Message size for ineighbor-all-gatherc")
TAU_GEN_EVENT(TheNallgathervcEvent,"Message size for neighbor-all-gathervc")
TAU_GEN_EVENT(TheInallgathervcEvent,"Message size for ineighbor-all-gathervc")
TAU_GEN_EVENT(TheNalltoallcEvent,"Message size for neighbor-all-to-allc")
TAU_GEN_EVENT(TheInalltoallcEvent,"Message size for ineighbor-all-to-allc")
TAU_GEN_EVENT(TheNalltoallvcEvent,"Message size for neighbor-all-to-allvc")
TAU_GEN_EVENT(TheInalltoallvcEvent,"Message size for ineighbor-all-to-allvc")
TAU_GEN_EVENT(TheNalltoallwcEvent,"Message size for neighbor-all-to-allwc")
TAU_GEN_EVENT(TheInalltoallwcEvent,"Message size for ineighbor-all-to-allwc")


TauContextUserEvent & TheMsgVolSendContextEvent(int tid) {
    static TauContextUserEvent ** sendEvents = NULL;

    if(!sendEvents) {
        sendEvents = (TauContextUserEvent**)calloc(tau_totalnodes(0,0), sizeof(TauContextUserEvent*));
    }

    if(!sendEvents[tid]) {
        char buff[256];
        snprintf(buff, sizeof(buff),  "Message size sent to node %d", tid);
        sendEvents[tid] = new TauContextUserEvent(buff);
    }

    return *(sendEvents[tid]);
}

TauContextUserEvent & TheMsgVolRecvContextEvent(int tid) {
    static TauContextUserEvent ** recvEvents = NULL;

    if(!recvEvents) {
        recvEvents = (TauContextUserEvent**)calloc(tau_totalnodes(0,0), sizeof(TauContextUserEvent*));
    }

    if(!recvEvents[tid]) {
        char buff[256];
        snprintf(buff, sizeof(buff),  "Message size received from node %d", tid);
        recvEvents[tid] = new TauContextUserEvent(buff);
    }

    return *(recvEvents[tid]);
}

///////////////////////////////////////////////////////////////////////////
#ifdef TAU_SHMEM
#if defined(SHMEM_1_1) || defined(SHMEM_1_2)
extern "C" int __real__num_pes(void);
#else
extern "C" int __real_shmem_n_pes(void);
#endif /* SHMEM_1_1 || SHMEM_1_2 */
#endif /* TAU_SHMEM */

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_sendmsg(int type, int destination, int length)
{
  if (!RtsLayer::TheEnableInstrumentation()) return;

#ifdef TAU_PROFILEPARAM
#ifndef TAU_DISABLE_PROFILEPARAM_IN_MPI
#ifdef TAU_PROFILE_PATHS
//  TAU_PROFILE_PARAM1L(Tau_get_message_send_path(), "message send path id");
#else
  TAU_PROFILE_PARAM1L(length, "message size");
#endif /* TAU_PROFILE_PATHS */
#endif /* TAU_DISABLE_PROFILEPARAM_IN_MPI */
#endif  /* TAU_PROFILEPARAM */

  TAU_EVENT(TheSendEvent(), length);

  if (TauEnv_get_comm_matrix()) {
    if (destination >= tau_totalnodes(0,0)) {
#ifdef TAU_SHMEM
#if defined(SHMEM_1_1) || defined(SHMEM_1_2)
      tau_totalnodes(1,__real__num_pes());
#else
      tau_totalnodes(1,__real_shmem_n_pes());
#endif /* SHMEM_1_1 || SHMEM_1_2 */
#else /* TAU_SHMEM */
      fprintf(stderr,
          "TAU Error: Comm Matrix destination %d exceeds node count %d. "
          "Was MPI_Init/shmem_init wrapper never called? "
          "Please disable TAU_COMM_MATRIX or add calls to the init function in your source code.\n",
          destination, tau_totalnodes(0,0));
      exit(-1);
#endif /* TAU_SHMEM */
    }
    TheMsgVolSendContextEvent(destination).TriggerEvent(length, Tau_get_thread());
  }

  if (TauEnv_get_tracing()) {
    if (destination >= 0) {
      TauTraceSendMsg(type, destination, length);
    }
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_recvmsg(int type, int source, int length)
{
#ifdef TAU_PROFILEPARAM
#ifndef TAU_DISABLE_PROFILEPARAM_IN_MPI
#ifdef TAU_PROFILE_PATHS
  TAU_PROFILE_PARAM1L(Tau_get_message_recv_path(), "message receive path id");
#else
  TAU_PROFILE_PARAM1L(length, "message size");
#endif /* TAU_PROFILE_PATHS */
#endif /* TAU_DISABLE_PROFILEPARAM_IN_MPI */
#endif  /* TAU_PROFILEPARAM */

  TAU_EVENT(TheRecvEvent(), length);

  if (TauEnv_get_tracing()) {
    if (source >= 0) {
      TauTraceRecvMsg(type, source, length);
    }
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_recvmsg_remote(int type, int source, int length, int remoteid)
{
  if (RtsLayer::TheEnableInstrumentation() && TauEnv_get_tracing()) {
    if (source >= 0) {
      TauTraceRecvMsgRemote(type, source, length, remoteid);
    }
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_sendmsg_remote(int type, int destination, int length, int remoteid)
{
  if (!RtsLayer::TheEnableInstrumentation()) return;

  if (TauEnv_get_tracing()) {
    if (destination >= 0) {
      TauTraceSendMsgRemote(type, destination, length, remoteid);
    }
  }

  if (TauEnv_get_comm_matrix())  {

#ifdef TAU_PROFILEPARAM
#ifndef TAU_DISABLE_PROFILEPARAM_IN_MPI
    TAU_PROFILE_PARAM1L(length, "message size");
#endif /* TAU_DISABLE_PROFILEPARAM_IN_MPI */
#endif  /* TAU_PROFILEPARAM */

    if (TauEnv_get_comm_matrix()) {
      if (destination >= tau_totalnodes(0,0)) {
#ifdef TAU_SHMEM
#if defined(SHMEM_1_1) || defined(SHMEM_1_2)
        tau_totalnodes(1,__real__num_pes());
#else
        tau_totalnodes(1,__real_shmem_n_pes());
#endif /* SHMEM_1_1 || SHMEM_1_2 */
#else /* TAU_SHMEM */
        fprintf(stderr,
            "TAU Error: Comm Matrix destination %d exceeds node count %d. "
            "Was MPI_Init/shmem_init wrapper never called? "
            "Please disable TAU_COMM_MATRIX or add calls to the init function in your source code.\n",
            destination, tau_totalnodes(0,0));
        exit(-1);
#endif /* TAU_SHMEM */
      }
      TheMsgVolRecvContextEvent(remoteid).TriggerEvent(length, Tau_get_thread());
    }

  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_barrier_all_start(int tag)
{
  if (RtsLayer::TheEnableInstrumentation() && TauEnv_get_tracing()) {
      TauTraceBarrierAllStart(tag);
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_barrier_all_end(int tag)
{
  if (RtsLayer::TheEnableInstrumentation() && TauEnv_get_tracing()) {
      TauTraceBarrierAllEnd(tag);
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_rma_collective_begin(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root)
{
  if (RtsLayer::TheEnableInstrumentation() && TauEnv_get_tracing()) {
      TauTraceRMACollectiveBegin(tag, type, start, stride, size, data_in, data_out, root);
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_rma_collective_end(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root)
{
  if (RtsLayer::TheEnableInstrumentation() && TauEnv_get_tracing()) {
      TauTraceRMACollectiveEnd(tag, type, start, stride, size, data_in, data_out, root);
  }
}

extern "C" void Tau_bcast_data(int data) {
  TAU_EVENT(TheBcastEvent(), data);
}

extern "C" void Tau_reduce_data(int data) {
  TAU_EVENT(TheReduceEvent(), data);
}

extern "C" void Tau_alltoall_data(int data) {
  TAU_EVENT(TheAlltoallEvent(), data);
}

extern "C" void Tau_scatter_data(int data) {
  TAU_EVENT(TheScatterEvent(), data);
}

extern "C" void Tau_scatterv_data(int data) {
  TAU_EVENT(TheScattervEvent(), data);
}

extern "C" void Tau_gather_data(int data) {
  TAU_EVENT(TheGatherEvent(), data);
}

extern "C" void Tau_gatherv_data(int data) {
  TAU_EVENT(TheGathervEvent(), data);
}

extern "C" void Tau_allgather_data(int data) {
  TAU_EVENT(TheAllgatherEvent(), data);
}

extern "C" void Tau_wait_data(int data) {
  TAU_CONTEXT_EVENT(TheWaitEvent(), data);
}

extern "C" void Tau_allreduce_data(int data) {
  TAU_EVENT(TheAllReduceEvent(), data);
}

extern "C" void Tau_scan_data(int data) {
  TAU_EVENT(TheScanEvent(), data);
}

extern "C" void Tau_reducescatter_data(int data) {
  TAU_EVENT(TheReduceScatterEvent(), data);
}


//MPI-3
extern "C" void Tau_ireduce_data(int data) {
  TAU_EVENT(TheIReduceEvent(), data);
}

extern "C" void Tau_ibcast_data(int data) {
  TAU_EVENT(TheIbcastEvent(), data);
}

extern "C" void Tau_igather_data(int data) {
  TAU_EVENT(TheIgatherEvent(), data);
}

extern "C" void Tau_igatherv_data(int data) {
  TAU_EVENT(TheIgathervEvent(), data);
}

extern "C" void Tau_iscatter_data(int data) {
  TAU_EVENT(TheIscatterEvent(), data);
}

extern "C" void Tau_iscatterv_data(int data) {
  TAU_EVENT(TheIscattervEvent(), data);
}

extern "C" void Tau_iallgather_data(int data) {
  TAU_EVENT(TheIallgatherEvent(), data);
}

extern "C" void Tau_iallgatherv_data(int data) {
  TAU_EVENT(TheIallgathervEvent(), data);
}

extern "C" void Tau_ialltoall_data(int data) {
  TAU_EVENT(TheIalltoallEvent(), data);
}

extern "C" void Tau_ialltoallv_data(int data) {
  TAU_EVENT(TheIalltoallvEvent(), data);
}

extern "C" void Tau_ialltoallw_data(int data) {
  TAU_EVENT(TheIalltoallwEvent(), data);
}

extern "C" void Tau_iallreduce_data(int data) {
  TAU_EVENT(TheIallreduceEvent(), data);
}

extern "C" void Tau_ireducescatter_data(int data) {
  TAU_EVENT(TheIreducescatterEvent(), data);
}

extern "C" void Tau_iscan_data(int data) {
  TAU_EVENT(TheIscanEvent(), data);
}

extern "C" void Tau_iexscan_data(int data) {
  TAU_EVENT(TheIexscanEvent(), data);
}

extern "C" void Tau_nallgather_data(int data) {
  TAU_EVENT(TheNallgatherEvent(), data);
}

extern "C" void Tau_nallgatherv_data(int data) {
  TAU_EVENT(TheNallgathervEvent(), data);
}

extern "C" void Tau_nalltoall_data(int data) {
  TAU_EVENT(TheNalltoallEvent(), data);
}

extern "C" void Tau_nalltoallv_data(int data) {
  TAU_EVENT(TheNalltoallvEvent(), data);
}

extern "C" void Tau_nalltoallw_data(int data) {
  TAU_EVENT(TheNalltoallwEvent(), data);
}

extern "C" void Tau_inallgather_data(int data) {
  TAU_EVENT(TheInallgatherEvent(), data);
}

extern "C" void Tau_inallgatherv_data(int data) {
  TAU_EVENT(TheInallgathervEvent(), data);
}

extern "C" void Tau_inalltoall_data(int data) {
  TAU_EVENT(TheInalltoallEvent(), data);
}

extern "C" void Tau_inalltoallv_data(int data) {
  TAU_EVENT(TheInalltoallvEvent(), data);
}

extern "C" void Tau_inalltoallw_data(int data) {
  TAU_EVENT(TheInalltoallwEvent(), data);
}

extern "C" void Tau_reducescatterblock_data(int data) {
  TAU_EVENT(TheReducescatterblockEvent(), data);
}

extern "C" void Tau_ireducescatterblock_data(int data) {
  TAU_EVENT(TheIreducescatterblockEvent(), data);
}

//MPI-4
extern "C" void Tau_isendrecv_data(int data) {
  TAU_EVENT(TheIsendrecvEvent(), data);
}

extern "C" void Tau_isendrecv_rep_data(int data) {
  TAU_EVENT(TheIsendrecvrepEvent(), data);
}

extern "C" void Tau_allgatherc_data(int data) {
  TAU_EVENT(TheAllgathercEvent(), data);
}

extern "C" void Tau_iallgatherc_data(int data) {
  TAU_EVENT(TheIallgathercEvent(), data);
}

extern "C" void Tau_allgathervc_data(int data) {
  TAU_EVENT(TheAllgathervcEvent(), data);
}

extern "C" void Tau_iallgathervc_data(int data) {
  TAU_EVENT(TheIallgathervcEvent(), data);
}

extern "C" void Tau_allreducec_data(int data) {
  TAU_EVENT(TheAllreducecEvent(), data);
}

extern "C" void Tau_iallreducec_data(int data) {
  TAU_EVENT(TheIallreducecEvent(), data);
}

extern "C" void Tau_alltoallc_data(int data) {
  TAU_EVENT(TheAlltoallcEvent(), data);
}

extern "C" void Tau_ialltoallc_data(int data) {
  TAU_EVENT(TheIalltoallcEvent(), data);
}

extern "C" void Tau_alltoallvc_data(int data) {
  TAU_EVENT(TheAlltoallvcEvent(), data);
}

extern "C" void Tau_ialltoallvc_data(int data) {
  TAU_EVENT(TheIalltoallvcEvent(), data);
}

extern "C" void Tau_alltoallwc_data(int data) {
  TAU_EVENT(TheAlltoallwcEvent(), data);
}

extern "C" void Tau_ialltoallwc_data(int data) {
  TAU_EVENT(TheIalltoallwcEvent(), data);
}

extern "C" void Tau_bcastc_data(int data) {
  TAU_EVENT(TheBcastcEvent(), data);
}

extern "C" void Tau_ibcastc_data(int data) {
  TAU_EVENT(TheIbcastcEvent(), data);
}

extern "C" void Tau_gatherc_data(int data) {
  TAU_EVENT(TheGathercEvent(), data);
}

extern "C" void Tau_igatherc_data(int data) {
  TAU_EVENT(TheIgathercEvent(), data);
}

extern "C" void Tau_gathervc_data(int data) {
  TAU_EVENT(TheGathervcEvent(), data);
}

extern "C" void Tau_igathervc_data(int data) {
  TAU_EVENT(TheIgathervcEvent(), data);
}

extern "C" void Tau_reducec_data(int data) {
  TAU_EVENT(TheReducecEvent(), data);
}

extern "C" void Tau_ireducec_data(int data) {
  TAU_EVENT(TheIreducecEvent(), data);
}

extern "C" void Tau_reducescatterc_data(int data) {
  TAU_EVENT(TheReducescattercEvent(), data);
}

extern "C" void Tau_ireducescatterc_data(int data) {
  TAU_EVENT(TheIreducescattercEvent(), data);
}

extern "C" void Tau_scanc_data(int data) {
  TAU_EVENT(TheScancEvent(), data);
}

extern "C" void Tau_iscanc_data(int data) {
  TAU_EVENT(TheIscancEvent(), data);
}

extern "C" void Tau_scatterc_data(int data) {
  TAU_EVENT(TheScattercEvent(), data);
}

extern "C" void Tau_iscatterc_data(int data) {
  TAU_EVENT(TheIscattercEvent(), data);
}

extern "C" void Tau_scattervc_data(int data) {
  TAU_EVENT(TheScattervcEvent(), data);
}

extern "C" void Tau_iscattervc_data(int data) {
  TAU_EVENT(TheIscattervcEvent(), data);
}

extern "C" void Tau_sendc_data(int data) {
  TAU_EVENT(TheSendcEvent(), data);
}

extern "C" void Tau_isendc_data(int data) {
  TAU_EVENT(TheIsendcEvent(), data);
}

extern "C" void Tau_recvc_data(int data) {
  TAU_EVENT(TheRecvcEvent(), data);
}

extern "C" void Tau_irecvc_data(int data) {
  TAU_EVENT(TheIrecvcEvent(), data);
}

extern "C" void Tau_sendrecvc_data(int data) {
  TAU_EVENT(TheSendrecvcEvent(), data);
}

extern "C" void Tau_isendrecvc_data(int data) {
  TAU_EVENT(TheIsendrecvcEvent(), data);
}

extern "C" void Tau_ssendc_data(int data) {
  TAU_EVENT(TheSsendcEvent(), data);
}

extern "C" void Tau_issendc_data(int data) {
  TAU_EVENT(TheIssendcEvent(), data);
}

extern "C" void Tau_reducescatterblockc_data(int data) {
  TAU_EVENT(TheReducescatterblockcEvent(), data);
}

extern "C" void Tau_ireducescatterblockc_data(int data) {
  TAU_EVENT(TheIreducescatterblockcEvent(), data);
}






//MPI-4 neighbor
extern "C" void Tau_nallgatherc_data(int data) {
  TAU_EVENT(TheNallgathercEvent(), data);
}

extern "C" void Tau_inallgatherc_data(int data) {
  TAU_EVENT(TheInallgathercEvent(), data);
}

extern "C" void Tau_nallgathervc_data(int data) {
  TAU_EVENT(TheNallgathervcEvent(), data);
}

extern "C" void Tau_inallgathervc_data(int data) {
  TAU_EVENT(TheInallgathervcEvent(), data);
}

extern "C" void Tau_nalltoallc_data(int data) {
  TAU_EVENT(TheNalltoallcEvent(), data);
}

extern "C" void Tau_inalltoallc_data(int data) {
  TAU_EVENT(TheInalltoallcEvent(), data);
}

extern "C" void Tau_nalltoallvc_data(int data) {
  TAU_EVENT(TheNalltoallvcEvent(), data);
}

extern "C" void Tau_inalltoallvc_data(int data) {
  TAU_EVENT(TheInalltoallvcEvent(), data);
}

extern "C" void Tau_nalltoallwc_data(int data) {
  TAU_EVENT(TheNalltoallwcEvent(), data);
}

extern "C" void Tau_inalltoallwc_data(int data) {
  TAU_EVENT(TheInalltoallwcEvent(), data);
}




#else /* !(TAU_MPI || TAU_SHMEM || TAU_DMAPP || TAU_GPI)*/

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_sendmsg(int type, int destination, int length) {
  TauTraceSendMsg(type, destination, length);
}
///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_sendmsg_remote(int type, int destination, int length, int remoteid) {
  TauTraceSendMsgRemote(type, destination, length, remoteid);
}
///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_recvmsg(int type, int source, int length) {
  TauTraceRecvMsg(type, source, length);
}
///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_recvmsg_remote(int type, int source, int length, int remoteid) {
  TauTraceRecvMsgRemote(type, source, length, remoteid);
}
///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_barrier_all_start(int tag) {
  TauTraceBarrierAllStart(tag);
}
///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_barrier_all_end(int tag) {
  TauTraceBarrierAllEnd(tag);
}
extern "C" void Tau_trace_rma_collective_begin(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root)
{
  TauTraceRMACollectiveBegin(tag, type, start, stride, size, data_in, data_out, root);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trace_rma_collective_end(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root)
{
  TauTraceRMACollectiveEnd(tag, type, start, stride, size, data_in, data_out, root);
}

#endif /* TAU_MPI || TAU_SHMEM*/

///////////////////////////////////////////////////////////////////////////
// User Defined Events
///////////////////////////////////////////////////////////////////////////

class pure_context_userevent_map_t : public TAU_HASH_MAP<std::string, TauContextUserEvent*> {
private:
  int tid;
  static atomic<int> num_threads;
public:
  // Points to a trivial thread_local bool that outlives this object in TLS teardown.
  // Set from outside (see Tau_find_context_userevent_internal) after first-call init.
  bool* destroyed_flag = nullptr;
  pure_context_userevent_map_t() : tid(RtsLayer::myThread()) { num_threads++; }
  virtual ~pure_context_userevent_map_t() {
    if (destroyed_flag) {
      // Signal to the lookup function that this TLS map is gone.  clear() zeroes
      // the bucket count before the base ~unordered_map frees the bucket array
      // (which does not null internal pointers), preventing stale-size reads.
      *destroyed_flag = true;
      this->clear();
    }
    if ((tid == 0 || --num_threads == 0) && RtsLayer::isMainThread()) {
        Tau_destructor_trigger();
    }
  }
};

atomic<int> pure_context_userevent_map_t::num_threads{0};

static pure_context_userevent_map_t & ThePureContextUserEventMap()
{
  static pure_context_userevent_map_t pureMap;
  return pureMap;
}

TauContextUserEvent * Tau_find_context_userevent_internal(const char* name)
{
    TauInternalFunctionGuard protects_this_function;
    static std::mutex mtx;
    pure_context_userevent_map_t & pureMap = ThePureContextUserEventMap();
    // Trivial TLS bool: no destructor, so its storage outlives my_pureMap's
    // non-trivial TLS destructor. Set to true by ~pure_context_userevent_map_t.
    static thread_local bool my_pureMapDestroyed = false;
    static thread_local pure_context_userevent_map_t my_pureMap;
    // Runs once per thread on first call: links the destroyed flag into the map
    // object so its destructor can set the flag. The comma-expression returns true;
    // bool is trivially destructible so no destructor is registered for _initCtx.
    [[maybe_unused]] static thread_local bool _initCtx =
        (my_pureMap.destroyed_flag = &my_pureMapDestroyed, true);
    TauContextUserEvent *ue = nullptr;
    std::string tmp{name};
    if (!my_pureMapDestroyed) {
        /* First, check if this thread has seen this event before */
        pure_context_userevent_map_t::iterator it = my_pureMap.find(tmp);
        if (it != my_pureMap.end()) {
            return (*it).second;
        }
    }
    /* if not, check the global map */
    std::lock_guard<std::mutex> lck (mtx);
    pure_context_userevent_map_t::iterator it = pureMap.find(tmp);
    if (it == pureMap.end()) {
        ue = new TauContextUserEvent(name);
        /* Add it to the global map */
        pureMap[tmp] = ue;
    } else {
        ue = (*it).second;
    }
    /* Add it to my local map (only if still alive) */
    if (!my_pureMapDestroyed) {
        my_pureMap[tmp] = ue;
    }
    return ue;
}

class pure_userevent_map_t : public TAU_HASH_MAP<std::string, TauUserEvent*> {
private:
  int tid;
  static atomic<int> num_threads;
public:
  // See pure_context_userevent_map_t::destroyed_flag for the rationale.
  bool* destroyed_flag = nullptr;
  pure_userevent_map_t() : tid(RtsLayer::myThread()) {
    num_threads++;
  }
  virtual ~pure_userevent_map_t() {
    if (destroyed_flag) {
      *destroyed_flag = true;
      this->clear();
    }
    if ((tid == 0 || --num_threads == 0) && RtsLayer::isMainThread()) {
        Tau_destructor_trigger();
    }
  }
};

atomic<int> pure_userevent_map_t::num_threads{0};

static pure_userevent_map_t & ThePureUserEventMap()
{
  static pure_userevent_map_t pureUserEventAtomicMap;
  return pureUserEventAtomicMap;
}

TauUserEvent * Tau_find_userevent_internal(const char* name) {
    TauInternalFunctionGuard protects_this_function;
    static std::mutex mtx;
    pure_userevent_map_t & pureUserEventAtomicMap = ThePureUserEventMap();
    // Trivial TLS bool: outlives the non-trivial my_pureUserEventAtomicMap in teardown.
    static thread_local bool my_pureUserEventMapDestroyed = false;
    static thread_local pure_userevent_map_t my_pureUserEventAtomicMap;
    [[maybe_unused]] static thread_local bool _initUE =
        (my_pureUserEventAtomicMap.destroyed_flag = &my_pureUserEventMapDestroyed, true);
    TauUserEvent *ue = nullptr;
    std::string tmp{name};
    if (!my_pureUserEventMapDestroyed) {
        /* First, check to see if it's in the thread's local map */
        pure_userevent_map_t::iterator it = my_pureUserEventAtomicMap.find(tmp);
        if (it != my_pureUserEventAtomicMap.end()) {
            return (*it).second;
        }
    }
    /* Not in the local map, so check the global map */
    std::lock_guard<std::mutex> lck (mtx);
    pure_userevent_map_t::iterator it = pureUserEventAtomicMap.find(tmp);
    if (it == pureUserEventAtomicMap.end()) {
        ue = new TauUserEvent(name);
        /* Add it to the global map */
        pureUserEventAtomicMap[tmp] = ue;
    } else {
        ue = (*it).second;
    }
    /* Add it to the local map (only if still alive) */
    if (!my_pureUserEventMapDestroyed) {
        my_pureUserEventAtomicMap[tmp] = ue;
    }
    return ue;
}

extern "C" void Tau_userevent_initialize(void) {
    // Pre-initialize core user-event maps under insideTAU before the memory
    // wrapper is armed so first-time event lookup during a wrapped allocation
    // does not call __cxa_atexit while glibc holds __exit_funcs_lock.
    TauInternalFunctionGuard protects_this_function;
    (void)tau::TheEventDB().size();
    tau::TauContextUserEvent::InitializeContextEventMap();
    (void)ThePureUserEventMap().size();
    (void)ThePureContextUserEventMap().size();
}

extern "C" void * Tau_get_userevent(char const * name) {
    TauInternalFunctionGuard protects_this_function;
    TauUserEvent *ue = Tau_find_userevent_internal(name);
    return (void *) ue;
}

extern "C" void Tau_userevent(void *ue, double data) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent *t = (TauUserEvent *) ue;
  t->TriggerEvent(data);
}

extern "C" void Tau_userevent_thread(void *ue, double data, int tid) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent *t = (TauUserEvent *) ue;
  t->TriggerEvent(data, tid);
}

extern "C" void * Tau_return_context_userevent(const char *name) {
    TauInternalFunctionGuard protects_this_function;
    void * ue = Tau_find_context_userevent_internal(name);
    return ue;
}

extern "C" void Tau_get_context_userevent(void **ptr, const char *name) {
    TauInternalFunctionGuard protects_this_function;
    *ptr = Tau_find_context_userevent_internal(name);
}

extern "C" void Tau_context_userevent(void *ue, double data) {
  if (ue == NULL) return;
  TauInternalFunctionGuard protects_this_function;
  TauContextUserEvent *t = (TauContextUserEvent *) ue;
  t->TriggerEvent(data);
}

extern "C" void Tau_trigger_context_event_thread(const char *name, double data, int tid) {
  TauInternalFunctionGuard protects_this_function;
  void *ue;
  Tau_get_context_userevent(&ue, name);
  Tau_context_userevent_thread(ue, data, tid);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trigger_context_event(const char *name, double data) {
  TauInternalFunctionGuard protects_this_function;
  void *ue;
  Tau_get_context_userevent(&ue, name);
  Tau_context_userevent(ue, data);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trigger_userevent(const char *name, double data) {
  TauInternalFunctionGuard protects_this_function;
  void *ue = Tau_get_userevent(name);
  Tau_userevent(ue, data);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_trigger_userevent_thread(const char *name, double data, int tid) {
  TauInternalFunctionGuard protects_this_function;
  void *ue = Tau_get_userevent(name);
  Tau_userevent_thread(ue, data, tid);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_context_userevent_thread(void *ue, double data, int tid) {
  TauInternalFunctionGuard protects_this_function;
  TauContextUserEvent *t = (TauContextUserEvent *) ue;
  t->TriggerEvent(data, tid);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_context_userevent_thread_ts(void *ue, double data, int tid, double ts) {
  TauInternalFunctionGuard protects_this_function;
  TauContextUserEvent *t = (TauContextUserEvent *) ue;
  t->TriggerEventTS(data, tid, ts);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_event_name(void *ue, char *name) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetName(name);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_context_event_name(void *ue, const char *name) {
  TauInternalFunctionGuard protects_this_function;
  TauContextUserEvent *t = (TauContextUserEvent *) ue;
  t->SetAllEventName(name);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_write_user_event_as_metric(void *ue) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetWriteAsMetric(true);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_report_statistics(void) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent::ReportStatistics();
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_report_thread_statistics(void) {
  TauInternalFunctionGuard protects_this_function;
  TauUserEvent::ReportStatistics(true);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_event_disable_min(void *ue) {
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetMinEnabled(false);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_event_disable_max(void *ue) {
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetMaxEnabled(false);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_event_disable_mean(void *ue) {
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetMeanEnabled(false);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_event_disable_stddev(void *ue) {
  TauUserEvent *t = (TauUserEvent *) ue;
  t->SetStdDevEnabled(false);
}

///////////////////////////////////////////////////////////////////////////

extern "C" void Tau_profile_c_timer(void **ptr, const char *name, const char *type,
    TauGroup_t group, const char *group_name)
{
  /* When PDT instruments a program, this is the FIRST TAU API call
   * so we need to make sure that TAU is initialized.  Otherwise,
   * race conditions can happen when requesting locks (i.e. in OpenMP)
   */
  static int do_this_once = Tau_init_initializeTAU();
  if (*ptr == 0) {
      TauInternalFunctionGuard protects_this_function;
      // remove garbage characters from the end of name
      unsigned int len=0;
      while(isprint(name[len])) {
        ++len;
      }

      char * fixedname = (char*)malloc(len+1);
      memcpy(fixedname, name, len);
      fixedname[len] = '\0';

      *ptr = Tau_get_profiler(fixedname, type, group, group_name);

      free((void*)fixedname);
  }
}

///////////////////////////////////////////////////////////////////////////

static string& gTauApplication()
{
  static string g = string(".TAU application");
  return g;
}

// forward declare the function we need to use - it's defined later
extern void Tau_pure_start_task_string(const string name, int tid);

/* We need a routine that will create a top level parent profiler and give
 * it a dummy name for the application, if just the MPI wrapper interposition
 * library is used without any instrumentation in main */
extern "C" void Tau_create_top_level_timer_if_necessary_task(int tid)
{
#if ! (defined(TAU_VAMPIRTRACE) || defined(TAU_EPILOG) || defined(TAU_SCOREP))
  if (tid < 0) return;

  TauInternalFunctionGuard protects_this_function;

  /* Track whether atexit teardown has been registered and which tids are
   * currently mid-initialization so recursive entry from inside
   * Tau_pure_start_task_string() for the same tid returns immediately.
   * Use byte storage (uint8_t) rather than std::vector<bool> so distinct tid
   * slots do not share bitfield words, and guard all vector access with mtx. */
  static std::atomic<bool> atexit_registered{false};
  static vector<uint8_t> initializing;
  static std::mutex mtx;

  /* Declared AFTER initializing/mtx so that it is destroyed FIRST
   * (C++ static-local LIFO destruction order).  Its destructor fires
   * Tau_sampling_disable_signal() which sets the signal action to SIG_IGN and
   * cancels all outstanding per-thread POSIX timers.  This ensures no sampling
   * signal can be delivered — and the handler cannot access the vector above —
   * after it starts to be destroyed.  The alive flag lets any concurrently
   * executing signal handler bail out safely. */
  struct TauTimerStaticsGuard {
    std::atomic<bool> alive;
    TauTimerStaticsGuard() : alive(true) {}
    ~TauTimerStaticsGuard() {
      alive.store(false, std::memory_order_seq_cst);
#ifndef TAU_WINDOWS
      Tau_sampling_disable_signal();
#endif
    }
  };
  static TauTimerStaticsGuard guard;

  /* If the guard has been destroyed (program exit), the vector above is
   * either being destroyed or already gone — bail out. */
  if (!guard.alive.load(std::memory_order_acquire)) return;

  /* Fast path: once process-wide atexit teardown is registered and this tid
   * already has an active profiler on its stack, no top-level timer is needed
   * (avoids acquiring mtx on every timer start under TAU_TRACK_IDLE_THREADS). */
  if (atexit_registered.load(std::memory_order_acquire) &&
      TauInternal_CurrentProfiler(tid) != NULL) {
    return;
  }

  bool need_start = false;
  bool need_atexit = false;
  const size_t utid = static_cast<size_t>(tid);
  {
    std::lock_guard<std::mutex> lck(mtx);
    if (!guard.alive.load(std::memory_order_acquire)) return;
    if (initializing.size() <= utid) {
      initializing.resize(utid + 1, 0);
    }
    if (initializing[utid]) {
      return;
    }
    if (!TauInternal_CurrentProfiler(tid)) {
#if defined(PTHREADS) && defined(TAU_GPU)
      if (tid != 0 && RtsLayer::myNode() == -1) {
        TAU_VERBOSE("Found node=-1\n");
      } else {
        initializing[utid] = 1;
        need_start = true;
        if (!atexit_registered.load(std::memory_order_relaxed)) {
          atexit_registered.store(true, std::memory_order_release);
          need_atexit = true;
        }
      }
#else
      initializing[utid] = 1;
      need_start = true;
      if (!atexit_registered.load(std::memory_order_relaxed)) {
        atexit_registered.store(true, std::memory_order_release);
        need_atexit = true;
      }
#endif
    }
  }

  if (!need_start) {
    return;
  }

  /* Release mtx before starting ".TAU application" so downstream code (e.g.,
   * OpenMPLayer lazy thread registration on a foreign GPU callback thread)
   * can safely re-enter for a different tid without self-deadlocking on mtx. */
  struct InitializingResetGuard {
    std::mutex &m;
    vector<uint8_t> &vec;
    TauTimerStaticsGuard &g;
    size_t idx;
    ~InitializingResetGuard() {
      if (g.alive.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lck(m);
        if (g.alive.load(std::memory_order_acquire) && idx < vec.size()) {
          vec[idx] = 0;
        }
      }
    }
  } resetGuard{mtx, initializing, guard, utid};

  Tau_pure_start_task_string(gTauApplication(), tid);
  if (need_atexit) {
    atexit(Tau_profile_exit_all_threads);
  }
#endif
}

#ifdef TAU_ENABLE_ROCTRACER
extern void Tau_roctracer_start_tracing(void);
extern void Tau_roctracer_stop_tracing(void);
#endif /* TAU_ENABLE_ROCTRACER */
#ifdef TAU_ENABLE_ROCPROFILERV2
extern void Tau_rocprofv2_stop(void);
#endif /* TAU_ENABLE_ROCPROFILERV2 */




extern "C" void Tau_create_top_level_timer_if_necessary(void) {
  if ((RtsLayer::myNode() == -1) && (Tau_get_thread() != 0)) {
    TauEnv_set_nodeNegOneSeen(TauEnv_get_nodeNegOneSeen()+1);
  }
  return Tau_create_top_level_timer_if_necessary_task(Tau_get_thread());

}


extern "C" void Tau_stop_top_level_timer_if_necessary_task(int tid)
{
#ifdef TAU_SCOREP
//  printf("Returning from Tau_stop_top_level_timer_if_necessary_task");
  return;
#endif /* TAU_SCOREP */
  TauInternalFunctionGuard protects_this_function;

  Profiler * current = TauInternal_CurrentProfiler(tid);
  /*if(current){
    printf("current Profiler: %p\n",current);
  }*/
  if (current
      && current->ParentProfiler == NULL
      && strcmp(current->ThisFunction->GetName(), ".TAU application") == 0)
  {
    DEBUGPROFMSG("Found top level .TAU application timer"<<endl;);
    TAU_GLOBAL_TIMER_STOP();
  }
}

extern "C" const char * Tau_get_current_timer_name(int tid) {
   return TauInternal_CurrentProfiler(tid)->ThisFunction->GetName();
}

extern "C" void Tau_stop_top_level_timer_if_necessary(void) {
   static bool done = false;
   if(done){return;}
   Tau_stop_top_level_timer_if_necessary_task(Tau_get_thread());
#ifdef TAU_ENABLE_ROCTRACER
   Tau_roctracer_stop_tracing();
#endif /* TAU_ENABLE_ROCTRACER */
#ifdef TAU_ENABLE_ROCPROFILERV2
     Tau_rocprofv2_stop();
#endif /* TAU_ENABLE_ROCPROFILERV2 */

   done = true;
}


extern "C" void Tau_disable_context_event(void *event) {
  TauContextUserEvent *e = (TauContextUserEvent *) event;
  e->SetContextEnabled(false);
}

extern "C" void Tau_enable_context_event(void *event) {
  TauContextUserEvent *e = (TauContextUserEvent *) event;
  e->SetContextEnabled(true);
}

extern "C" void Tau_track_memory(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryUtilization(true);
}

extern "C" void Tau_track_memory_here(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryHere();
}

extern "C" void Tau_track_power(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackPower();
}

extern "C" void Tau_track_load(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackLoad();
}

extern "C" void Tau_track_memory_rss_and_hwm(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryFootPrint();
}

extern "C" void Tau_track_memory_rss_and_hwm_here(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryFootPrintHere();
}


extern "C" void Tau_track_power_here(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackPowerHere();
}

extern "C" void Tau_track_load_here(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackLoadHere();
}

extern "C" void Tau_track_memory_headroom(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryUtilization(false);
}


extern "C" void Tau_track_memory_headroom_here(void) {
  TauInternalFunctionGuard protects_this_function;
  TauTrackMemoryHeadroomHere();
}


extern "C" void Tau_enable_tracking_memory(void) {
  TauEnableTrackingMemory();
}


extern "C" void Tau_disable_tracking_memory(void) {
  TauDisableTrackingMemory();
}

extern "C" void Tau_disable_tracking_power(void) {
  TauDisableTrackingPower();
}

extern "C" void Tau_enable_tracking_power(void) {
  TauEnableTrackingPower();
}

extern "C" void Tau_disable_tracking_load(void) {
  TauDisableTrackingLoad();
}

extern "C" void Tau_enable_tracking_load(void) {
  TauEnableTrackingLoad();
}

extern "C" void Tau_enable_tracking_memory_headroom(void) {
  TauEnableTrackingMemoryHeadroom();
}


extern "C" void Tau_disable_tracking_memory_headroom(void) {
  TauDisableTrackingMemoryHeadroom();
}

extern "C" void Tau_set_interrupt_interval(int value) {
  TauSetInterruptInterval(value);
}

bool& Tau_is_pthread_tracking_enabled() {
    static bool enabled = true;
    return enabled;
}

extern "C" void Tau_disable_pthread_tracking(void) {
    Tau_is_pthread_tracking_enabled() = false;
}

extern "C" void Tau_enable_pthread_tracking(void) {
    Tau_is_pthread_tracking_enabled() = true;
}

extern "C" void Tau_global_stop(void) {
    /* Enable this check if you are getting lots of profiles writing
     * out early... */
    /*
  if (Tau_thread_flags[RtsLayer::myThread()].Tau_global_stackpos == 0) {
    abort();
  }
  */
  Tau_stop_current_timer();
}

///////////////////////////////////////////////////////////////////////////
extern "C" char * Tau_phase_enable(const char *group) {
  TauInternalFunctionGuard protects_this_function;
#ifdef TAU_PROFILEPHASE
  const int len = strlen(group)+16;
  char *newgroup = new char[len];
  snprintf(newgroup, len,  "%s|TAU_PHASE", group);
  return newgroup;
#else /* TAU_PROFILEPHASE */
  return (char *) group;
#endif /* TAU_PROFILEPHASE */
}

///////////////////////////////////////////////////////////////////////////
extern "C" char * Tau_phase_enable_once(const char *group, void **ptr) {
  /* We don't want to parse the group name string every time this is invoked.
     we compare a pointer and if necessary, perform the string operations
     on the group name (adding  | TAU_PHASE to it). */
  if (*ptr == 0) {
    return Tau_phase_enable(group);
  } else {
    return (char *) NULL;
  }
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_mark_group_as_phase(void *ptr)
{
  TauInternalFunctionGuard protects_this_function;
  FunctionInfo *fptr = (FunctionInfo *)ptr;
  char *newgroup = Tau_phase_enable(fptr->GetAllGroups());
  fptr->SetPrimaryGroupName(newgroup);
}

///////////////////////////////////////////////////////////////////////////
extern "C" char const * Tau_append_iteration_to_name(int iteration, char const * name, int slen) {
  TauInternalFunctionGuard protects_this_function;
  char * buff = (char*)malloc(slen+128);
  snprintf(buff, slen+128,  "%s[%d]", name, iteration);
  return buff;
}

///////////////////////////////////////////////////////////////////////////
/* This routine creates dynamic timers and phases by embedding the
     iteration number in the name. isPhase argument tells whether we
     choose phases or timers. */
extern "C" void Tau_profile_dynamic_auto(int iteration, void **ptr, char *fname, char *type, TauGroup_t group, char *group_name, int isPhase)
{
  TauInternalFunctionGuard protects_this_function;

  char const * newName = Tau_append_iteration_to_name(iteration, fname, strlen(fname));

  /* create the pointer. */
  Tau_profile_c_timer(ptr, newName, type, group, group_name);

  /* annotate it as a phase if it is */
  if (isPhase)
    Tau_mark_group_as_phase(ptr);
  free((void*)newName);
}

///////////////////////////////////////////////////////////////////////////
extern "C" void Tau_profile_param1l(long data, const char *dataname) {
  string dname(dataname);
#ifdef TAU_PROFILEPARAM
  TauProfiler_AddProfileParamData(data, dataname);
#ifdef TAU_SCOREP
  SCOREP_Tau_ParamHandle handle = SCOREP_TAU_INIT_PARAM_HANDLE;
  SCOREP_Tau_Parameter_INT64(&handle, dataname, data);
#endif
#endif
}

/*
  The following is for supporting pure and elemental fortran subroutines
*/
struct PureMap : public TAU_HASH_MAP<string, FunctionInfo *> {
private:
  int tid;
  static atomic<int> num_threads;
public:
  PureMap() : tid(num_threads++) { }
  virtual ~PureMap() {
    if ((tid == 0 || --num_threads == 0) && RtsLayer::isMainThread()) {
        Tau_destructor_trigger();
    }
  }
};

atomic<int> PureMap::num_threads{0};

static std::mutex& get_pure_map_mutex() {
    static std::mutex m;
    return m;
}

static PureMap& get_pure_map() {
    static PureMap p;
    return p;
}

FunctionInfo * Tau_get_function_info_internal(
    string fname, const char *type,
    TauGroup_t group, const char *gr_name,
    bool create = true, bool phase = false, bool signal_safe = false)  {
  /* This is the thread_local cache map, so we can speed up lookups.  If we
   * have seen the timer before, we won't have to lock the main map to look
   * it up.  If we haven't another thread may have created it, so we'll
   * then check the main map.  If we don't find it, optionally create it
   * and insert into both maps. */
  static thread_local PureMap local_pure;
  FunctionInfo *fi = nullptr;

  /* First, check if the FI is in the thread local map */
  PureMap::iterator it = local_pure.find(fname);
  /* found? */
  if (it != local_pure.end()) {
    fi = it->second;
    return fi;
  }

  /* Not found, so check the shared map */
  //static std::mutex mtx;
  //static PureMap pure;
  /* Acquire control of the map */
  std::lock_guard<std::mutex> lck (get_pure_map_mutex());
  it = get_pure_map().find(fname);
  /* Found? */
  if (it != get_pure_map().end()) {
    fi = it->second;
    /* Save to local map to speed up next search */
    local_pure[fname] = fi;
    return fi;
  }
  /* Not found, so we need to create it, if requested */
  if (create) {
    if (signal_safe) {
        tauCreateFI_signalSafe((void**)&fi, fname, type, group, gr_name);
    } else {
        tauCreateFI((void**)&fi, fname, type, group, gr_name);
    }
    get_pure_map()[fname] = fi;
    local_pure[fname] = fi;
    if (phase) {
        Tau_mark_group_as_phase(fi);
    }
	
	std::lock_guard<std::mutex> lock(g_exclusion_patterns_mutex);
    for (const auto& pattern : g_exclusion_patterns) {
            // Check if the newly created function's name contains the pattern
        if (fname.find(pattern) != std::string::npos) {
                // Apply exclusion logic directly.
                // call the logic directly instead of the helper to avoid re-locking the same mutex.
            TauGroup_t current_group = fi->GetProfileGroup();

            // If the group is TAU_DEFAULT, it should become *only* TAU_EXCLUDE.
            if (current_group == TAU_DEFAULT) {
                fi->SetProfileGroup(TAU_EXCLUDE);
            } else {
                // For any other group, we can safely add the bit.
                fi->SetProfileGroup(current_group | TAU_EXCLUDE);
            }
			//printf("Pattern: %s matched %s in internal\n",pattern.c_str(),fname.c_str());
			//printf("DEBUG-CREATE: Function '%s' (%p) group set to %lx\n",
           //fi->GetName(), (void*)fi, fi->GetProfileGroup());
            break; // Found a match, no need to check other patterns
        }
    }
	
	//Manage target events//
	/*if (g_disable_trigger_fi == NULL && g_disable_trigger_name != NULL) {
        if (strcmp(new_func_name, g_disable_trigger_name) == 0) {
            g_disable_trigger_fi = fi;
        }
    }
    if (g_disable_target_fi == NULL && g_disable_target_name != NULL) {
        if (strcmp(new_func_name, g_disable_target_name) == 0) {
            g_disable_target_fi = fi;
        }
    }*/
  }
  
  /* return the fi pointer, might be nullptr if not created. */
  return fi;
}

static std::vector<FunctionInfo*> find_functions_by_substring(const std::string& pattern) {
    std::vector<FunctionInfo*> found_functions;
    std::lock_guard<std::mutex> lck(get_pure_map_mutex());

    for (const auto& pair : get_pure_map()) {
        if (pair.first.find(pattern) != std::string::npos) {
            found_functions.push_back(pair.second);
			printf("Pattern %s matched function %s in find_functions\n",pattern.c_str(),pair.first.c_str());
        }
    }
    return found_functions;
}


/* Per-thread iteration counters for dynamic timers, keyed by timer name. */
struct IterationMap : public map<string, vector<int> *> {
  std::mutex lock;
  ~IterationMap() { Tau_destructor_trigger(); }
};
static IterationMap& TheIterationMap() {
  static IterationMap iterationMap;
  return iterationMap;
}

extern "C" void * Tau_get_profiler(const char *fname, const char *type, TauGroup_t group, const char *gr_name)
{
  FunctionInfo *f;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();

  DEBUGPROFMSG("Inside get_profiler group = " << group<<endl;);
  string name(fname);
  // since we're using new, we should set InitData to true in FunctionInfoInit
  if (group == TAU_MESSAGE) {
    if (gr_name && strcmp(gr_name, "TAU_MESSAGE") == 0) {
      //f = new FunctionInfo(fname, type, group, "MPI", true);
      f = Tau_get_function_info_internal(name, type, group, "MPI");
    } else {
      //f = new FunctionInfo(fname, type, group, gr_name, true);
      f = Tau_get_function_info_internal(name, type, group, gr_name);
    }
  } else {
    //f = new FunctionInfo(fname, type, group, gr_name, true);
    f = Tau_get_function_info_internal(name, type, group, gr_name);
  }

  return (void *)f;
}

extern "C" void *Tau_pure_search_for_function(const char *name, int create)
{
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string fname(name);
  FunctionInfo *fi = Tau_get_function_info_internal(fname, "", TAU_USER, "TAU_USER", create != 0);
  return (void *) fi;
}

/* DON'T REMOVE THIS FUNCTION!
 * When processing samples, you cannot allocate memory!
 * That means you can't create strings!
 * Some compilers call the std::string() constructor, which then calls malloc.
 * Therefore, we need gTauApplication to be a static string.
 * I realize this duplicates code, but that's just too bad.
 * Everything that signaling support touches has to be signal safe...
 */
void Tau_pure_start_task_string(const string name, int tid)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_UTILITY, "TAU_UTILITY"); //This is only used to initialize .TAU application, which should be in the TAU_UTILITY group, not TAU_DEFAULT. TODO? Make this group choice optional.
  Tau_start_timer(fi,0, tid);
}


extern "C" void Tau_pure_start_task_group(const char * n, int tid, const char * group)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string name = n; // this is VERY bad if called from signalling! see above ^
  const char * gr_name = group ? group : "TAU_USER";
  TauGroup_t gr = RtsLayer::getProfileGroup(gr_name);
  FunctionInfo *fi = Tau_get_function_info_internal(name, "", gr, gr_name);
  Tau_start_timer(fi, 0, tid);
}

extern "C" void Tau_pure_start_task(const char * n, int tid)
{
    Tau_pure_start_task_group(n, tid, "TAU_USER");
}

/* This adds an amount of time and a number of calls to a given timer on a given tid.
 * This is to support the GPTL wrapper for E3SM. */
extern "C" void Tau_pure_increment_task(const char * n, double time, int calls, int tid) {
    static int do_this_once = Tau_init_initializeTAU();
    string name = n; 
    FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_USER, "TAU_USER");
    double timeToAdd[TAU_MAX_COUNTERS] = { 0 };
    timeToAdd[0] = time;
    fi->AddInclTime(timeToAdd, tid);
    for(int i = 0; i < calls; ++i) {
        fi->IncrNumCalls(tid);
    }
}

extern "C" void Tau_pure_increment(const char * n, double time, int calls) {
    Tau_pure_increment_task(n, time, calls, Tau_get_thread());
}

FunctionInfo* Tau_make_cupti_sample_timer(const char * filename, const char * function, int lineno)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  stringstream ss;
  ss << function << " [{" << filename << "}{" << lineno << "}]";

  string name = string(ss.str());
  //string name = string(function);
  //string dstream_name = string(ss.str());

  FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_USER, "CUPTI_SAMPLES");
  return fi;
}

extern FunctionInfo* Tau_make_openmp_timer(const char * n, const char * t)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  /* Could be a new thread, make sure we don't deadlock */
  static thread_local int do_this_once_too = RtsLayer::RegisterThread();
  string name; // this is VERY bad if called from signalling! see above ^
  if (strcmp(t,"") == 0) {
    name = string(n); // this is VERY bad if called from signalling! see above ^
  } else {
    name = string(n) + string(" ") + string(t); // this is VERY bad if called from signalling! see above ^
  }
  FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_USER, "OpenMP");
  return fi;
}

extern "C" void Tau_pure_start_openmp_task(const char * n, int tid) {
  FunctionInfo * fi = Tau_make_openmp_timer(n, "");
  Tau_start_timer(fi, 0, tid);
}

extern "C" void Tau_pure_stop_openmp_task(const char * n, int tid) {
  FunctionInfo * fi = Tau_make_openmp_timer(n, "");
  Tau_stop_timer(fi, tid);
}

// This function will return a timer for the Collector API OpenMP state, if available
// This is called by the OpenMP collector API wrapper initialization...
FunctionInfo * Tau_create_thread_state_if_necessary(const char *name)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  std::string fname = name;
  FunctionInfo *fi = Tau_get_function_info_internal(fname, "", TAU_USER, "TAU_OMP_STATE");
  return fi;
}

// This function will return a timer for the Collector API OpenMP state, if available
FunctionInfo * Tau_create_thread_state_if_necessary_string(string const & name)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_USER, "TAU_OMP_STATE", true, false, true);
  return fi;
}

extern "C" void Tau_pure_start(const char *name)
{
  Tau_pure_start_task(name, Tau_get_thread());
}

extern "C" void tau_print_entry(const char *name) {
  TAU_VERBOSE("TAU ENTRY: %s\n", name);
  Tau_pure_start(name);
}

extern "C" void Tau_pure_stop_task(char const * n, int tid)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string name = n;
  FunctionInfo *fi = Tau_get_function_info_internal(name, "", TAU_USER, "", false);
  if (fi == nullptr) {
      fprintf(stderr,
          "\nTAU Error: Routine \"%s\" does not exist, did you misspell it with TAU_STOP()?\n"
          "TAU Error: You will likely get an overlapping timer message next\n\n", n);
      return;
  }
  Tau_stop_timer(fi, tid);
}

extern "C" void Tau_pure_stop(const char *name)
{
  Tau_pure_stop_task(name, Tau_get_thread());
}

extern "C" void tau_print_exit(const char *name) {
  TAU_VERBOSE("TAU EXIT: %s\n", name);
  Tau_pure_stop(name);
}

extern "C" void Tau_static_phase_start(char const * name)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string n = name;

  FunctionInfo *fi = Tau_get_function_info_internal(n, "", TAU_USER, "TAU_USER", true, true);
  Tau_start_timer(fi, 1, Tau_get_thread());
}

extern "C" void * Tau_get_function_info(const char *fname, const char *type, TauGroup_t group, const char *gr_name)  {
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string n = fname;
  FunctionInfo *fi = Tau_get_function_info_internal(n, type, group, gr_name);
  return (void *) fi;
}

extern "C" void Tau_static_phase_stop(char const * name)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  string n = name;
  FunctionInfo *fi = Tau_get_function_info_internal(n, "", TAU_USER, "", false);
  if (fi == nullptr) {
      fprintf(stderr,
          "\nTAU Error: Routine \"%s\" does not exist, did you misspell it with TAU_STOP()?\n"
          "TAU Error: You will likely get an overlapping timer message next\n\n",
          name);
      return;
  }
  Tau_stop_timer(fi, Tau_get_thread());
}

/* Get the current iteration of dynamic timer `name` on thread `tid`, creating the
 * counter at 0 on first use. If `advance` is set, the stored counter is
 * incremented after being read. */
static int getIterationCount(char const * name, int tid, bool advance) {
  IterationMap& iterationMap = TheIterationMap();
  std::lock_guard<std::mutex> lck(iterationMap.lock);
  string searchName(name);
  IterationMap::iterator iit = iterationMap.find(searchName);
  if (iit == iterationMap.end()) {
    iit = iterationMap.insert(make_pair(searchName, new vector<int>)).first;
  }
  vector<int>& iterationList = *iit->second;
  if (iterationList.size() <= (size_t)tid) {
    iterationList.resize(tid + 1, 0);
  }
  int itcount = iterationList[tid];
  if (advance) {
    iterationList[tid]++;
  }
  return itcount;
}

/* isPhase argument is 1 for phase and 0 for timer */
extern "C" void Tau_dynamic_start(char const * name, int isPhase)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
#ifndef TAU_PROFILEPHASE
  isPhase = 0;
#endif
  int itcount = getIterationCount(name, RtsLayer::myThread(), false);
  const char * newName = Tau_append_iteration_to_name(itcount, name, strlen(name));
  string n(newName);
  free((void*)newName);
  FunctionInfo *fi = Tau_get_function_info_internal(n, "", TAU_USER, "", true, (isPhase != 0));
  Tau_start_timer(fi, isPhase, Tau_get_thread());
}


/* isPhase argument is ignored in Tau_dynamic_stop. For consistency with
 Tau_dynamic_start. */
extern "C" void Tau_dynamic_stop(char const * name, int isPhase)
{
  TauInternalFunctionGuard protects_this_function;
  /* We have to make sure we initialize TAU first - just in case we are
   * entering TAU for the first time, because Tau_get_function_info_internal (below) will
   * potentially construct a top level timer, which will recursively enter
   * this function. */
  static int do_this_once = Tau_init_initializeTAU();
  int itcount = getIterationCount(name, RtsLayer::myThread(), true);

  char const * newName = Tau_append_iteration_to_name(itcount, name, strlen(name));
  string n(newName);
  free((void*)newName);
  FunctionInfo *fi = Tau_get_function_info_internal(n, "", TAU_USER, "", false);
  if (fi == nullptr) {
      fprintf(stderr,
          "\nTAU Error: Routine \"%s\" does not exist, did you misspell it with TAU_STOP()?\nTAU Error: You will likely get an overlapping timer message next\n\n",
          name);
      return;
  }
  Tau_stop_timer(fi, Tau_get_thread());

  /*Invoke plugins only if both plugin path and plugins are specified*/
  if(Tau_plugins_enabled.dump) {
    Tau_plugin_event_dump_data_t plugin_data;
    plugin_data.tid = RtsLayer::myThread();
    Tau_util_invoke_callbacks(TAU_PLUGIN_EVENT_DUMP, "*", &plugin_data);
  }

}

////

#if (!defined(TAU_WINDOWS))
extern "C" pid_t tau_fork() {
  pid_t pid;

  pid = fork();

#ifdef TAU_WRAP_FORK
  if (pid == 0) {
    TAU_REGISTER_FORK(RtsLayer::getPid(), TAU_EXCLUDE_PARENT_DATA);
  }
#endif

  return pid;
}
#endif /* TAU_WINDOWS */


//////////////////////////////////////////////////////////////////////
// Snapshot related routines
//////////////////////////////////////////////////////////////////////

extern "C" void Tau_profile_snapshot_1l(const char *name, int number) {
  char buffer[4096];
  snprintf (buffer, sizeof(buffer),  "%s %d", name, number);
  Tau_snapshot_writeIntermediate(buffer);
}

extern "C" void Tau_profile_snapshot(const char *name) {
  Tau_snapshot_writeIntermediate(name);
}


static int Tau_usesMPI = 0;
extern "C" void Tau_set_usesMPI(int value) {
  Tau_usesMPI = value;
}

extern "C" int Tau_get_usesMPI() {
  return Tau_usesMPI;
}

/* Flag indicating whether setMyNode has been called explicitly,
   confirming the rank is trustworthy (not just guessed from env vars
   like PMI_RANK which may be wrong with mpirun_rsh). */
static int Tau_nodeConfirmed = 0;
extern "C" void Tau_set_node_confirmed(int value) {
  Tau_nodeConfirmed = value;
}

extern "C" int Tau_get_node_confirmed() {
  return Tau_nodeConfirmed;
}

static int Tau_usesSHMEM = 0;
extern "C" void Tau_set_usesSHMEM(int value) {
  Tau_usesSHMEM = value;
}

extern "C" int Tau_get_usesSHMEM() {
  return Tau_usesSHMEM;
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_calls(void *handle, long *values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  values[0] = (long) ptr->GetCalls(tid);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_calls(void *handle, long values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  ptr->SetCalls(tid, values);
}

//////////////////////////////////////////////////////////////////////
void Tau_get_child_calls(void *handle, long* values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  values[0] = (long) ptr->GetSubrs(tid);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_child_calls(void *handle, long values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  ptr->SetSubrs(tid, values);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_inclusive_values(void *handle, double* values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  if (ptr) ptr->getInclusiveValues(tid, values);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_inclusive_values(void *handle, double* values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  if (ptr) ptr->SetInclTime(tid, values);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_exclusive_values(void *handle, double* values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  if (ptr) ptr->getExclusiveValues(tid, values);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_exclusive_values(void *handle, double* values, int tid) {
  FunctionInfo *ptr = (FunctionInfo *)handle;
  if (ptr) ptr->SetExclTime(tid, values);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_get_counter_info(const char ***counterNames, int *numCounters) {
  TauMetrics_getCounterList(counterNames, numCounters);
}

//////////////////////////////////////////////////////////////////////
//Fast but DO NOT use this call when calling the FunctionInfo DB
//or Profiler stack.
extern "C" int Tau_get_local_tid(void) {
  TauInternalFunctionGuard protects_this_function;
  return RtsLayer::unsafeLocalThreadId();
}

#ifdef TAU_OPENMP
//extern "C" void Tau_finalize_collector_api(void);
#endif
#ifdef TAU_USE_OMPT_5_0
extern void Tau_ompt_finalize(void);
#endif

#ifdef TAU_OTF2
extern void TauTraceOTF2ToggleFlushAtExit(bool);
#endif

#ifdef TAU_ENABLE_LEVEL_ZERO
void TauL0DisableProfiling(void);
#endif


// this routine is called by the destructors of our static objects
// ensuring that the profiles are written out while the objects are still valid
void Tau_destructor_trigger() {
  //TAU_VERBOSE("calling Tau_destructor_trigger\n");
  /* Set up an atomic flag to make sure we only do this once,
   * as it gets called from many, many destructors. */
  static std::atomic<bool> once{false};
  if (once.exchange(true, std::memory_order_acq_rel)) { return; }

  // Normal teardown must enter with insideTAU == 0; abrupt exits (e.g. crash backtrace)
  // set lightsOut before calling exit().
  TAU_ASSERT(Tau_global_getLightsOut() || Tau_global_get_insideTAU() == 0,
             "Thread entered Tau_destructor_trigger with leaked insideTAU > 0");
  // Protect all teardown work (sampling stop, GPU flush, profile dump, and I/O)
  // from re-entering TAU instrumentation or memory/IO wrappers.
  Tau_global_incr_insideTAU();
  Tau_memory_wrapper_disable();

  FunctionInfo::disable_metric_cache(); //TODO: This may not be needed with fixes to object locking!
  TauUserEvent::disable_data_cache();
  TAU_VERBOSE("Entering Tau_destructor_trigger...\n");

#ifndef TAU_WINDOWS
  // STOP ALL SAMPLING ON ALL THREADS!
  Tau_sampling_stop_sampling();
#endif
#ifdef TAU_OTF2
  TauTraceOTF2ToggleFlushAtExit(true);
#endif
  Tau_flush_gpu_activity();
#ifdef TAU_USE_OMPT_5_0
  Tau_ompt_finalize();
#endif
#ifdef TAU_ENABLE_LEVEL_ZERO
  TauL0DisableProfiling();
#endif
  // prevent any threads from handling their own exit
  tauIsDestroyed = true;
// First, make sure all thread timers have stopped
  Tau_profile_exit_all_threads();
//#ifndef JAVA
  Tau_stop_top_level_timer_if_necessary();
  Tau_global_setLightsOut();
  TheSafeToDumpData() = 0;
//#endif
  if ((TheUsingDyninst() || TheUsingCompInst()) && TheSafeToDumpData()) {
#ifndef TAU_VAMPIRTRACE
    Tau_exit("FunctionDB destructor");
    TheSafeToDumpData() = 0;
#endif
  }
  TAU_VERBOSE("Exiting Tau_destructor_trigger!\n");
}

//////////////////////////////////////////////////////////////////////
extern "C" int Tau_create_task(void) {
  TauInternalFunctionGuard protects_this_function;

  int taskid;
  /*if (TAU_MAX_THREADS == 1) { //TODO: DYNATHREAD
    printf("TAU: ERROR: Please re-configure TAU with -useropt=-DTAU_MAX_THREADS=100  and rebuild it to use the new TASK API\n");
  }*/
  taskid = Tau_RtsLayer_createThread();
  // taskid= RtsLayer::RegisterThread() - 1; /* it returns 1 .. N, we want 0 .. N-1 */
  /* specify taskid is a fake thread used in the Task API */

  Tau_set_thread_fake(taskid);
  return taskid;
}

/* because the OpenMP runtime collector API is a C file, and because
 * there are times when the main thread starts timers for the other
 * threads, we need to be able to lock the environment from C.
 */

extern "C" void Tau_lock_environment() {
  RtsLayer::LockEnv();
}

extern "C" void Tau_unlock_environment() {
  RtsLayer::UnLockEnv();
}

/**************************************************************************
 Query API allowing a program/library to query the TAU callstack
***************************************************************************/
void *Tau_query_current_event() {
  Profiler *profiler = TauInternal_CurrentProfiler(Tau_get_thread());
  return (void*)profiler;
}

const char *Tau_query_event_name(void *event) {
  if (event == NULL) {
    return NULL;
  }
  Profiler *profiler = (Profiler*) event;
  return profiler->ThisFunction->Name;
}

void *Tau_query_parent_event(void *event) {
  int tid = Tau_get_thread();
  void *topOfStack = &(getTauThreadFlag(tid).Tau_global_stack[0]);
  if (event == topOfStack) {
    return NULL;
  } else {
    long loc = Tau_convert_ptr_to_long(event);
    return (void*)(loc - (sizeof(Profiler)));
  }
}



//////////////////////////////////////////////////////////////////////
// User definable clock
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_set_user_clock(double value) {
  int tid = Tau_get_thread();
  metric_write_userClock(tid, value);
}

extern "C" void Tau_set_user_clock_thread(double value, int tid) {
  metric_write_userClock(tid, value);
}

extern "C" long Tau_convert_ptr_to_long(void *ptr) {
  long long a = (long long) ptr;
  long ret = (long) a;
  return ret;
}

extern "C" unsigned long Tau_convert_ptr_to_unsigned_long(void *ptr) {
  unsigned long long a = (unsigned long long) ptr;
  unsigned long ret = (unsigned long) a;
  return ret;
}

//////////////////////////////////////////////////////////////////////
// Sometimes we may link in a library that needs the POMP stuff
// Even when we're not using opari
//////////////////////////////////////////////////////////////////////

#ifdef TAU_SICORTEX
#define TAU_FALSE_POMP
#endif

#ifdef TAU_FALSE_POMP

#pragma weak POMP_MAX_ID=TAU_POMP_MAX_ID
int TAU_POMP_MAX_ID = 0;
#pragma weak pomp_rd_table=tau_pomp_rd_table
int *tau_pomp_rd_table = 0;

// #pragma weak omp_get_thread_num=tau_omp_get_thread_num
// extern "C" int tau_omp_get_thread_num() {
//   return 0;
// }

// #ifdef TAU_OPENMP
// extern "C" {
//   void pomp_parallel_begin();
//   void pomp_parallel_fork_();
//   void POMP_Parallel_fork();
//   void _tau_pomp_will_not_be_called() {
//     pomp_parallel_begin();
//     pomp_parallel_fork_();
//     POMP_Parallel_fork();
//   }
// }
// #endif
#endif

#ifndef TAU_BGP
extern "C" void Tau_Bg_hwp_counters_start(int *error) {
}

extern "C" void Tau_Bg_hwp_counters_stop(int* numCounters, x_uint64 counters[], int* mode, int *error) {
}

extern "C" void Tau_Bg_hwp_counters_output(int* numCounters, x_uint64 counters[], int* mode, int* error) {
}
#endif /* TAU_BGP */

#ifdef TAU_MPI_T

#include <mpi.h>

void Tau_fill_mpi_t_pvar_events(TauUserEvent*** event, int pvar_index, int pvar_count) {
  int return_val, namelen, verb, varclass, bind, threadsup, i;
  int readonly, continuous, atomic;
  char event_name[TAU_NAME_LENGTH + 1] = "";
  char concat_event_name[TAU_NAME_LENGTH + 1] = "";
  int desc_len;
  char description[TAU_NAME_LENGTH + 1] = "";
  MPI_Datatype datatype;
  MPI_T_enum enumtype;

  namelen = desc_len = TAU_NAME_LENGTH;
  return_val = MPI_T_pvar_get_info(pvar_index/*IN*/,
    event_name /*OUT*/,
    &namelen /*INOUT*/,
    &verb /*OUT*/,
    &varclass /*OUT*/,
    &datatype /*OUT*/,
    &enumtype /*OUT*/,
    description /*description: OUT*/,
    &desc_len /*desc_len: INOUT*/,
    &bind /*OUT*/,
    &readonly /*OUT*/,
    &continuous /*OUT*/,
    &atomic/*OUT*/);


  // clean up description for non-ascii characters and new lines
  for (i=0; i < strlen(description); i++) {
    if ((description[i] == '\n') || (!isprint(description[i]))) {
      description[i] = ' ';
    }
  }
  // clean up event_name for non-ascii characters and new lines
  for (i=0; i < strlen(event_name); i++) {
    if ((event_name[i] == '\n') || (!isprint(event_name[i]))) {
      event_name[i] = ' ';
    }
  }
  if(pvar_count == 1) {
    snprintf(concat_event_name, sizeof(concat_event_name),  "%s (%s)", event_name, description);
    TAU_VERBOSE("Concat Event name = %s\n", concat_event_name);
    (*event)[0] = new TauUserEvent(concat_event_name);
  } else {
    for(i=0; i < pvar_count; i++) {
      snprintf(concat_event_name, sizeof(concat_event_name),  "%s (%s)[%d]", event_name, description, i);
      TAU_VERBOSE("Concat Event name = %s\n", concat_event_name);
      (*event)[i] = new TauUserEvent(concat_event_name);
    }
  }

  /* Add a metadata field */
  snprintf(concat_event_name, sizeof(concat_event_name),  "MPI_T PVAR[%d]: %s", pvar_index, event_name);
  TAU_METADATA(concat_event_name, description);
}

//Static variables with file scope
static TauUserEvent *** pvarEvents = NULL;
static char pvarnamearray[300];

TauUserEvent & ThePVarsMPIEvents(const int current_pvar_index, const int current_pvar_subindex, const int *tau_pvar_count, const int num_pvars) {
    /*All this routine does is to return the event at the current PVAR index and subindex*/

    return *(pvarEvents[current_pvar_index][current_pvar_subindex]);
}

TauUserEvent & PvarName(const int current_pvar_index, const int current_pvar_subindex) {
    /*All this routine does is to return the event at the current PVAR index and subindex*/

    return *(pvarEvents[current_pvar_index][current_pvar_subindex]);
    //return 0;
}

/*Allocate events to track PVARs*/
extern "C" void Tau_allocate_pvar_event(int num_pvars, const int *tau_pvar_count) {
    TauInternalFunctionGuard protects_this_function;
    static int tau_previous_pvar_count = 0;
    int i,j;

    /* If this function is being invoked for the first time, allocate event buffers using malloc.
     * If the number of pvars changes during runtime, reallocate event buffers accordingly*/
    if(!pvarEvents) {
        pvarEvents = (TauUserEvent***)calloc(num_pvars, sizeof(TauUserEvent**));
        for(i=0; i < num_pvars; i++) {
          pvarEvents[i] = (TauUserEvent**)calloc(tau_pvar_count[i], sizeof(TauUserEvent*));
          Tau_fill_mpi_t_pvar_events(&(pvarEvents[i]), i, tau_pvar_count[i]);
        }
    } else if ((tau_previous_pvar_count > 0) && (num_pvars > tau_previous_pvar_count) ) {
        pvarEvents = (TauUserEvent***)realloc(pvarEvents, sizeof(TauUserEvent**)*num_pvars);
        for(j=tau_previous_pvar_count; j < num_pvars; j++) {
          pvarEvents[j] = NULL;
        }

        for(i=tau_previous_pvar_count; i < num_pvars; i++) {
          pvarEvents[i] = (TauUserEvent**)calloc(tau_pvar_count[i], sizeof(TauUserEvent*));
          Tau_fill_mpi_t_pvar_events(&(pvarEvents[i]), i, tau_pvar_count[i]);
        }
    }

    tau_previous_pvar_count = num_pvars;
}

extern "C" char * Tau_get_pvar_name(const int current_pvar_index, const int current_pvar_subindex) {

  char * pvarnamechar = const_cast<char*>(PvarName(current_pvar_index, current_pvar_subindex).GetName().c_str());

  strcpy(pvarnamearray,pvarnamechar);
  //return (char *) (PvarName(current_pvar_index, current_pvar_subindex).GetName().c_str());
  return pvarnamearray;
}

extern "C" void Tau_track_pvar_event(const int current_pvar_index, const int current_pvar_subindex, const int *tau_pvar_count, const int num_pvars, double data) {
  ThePVarsMPIEvents(current_pvar_index, current_pvar_subindex, tau_pvar_count, num_pvars).TriggerEvent(data, Tau_get_thread());
#ifdef TAU_BEACON
  if(getenv("BEACON_TOPOLOGY_SERVER_ADDR") != NULL)
    TauBeaconPublish(data, "counts", "MPI_T_PVAR", (char *) (ThePVarsMPIEvents(current_pvar_index, current_pvar_subindex, tau_pvar_count, num_pvars).GetName().c_str()));
#endif /* TAU_BEACON */
}

/* Consider a situation where a user configures TAU with ONLY MPI/MPIT
 * options, but is linking in TAU statically to an application
 * that does NOT use MPI. Meaning only libtau-* gets linked in.
 * Such a situation would lead to a linking failure of undefined symbol: "Tau_track_mpi_t_here"
 * inside TauHandler.o that does get built into libtau-*
 * This is ugly code, but atleast it would help some users who are new to configuring and using TAU
 * */
extern "C" int __attribute__ ((weak)) Tau_track_mpi_t_here(void) {
 return 0;
}

#ifdef TAU_SCOREP
/* If SCOREP is defined, there is TauMpi wrapper that typically contains this routine */
extern "C" int Tau_track_mpi_t_here(void) {
 // do nothing when MPI_T is not enabled
}
#endif /* TAU_SCOREP */

#else /* TAU_MPI_T */
extern "C" int Tau_track_mpi_t_here(void) {
 // do nothing when MPI_T is not enabled
 return 0;
}
#endif /* TAU_MPI_T */


//////////////////////////////////////////////////////////////////////
extern "C" void Tau_enable_tracking_mpi_t(void) {
  TauEnv_set_track_mpi_t_pvars(1);
}

//////////////////////////////////////////////////////////////////////
extern "C" void Tau_disable_tracking_mpi_t(void) {
  TauEnv_set_track_mpi_t_pvars(0);
}

#ifndef TAU_MPI_T
// stub function when MPI_T is not defined.
extern "C" int Tau_msg_init(void) {
  return 0;
}
extern "C" long Tau_get_message_send_path(void) {
  return 0L;
}

// stub function when MPI_T is not defined.
extern "C" long Tau_get_message_recv_path(void) {
  return 0L;
}

extern "C" int Tau_msg_send_prolog(void){
  return 0;
}

extern "C" int Tau_msg_recv_prolog(void){
  return 0;
}
#endif /* TAU_MPI_T */

size_t& tauGetAPITraceDepth() {
#ifdef thread_local
    thread_local static size_t depth{0};
#else
    static size_t depth = 0;
#endif
    return depth;
}

extern "C" void Tau_traced_api_call_enter() {
    tauGetAPITraceDepth()++;
}

extern "C" void Tau_traced_api_call_exit() {
    tauGetAPITraceDepth()--;
}

extern "C" int Tau_time_traced_api_call() {
    if (tauGetAPITraceDepth() > 0) { return 0;}
    return 1;
}

static void ModifyFunctionExclusionState(void* ptr, bool do_exclude) {
    FunctionInfo* f = (FunctionInfo*)ptr;
    if (f == NULL) return;

    // We assume a mutex protects the modification of the function's group
    std::lock_guard<std::mutex> lock(g_event_modification_mutex); 

    TauGroup_t current_group = f->GetProfileGroup();

    if (do_exclude) {
        // --- LOGIC TO EXCLUDE ---
        if (current_group == TAU_DEFAULT) {
            f->SetProfileGroup(TAU_EXCLUDE);
        } else if ((current_group & TAU_EXCLUDE) == 0) { // Check if bit isn't already set
            f->SetProfileGroup(current_group | TAU_EXCLUDE);
        }
    } else {
        // --- LOGIC TO INCLUDE (remove exclusion) ---
        if (current_group == TAU_EXCLUDE) {
            f->SetProfileGroup(TAU_DEFAULT);
        } else if ((current_group & TAU_EXCLUDE) != 0) { // Check if bit is set
            f->SetProfileGroup(current_group & ~TAU_EXCLUDE);
        }
    }
}

static void UpdateExclusionForPattern(const char* pattern_str, bool do_exclude) {
    if (pattern_str == NULL) return;
    TauInternalFunctionGuard protects_this_function;
    std::string pattern(pattern_str);

    // 1. Handle already-existing functions
    std::vector<FunctionInfo*> matching_functions = find_functions_by_substring(pattern);
    for (FunctionInfo* fi : matching_functions) {
        ModifyFunctionExclusionState((void*)fi, do_exclude);
    }

    // 2. Update the Intent Registry for future functions
    std::lock_guard<std::mutex> lock(g_exclusion_patterns_mutex);
    if (do_exclude) {
        g_exclusion_patterns.insert(pattern);
    } else {
        g_exclusion_patterns.erase(pattern);
    }
}

extern "C" void Tau_exclude_function(void *ptr) {
	ModifyFunctionExclusionState(ptr, true);
}

extern "C" void Tau_include_function(void *ptr) {
	ModifyFunctionExclusionState(ptr, false);
}

extern "C" void Tau_exclude_function_by_name(const char *event_name) {
  UpdateExclusionForPattern(event_name, true);
}

extern "C" void Tau_include_function_by_name(const char *event_name) {
 UpdateExclusionForPattern(event_name, false);
}

extern "C" void Tau_enable_function_exclusion(){
  TauInternalFunctionGuard protects_this_function;
  TauEnv_set_active_profiling(1);
  if (RtsLayer::TheProfileBlackMask() == 0) {
    RtsLayer::LockDB();
    if (RtsLayer::TheProfileBlackMask() == 0) {
      RtsLayer::TheProfileBlackMask() = TAU_EXCLUDE;
    }
    RtsLayer::UnLockDB();
  }
	
}

extern "C" void Tau_disable_function_exclusion(){
  TauInternalFunctionGuard protects_this_function;
  TauEnv_set_active_profiling(1);
  if (RtsLayer::TheProfileBlackMask() == TAU_EXCLUDE) {
    RtsLayer::LockDB();
    if (RtsLayer::TheProfileBlackMask() == TAU_EXCLUDE) {
      RtsLayer::TheProfileBlackMask() = 0;
    }
    RtsLayer::UnLockDB();
  }
}

extern "C" void Tau_exclude_default_group() {
	printf("TAU: TAU_DEFAULT GROUP DISABLED\n");
  TauEnv_set_active_profiling(1);
  RtsLayer::TheExcludeDefaultGroup().store(true);
}

extern "C" void Tau_include_default_group() {
	printf("TAU: TAU_DEFAULT GROUP ENABLED\n");
  TauEnv_set_active_profiling(1);
  RtsLayer::TheExcludeDefaultGroup().store(false);
}

void ParseIdList(const std::string& id_list_str, std::unordered_set<int>& id_set) {
    std::stringstream ss(id_list_str);
    std::string token;

    while (std::getline(ss, token, ',')) {
        try {
            size_t range_pos = token.find('-');
            if (range_pos != std::string::npos) {
                // Handle range, e.g., "8-12"
                int start = std::stoi(token.substr(0, range_pos));
                int end = std::stoi(token.substr(range_pos + 1));
                if (start > end) std::swap(start, end);
                for (int i = start; i <= end; ++i) {
                    id_set.insert(i);
                }
            } else {
                // Handle single number
                id_set.insert(std::stoi(token));
            }
        } catch (const std::exception& e) {
            // Be robust against bad user input
            std::cerr << "TAU WARNING: Could not parse token '" << token
                      << "' in spatial exclusion list. Skipping. Error: " << e.what() << std::endl;
        }
    }
}

void Tau_exclude_rank_list() {
    //std::lock_guard<std::mutex> lock(g_spatial_api_mutex);
    RtsLayer::TheRankExclusionMode() = RtsLayer::SpatialExclusionMode::EXCLUDE;
    //g_rank_set.clear(); // Clear the list to ensure a clean state
}

void Tau_include_rank_list() {
    //std::lock_guard<std::mutex> lock(g_spatial_api_mutex);
    RtsLayer::TheRankExclusionMode() = RtsLayer::SpatialExclusionMode::INCLUDE;
    //g_rank_set.clear();
}

void Tau_ignore_rank_list() {
    //std::lock_guard<std::mutex> lock(g_spatial_api_mutex);
    RtsLayer::TheRankExclusionMode() = RtsLayer::SpatialExclusionMode::UNSET;
    //gex_rank_set.clear();
}


extern "C" void Tau_set_rank_exclusion_list(const char* rank_list_str) {
    TauInternalFunctionGuard protects_this_function;
    //std::lock_guard<std::mutex> lock(g_spatial_api_mutex);

   std::unordered_set<int>& rank_set = RtsLayer::TheRankExclusionSet();

    if (rank_list_str == NULL || *rank_list_str == '\0') {
        Tau_ignore_rank_list();
        rank_set.clear();
        return;
    }
    // Set the mode and clear the old set to ensure a clean "replace" operation.
    //g_rank_mode = SpatialExclusionMode::EXCLUDE;
    rank_set.clear();

    // Reuse the parser to populate the now-empty set.
    ParseIdList(std::string(rank_list_str), rank_set);
	RtsLayer::InvalidateRankCache();
}

extern "C" void Tau_tracing_off(){
	TauEnv_set_tracing(0);
}


extern "C" void Tau_tracing_on(){
	TauEnv_set_tracing(1);
}
/***************************************************************************
 * $RCSfile: TauCAPI.cpp,v $   $Author: sameer $
 * $Revision: 1.158 $   $Date: 2010/05/28 17:45:49 $
 * VERSION: $Id: TauCAPI.cpp,v 1.158 2010/05/28 17:45:49 sameer Exp $
 ***************************************************************************/


