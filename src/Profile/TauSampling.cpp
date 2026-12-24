/****************************************************************************
 **			TAU Portable Profiling Package			   **
 **			http://www.cs.uoregon.edu/research/tau	           **
 *****************************************************************************
 **    Copyright 2009                                                       **
 **    Department of Computer and Information Science, University of Oregon **
 **    Advanced Computing Laboratory, Los Alamos National Laboratory        **
 ****************************************************************************/
/****************************************************************************
 **	File            : TauSampling.cpp                                  **
 **	Description     : TAU Profiling Package				   **
 **	Contact		: tau-bugs@cs.uoregon.edu                          **
 **	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
 **                                                                         **
 **      Description     : This file contains all the sampling related code **
 **                                                                         **
 ****************************************************************************/

/****************************************************************************
 *
 *                      University of Illinois/NCSA
 *                          Open Source License
 *
 *          Copyright(C) 2004-2006, The Board of Trustees of the
 *              University of Illinois. All rights reserved.
 *
 *                             Developed by:
 *
 *                        The PerfSuite Project
 *            National Center for Supercomputing Applications
 *              University of Illinois at Urbana-Champaign
 *
 *                   http://perfsuite.ncsa.uiuc.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the "Software"),
 * to deal with the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * + Redistributions of source code must retain the above copyright notice,
 *   this list of conditions and the following disclaimers.
 * + Redistributions in binary form must reproduce the above copyright
 *   notice, this list of conditions and the following disclaimers in
 *   the documentation and/or other materials provided with the distribution.
 * + Neither the names of The PerfSuite Project, NCSA/University of Illinois
 *   at Urbana-Champaign, nor the names of its contributors may be used to
 *   endorse or promote products derived from this Software without specific
 *   prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS WITH THE SOFTWARE.
 ****************************************************************************/

#ifdef __APPLE__
#include <dlfcn.h>
#define _XOPEN_SOURCE 600 /* Single UNIX Specification, Version 3 */
#include <pthread.h>
#ifdef TAU_HAVE_CORESYMBOLICATION
#include "CoreSymbolication.h"
#endif
#endif /* __APPLE__ */

#if !defined(__APPLE__) && !defined(TAU_WINDOWS)
#include <dlfcn.h> /* dlsym(RTLD_DEFAULT, ...) for the Julia resolver */
#endif

#ifndef TAU_WINDOWS

#include <TAU.h>
#include <Profile/TauMetrics.h>
#include <Profile/TauSampling.h>
#include <Profile/TauBfd.h>
#include <tau_internal.h>

#include <sys/time.h>
#include <stdio.h>
#include <string.h>
#include <sstream>
#include <sys/types.h>
#include <signal.h>
#include <stdlib.h>
#include <strings.h>
#include <stdint.h>
#include <atomic>
#include <mutex>
#include <cinttypes>

/* Android didn't provide <ucontext.h> so we make our own */
#ifdef TAU_ANDROID
#include "TauJAPI.h"
#include "android_ucontext.h"
#else
#include <ucontext.h>
#endif

#include <string>
#include <vector>

#ifdef TAU_OPENMP
#include <omp.h>
#endif

#ifndef TAU_AIX
#include <sys/syscall.h>
#endif /* TAU_AIX */
#include <time.h>
#include <unistd.h>
#ifdef SIGEV_THREAD_ID
#ifndef sigev_notify_thread_id
#define sigev_notify_thread_id _sigev_un._tid
#endif /* ifndef sigev_notify_thread_id */
#endif /* ifdef SIGEV_THREAD_ID */

#define TAU_THOUSAND 1000
#define TAU_MILLION  1000000
#define TAU_BILLION  1000000000

#if defined(TAU_USE_PGS)
#include <pthread.h>
#endif

using namespace std;
using namespace tau;

extern FunctionInfo * Tau_create_thread_state_if_necessary(const char* thread_state);
extern FunctionInfo * Tau_create_thread_state_if_necessary_string(const string & thread_state);
extern "C" void Tau_ompt_resolve_callsite(FunctionInfo &fi, char * resolved_address);
extern "C" int Tau_get_usesMPI();

#ifdef TAU_MPI
extern "C" int PMPI_Initialized(int *inited);
#endif

#if defined(TAU_OPENMP) && !defined (TAU_USE_OMPT_TR6) && !defined (TAU_USE_OMPT_TR7) && !defined (TAU_USE_OMPT_5_0) && (defined(TAU_USE_OMPT) || defined (TAU_IBM_OMPT))
extern "C" int Tau_get_thread_omp_state(int tid);
#endif

//extern std::string * Tau_get_thread_ompt_state(int tid);

#if defined(TAU_OPENMP) && !defined(TAU_USE_OMPT)
extern "C" int Tau_get_thread_omp_state(int tid);
static string _gTauOmpStatesArray[17] = {
  "OMP_UNKNOWN",
  "OMP_OVERHEAD",
  "OMP_WORKING",
  "OMP_IMPLICIT_BARRIER",
  "OMP_EXPLICIT_BARRIER",
  "OMP_IDLE",
  "OMP_SERIAL",
  "OMP_REDUCTION",
  "OMP_LOCK_WAIT",
  "OMP_CRITICAL_WAIT",
  "OMP_ORDERED_WAIT",
  "OMP_ATOMIC_WAIT",
  "OMP_TASK_CREATE",
  "OMP_TASK_SCHEDULE",
  "OMP_TASK_SUSPEND",
  "OMP_TASK_STEAL",
  "OMP_TASK_FINISH"
};

static const string & gTauOmpStates(int index)
{
  if (index >= 1 && index <= 16) {
    return _gTauOmpStatesArray[index];
  }
  return _gTauOmpStatesArray[0];
}

#endif

/*
 see:
 http://ftp.gnu.org/old-gnu/Manuals/glibc-2.2.3/html_node/libc_463.html#SEC473
 for details.  When using SIGALRM and ITIMER_REAL on MareNostrum (Linux on
 PPC970MP) the network barfs.  When using ITIMER_PROF and SIGPROF, everything
 was fine...
 //int which = ITIMER_REAL;
 //int TAU_ALARM_TYPE = SIGALRM;
 */

/* always use SIGPROF, for now... */

//#if defined(PTHREADS) || defined(TAU_OPENMP)
int TAU_ITIMER_TYPE = ITIMER_PROF;
int TAU_ALARM_TYPE = SIGPROF;
//#else
//int TAU_ITIMER_TYPE = ITIMER_REAL;
//int TAU_ALARM_TYPE = SIGALRM;
//#endif

/*************************************
 * Shared Unwinder function prototypes.
 * These are internal to TAU and does
 *   not need to be extern "C"
 *************************************/
#ifdef TAU_UNWIND
extern void Tau_sampling_outputTraceCallstack(int tid, void *pc,
    void *context);
// *CWL* NOTE: This note applies to all implementations of the TAU context unwind -
//             The reason we unwind up to TAU_SAMP_NUM_ADDRESSES times is
//               because we cannot know, apriori, the exact number of function
//               calls made by TAU (eg. dependance on compilers) between the user
//               code representing that context to the point in TAU where we begin to
//               unwind the event context. All we know is we can safely drop
//               exactly 1 call layer, which explains the "skip" variable
//               (see TauSampling_libunwind). This layer is invariably
//               "Tau_sampling_event_start"
//
//             The same is not true for sampling, where the signal handler itself
//             provides the originating context.
extern void Tau_sampling_unwindTauContext(int tid, void **address);
extern void Tau_sampling_unwind(int tid, Profiler *profiler,
    void *pc, void *context, unsigned long stack[]);

#ifdef TAU_USE_LIBBACKTRACE
extern void Tau_sampling_unwind_init();
#endif

extern "C" bool unwind_cutoff(void **addresses, void *address) {
  // if the unwind depth is not "auto", then return
  if (TauEnv_get_ebs_unwind_depth() > 0) return false;
  bool found = false;
  for (int i=0; i<TAU_SAMP_NUM_ADDRESSES; i++) {
    if ((unsigned long)(addresses[i]) == (unsigned long)address) {
      //      printf("match found %p\n", address);
      found = true;
      break;
    }
  }
  return found;
}

#endif /* TAU_UNWIND */

/*********************************************************************
 * Tau Sampling Record Definition
 ********************************************************************/
typedef struct
{
  unsigned long pc;
  x_uint64 timestamp;
  double counters[TAU_MAX_COUNTERS];
  double counterDeltaStart[TAU_MAX_COUNTERS];
  double counterDeltaStop[TAU_MAX_COUNTERS];
  unsigned long deltaStart;
  unsigned long deltaStop;
} TauSamplingRecord;

struct CallSiteCandidate
{
  CallSiteCandidate(unsigned long * pc, unsigned int count, FunctionInfo * ctx) :
    pcStack(pc), sampleCount(count), tauContext(ctx)
  { }

  unsigned long * pcStack;
  unsigned int sampleCount;
  FunctionInfo * tauContext;
  double counters[TAU_MAX_COUNTERS];
};

struct CallSiteInfo
{
  CallSiteInfo(unsigned long _pc) : pc(_pc)
  { }

  unsigned long pc;
  int moduleIdx;
  char *name;
};

// *CWL* - Keeping this structure in case we need extra fields
struct CallStackInfo
{
  vector<CallSiteInfo*> callSites;
};

/*********************************************************************
 * Global Variables
 ********************************************************************/

// Map for sample callsite/intermediate names to FunctionInfo objects.
//   We need this for two reasons:
//   1. because multiple sample addresses can map to the same source
//      line.
//   2. because multiple candidate samples can belong to the same
//      TAU context and we need to determine if an intermediate
//      FunctionInfo object has already been created for that context.
static map<string, FunctionInfo *> *name2FuncInfoMap;

struct CallSiteCacheNode {
  bool resolved;
  TauBfdInfo info;
};

//typedef TAU_HASH_MAP<unsigned long, CallSiteCacheNode*> CallSiteCacheMap;
struct CallSiteCacheMap : public TAU_HASH_MAP<unsigned long, CallSiteCacheNode*>
{
  CallSiteCacheMap() {}
  virtual ~CallSiteCacheMap() {
    //Wait! We might not be done! Unbelieveable as it may seem, this map
	//could (and does sometimes) get destroyed BEFORE we have resolved the addresses. Bummer.
    Tau_destructor_trigger();
  }
};

/* Tracks whether TAU installed a sampling signal handler or created per-thread
 * POSIX timers so teardown skips sigaction/setitimer and avoids lazily
 * constructing TheThreadTimerMap() when sampling was never active. */
static std::atomic<bool> tau_sampling_signal_installed{false};

#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
static std::atomic<bool> tau_thread_timer_map_initialized{false};

struct ThreadTimerMap : public TAU_HASH_MAP<int, timer_t> {
  ThreadTimerMap() {};
  virtual ~ThreadTimerMap() {
    Tau_destructor_trigger();
  };
};

static ThreadTimerMap & TheThreadTimerMap() {
    static ThreadTimerMap threadTimerMap;
    return threadTimerMap;
}

static std::mutex & TheThreadTimerMapMutex() {
    static std::mutex thread_timer_map_mutex;
    return thread_timer_map_mutex;
}
#endif

struct DeferredInit {
  int tid;
  pid_t pid;

  public:
  DeferredInit(int tid, pid_t pid) : tid(tid), pid(pid) {};
};

typedef vector<DeferredInit> DeferredInitVector;

static DeferredInitVector & TheDeferredInitVector() {
  static DeferredInitVector vector;
  return vector;
}


static CallSiteCacheMap & TheCallSiteCache() {
  static CallSiteCacheMap map;
  return map;
}

struct ExternalLineNumberInfo {
  unsigned int offset;
  unsigned int line_number;
};

struct ExternalRangeNode {
  uintptr_t start;
  uintptr_t end;
  char * name;
  char * source_file_name;
  unsigned int line_number_size;
  ExternalLineNumberInfo * line_number_table;
};

typedef TAU_HASH_MAP<uintptr_t, ExternalRangeNode*> ExternalRangeMap;

static ExternalRangeMap & TheExternalRangeMap() {
  static ExternalRangeMap map;
  return map;
}

static std::mutex & TheExternalRangeMapMutex() {
  static std::mutex external_range_map_mutex;
  return external_range_map_mutex;
}

/* This structure holds the per-thread data for managing sampling results */

struct tau_sampling_flags {
  /* Sample processing enabled/disabled (atomic for cross-thread deferred
   * init/finalization and async-signal visibility). */
  std::atomic<int> samplingEnabled;
  /* Sample processing suspended/resumed */
  std::atomic<int> suspendSampling;
  long long numSamples;
  long long samplesDroppedTau;
  long long samplesDroppedSuspended;
  long long samplesDroppedNoTimer;
  long long samplesDroppedAlloc;
  // save the previous timestamp so that we can increment the accumulator
  // each time we get a sample
  double previousTimestamp[TAU_MAX_COUNTERS];
  /* The trace for this node, mulithreaded execution currently not supported? */
  FILE *ebsTrace;

  tau_sampling_flags() : samplingEnabled(0), suspendSampling(0), 
    numSamples(0), samplesDroppedTau(0), samplesDroppedSuspended(0), 
    samplesDroppedNoTimer(0), samplesDroppedAlloc(0),
    previousTimestamp(), ebsTrace(NULL) {
    
  };
};

/* Per-thread flag indicating that the calling thread is inside an EBS
 * sampling signal handler (itimer/POSIX timer or PAPI overflow). Queried by
 * metric backends and shared lookups to take strictly non-blocking,
 * allocation-free paths during signal delivery. Materialized on thread
 * sampling setup so the first access does not occur inside a signal handler. */
static thread_local volatile sig_atomic_t tau_in_sampling_handler = 0;

/* Trivial per-thread teardown latch (no destructor, so its storage outlives
 * non-trivial C++ thread_local destructors). Set once thread TLS teardown
 * begins so late SIGPROF interrupts during pthread_exit / tcache shutdown
 * return immediately without touching TLS caches or heap state. */
static thread_local volatile sig_atomic_t tau_sampling_thread_exiting = 0;

/* depending on the compiler support, use the fastest solution */


#ifdef TAU_USE_TLS
// It's not possible to access a thread_local variable directly from another thread,
// so in order to allow one thread to start sampling on another thread (for deferred init
// with MPI), we need to maintain a map through which one thread can get another thread's flags.
struct tau_sampling_flagsMap : map<int, tau_sampling_flags*> {
    tau_sampling_flagsMap() {}
    
    virtual ~tau_sampling_flagsMap(){
        Tau_destructor_trigger();
    }
};

// Returns map from thread ID to flags
static tau_sampling_flagsMap & tau_sampling_tls_flags_map(){
	static tau_sampling_flagsMap theFlagsMap;
	return theFlagsMap;
}

// Mutex to protect flags map
static std::mutex & TheSamplingFlagsMapMutex() {
    static std::mutex sampling_flags_map_mutex;
    return sampling_flags_map_mutex;
}

/* Per-thread fast-path cache for the calling thread's flags and TAU tid.
 * Populated in normal context (Tau_sampling_init / Tau_sampling_defer_init)
 * before arming timers so async signal handlers never acquire
 * TheSamplingFlagsMapMutex() or allocate heap memory. */
static thread_local struct tau_sampling_flags * tls_sampling_flags_cache = NULL;
static thread_local int tls_sampling_flags_tid = -1;

struct TauSamplingThreadTeardownGuard {
    void touch() {}
    ~TauSamplingThreadTeardownGuard() {
        tau_sampling_thread_exiting = 1;
        std::atomic_signal_fence(std::memory_order_seq_cst);
        struct tau_sampling_flags * cached = tls_sampling_flags_cache;
        if (cached != NULL) {
            cached->samplingEnabled.store(0, std::memory_order_release);
            tls_sampling_flags_cache = NULL;
            tls_sampling_flags_tid = -1;
        }
    }
};
static thread_local TauSamplingThreadTeardownGuard tau_sampling_teardown_guard;

struct tau_sampling_flags * tau_sampling_flags_by_tid(int tid) {
    // Fast path: check this thread's TLS cache before touching RtsLayer or
    // mutexes. tls_sampling_flags_tid is only populated for this thread's own
    // registered ID, so a match is safe on both normal and signal paths.
    if (tls_sampling_flags_cache != NULL && tls_sampling_flags_tid == tid) {
        return tls_sampling_flags_cache;
    }

    // Never acquire a mutex or allocate heap memory from an async signal handler.
    if (tau_in_sampling_handler) {
        return NULL;
    }

    // Otherwise, check the map under a tightly scoped lock.
    struct tau_sampling_flags * result;
    {
        std::lock_guard<std::mutex> guard(TheSamplingFlagsMapMutex());
        tau_sampling_flagsMap & flagsMap = tau_sampling_tls_flags_map();
        auto it = flagsMap.find(tid);
        if (it == flagsMap.end()) {
            // Not in map; create and store
            result = new struct tau_sampling_flags();
            flagsMap[tid] = result;
        } else {
            // In map
            result = it->second;
        }
    }

    if (RtsLayer::isCurrentThread(tid)) {
        tls_sampling_flags_cache = result;
        tls_sampling_flags_tid = tid;
    }

    return result;
}

struct tau_sampling_flags *tau_sampling_flags(void) {
    return tau_sampling_flags_by_tid(RtsLayer::unsafeThreadId());
}

static inline struct tau_sampling_flags * tau_sampling_get_handler_flags(int *out_tid) {
    struct tau_sampling_flags * flags = tls_sampling_flags_cache;
    int tid = tls_sampling_flags_tid;
    if (flags == NULL || tid < 0) {
        return NULL;
    }
    *out_tid = tid;
    return flags;
}

#elif defined(TAU_USE_DTLS)
// thread local storage
__declspec(thread) struct tau_sampling_flags tau_sampling_tls_flags;
static inline struct tau_sampling_flags *tau_sampling_flags(void)
{ return &tau_sampling_tls_flags; }
static inline struct tau_sampling_flags * tau_sampling_get_handler_flags(int *out_tid)
{
    int tid = RtsLayer::tryThreadId();
    if (tid < 0) {
        return NULL;
    }
    *out_tid = tid;
    return &tau_sampling_tls_flags;
}
#elif defined(TAU_USE_PGS)
// pthread specific
pthread_key_t tau_sampling_tls_key;
static inline struct tau_sampling_flags *tau_sampling_flags(void)
{ return (struct tau_sampling_flags*)(pthread_getspecific(tau_sampling_tls_key)); }
static inline struct tau_sampling_flags * tau_sampling_get_handler_flags(int *out_tid)
{
    struct tau_sampling_flags * flags = (struct tau_sampling_flags*)(pthread_getspecific(tau_sampling_tls_key));
    if (flags == NULL) {
        return NULL;
    }
    int tid = RtsLayer::tryThreadId();
    if (tid < 0) {
        return NULL;
    }
    *out_tid = tid;
    return flags;
}
#else
// worst case - vector of flags, one for each thread.
static std::mutex & TheSamplingFlagsListMutex() {
    static std::mutex sampling_flags_list_mutex;
    return sampling_flags_list_mutex;
}
struct tau_sampling_flagsList : vector<tau_sampling_flags*> {
    tau_sampling_flagsList(){
         (void)TheSamplingFlagsListMutex();
      }
     virtual ~tau_sampling_flagsList(){
         Tau_destructor_trigger();
     }
   };
static tau_sampling_flagsList & tau_sampling_tls_flags(){
	static tau_sampling_flagsList theFlagsList;
	return theFlagsList;
}
static inline struct tau_sampling_flags *tau_sampling_flags(void)
{ 
    if (tau_in_sampling_handler) {
        int tid = RtsLayer::tryThreadId();
        if (tid < 0) {
            return NULL;
        }
        std::unique_lock<std::mutex> guard(TheSamplingFlagsListMutex(), std::try_to_lock);
        if (!guard.owns_lock() || (size_t)tid >= tau_sampling_tls_flags().size()) {
            return NULL;
        }
        return tau_sampling_tls_flags()[tid];
    }
    int tid = RtsLayer::unsafeLocalThreadId();
    if (tid < 0) {
        return NULL;
    }
    std::lock_guard<std::mutex> guard(TheSamplingFlagsListMutex());
    while (tau_sampling_tls_flags().size() <= (size_t)tid) {
        tau_sampling_tls_flags().push_back(new struct tau_sampling_flags());
    }
    return tau_sampling_tls_flags()[tid];
}
static inline struct tau_sampling_flags * tau_sampling_get_handler_flags(int *out_tid)
{
    int tid = RtsLayer::tryThreadId();
    if (tid < 0) {
        return NULL;
    }
    std::unique_lock<std::mutex> guard(TheSamplingFlagsListMutex(), std::try_to_lock);
    if (!guard.owns_lock() || (size_t)tid >= tau_sampling_tls_flags().size()) {
        return NULL;
    }
    *out_tid = tid;
    return tau_sampling_tls_flags()[tid];
}
#endif

#ifndef TAU_USE_TLS
#ifdef TAU_MPI
#warning "Without TLS support, deferred thread sampling initialization will not be supported."
#endif
struct tau_sampling_flags * tau_sampling_flags_by_tid(int tid) {
    return tau_sampling_flags();
}
#endif //!TAU_USE_TLS

static std::mutex & TheSamplingThrInitMutex() {
    static std::mutex sampling_thr_init_mutex;
    return sampling_thr_init_mutex;
}
/* Use byte elements rather than std::vector<bool> so concurrent threads cannot
 * corrupt adjacent bits or write into a freed bitset buffer across growth. */
struct sampThrInit : vector<uint8_t> {
    sampThrInit() {
        (void)TheSamplingThrInitMutex();
    }
    virtual ~sampThrInit() {
        Tau_destructor_trigger();
    }
};
static sampThrInit & samplingThrInitialized() {
    static sampThrInit theSamplingThrInitializedList;
    return theSamplingThrInitializedList;
}
static thread_local int tls_sampling_init_tid = -1;
static thread_local uint8_t tls_sampling_init_val = 0;

static inline bool getSamplingThrInitialized(int tid) {
    if (tid < 0) {
        return false;
    }
    if (tls_sampling_init_tid == tid && tls_sampling_init_val) {
        return true;
    }
    bool val;
    {
        std::lock_guard<std::mutex> guard(TheSamplingThrInitMutex());
        sampThrInit & vec = samplingThrInitialized();
        val = ((size_t)tid < vec.size()) ? (vec[tid] != 0) : false;
    }
    if (val && RtsLayer::isCurrentThread(tid)) {
        tls_sampling_init_tid = tid;
        tls_sampling_init_val = 1;
    }
    return val;
}
static inline void setSamplingThrInitialized(int tid, bool value) {
    if (tid < 0) {
        return;
    }
    {
        std::lock_guard<std::mutex> guard(TheSamplingThrInitMutex());
        sampThrInit & vec = samplingThrInitialized();
        if ((size_t)tid >= vec.size()) {
            vec.resize((size_t)tid + 1, 0);
        }
        vec[tid] = value ? 1 : 0;
    }
    if (RtsLayer::isCurrentThread(tid)) {
        tls_sampling_init_tid = tid;
        tls_sampling_init_val = value ? 1 : 0;
    }
}

/* The trace for this node, mulithreaded execution currently not supported */
//FILE *ebsTrace[TAU_MAX_THREADS] = { NULL };

/* we need a process-wide flag for disabling sampling at program exit. */
static std::atomic<int> collectingSamples{0};

// When we register our signal handler, we have to save any existing handler,
// so that we can call it when we are done.
static struct sigaction application_sa;


/*********************************************************************
 * Get the architecture specific PC
 ********************************************************************/

#if __WORDSIZE == 32
#define UCONTEXT_REG(uc, reg) ((uc)->uc_mcontext.uc_regs->gregs[reg])
#else
#define UCONTEXT_REG(uc, reg) ((uc)->uc_mcontext.gp_regs[reg])
#endif

#define PPC_REG_PC 32

#if (defined(sun) || defined(__APPLE__) ||  (!defined(TAU_BGP) && !defined(TAU_BGQ) && !defined(__x86_64__) && \
    !defined(i386) && !defined(__ia64__) && !defined(__powerpc64__) && \
	!defined(__powerpc__) && !defined(__arm__) && !defined(__aarch64__)))
static void issueUnavailableWarning(const char *text)
{
  static bool warningIssued = false;
  if (!warningIssued) {
    fprintf(stderr, "%s", text);
    warningIssued = true;
  }
}
#endif

unsigned long get_pc(void *p)
{
  unsigned long pc;

/* SUN SUPPORT */

#ifdef sun
  issueUnavailableWarning("Warning, TAU Sampling does not work on Solaris\n");
  return 0;

/* APPLE SUPPORT */

#elif __APPLE__
/*
  issueUnavailableWarning("Warning, TAU Sampling works on Apple, but symbol lookup using BFD might not.\n");
  */
  ucontext_t *uct = (ucontext_t *)p;
  //printf("%p\n", uct->uc_mcontext->__ss.__rip);
  //Careful here, we need to support ppc macs as well.
#if defined(_STRUCT_X86_THREAD_STATE64) && !defined(__i386__)
  pc = uct->uc_mcontext->__ss.__rip;
#elif defined (__i386__)
  pc = uct->uc_mcontext->__ss.__eip;
#elif defined (__arm64__)
  pc = uct->uc_mcontext->__ss.__pc;
#else
  pc = uct->uc_mcontext->__ss.__srr0;
#endif /* defined(_STRUCT_X86_THREAD_STATE64) && !defined(__i386__) */
  return pc;

/* AIX SUPPORT */

#elif _AIX
/*
  issueUnavailableWarning("Warning, TAU Sampling does not work on AIX\n");
  return 0;
*/
  ucontext_t *uct = (ucontext_t *)p;

  //pc = uct->uc_mcontext->jmp_context.iar;
  if (uct != NULL)
    pc = uct->uc_mcontext.jmp_context.iar;
  else
    pc = 0;
  // printf("pc = %p\n", pc);
  //pc = (((os_ucontext*)(uct))->uc_mcontext.jmp_context.iar);
  return pc;

/* EVERYTHING ELSE SUPPORT */

#else
  ucontext_t *uc = (ucontext_t *)p;
  struct sigcontext *sc;
  sc = (struct sigcontext *)&uc->uc_mcontext;
#ifdef TAU_BGP
  //  pc = (unsigned long)sc->uc_regs->gregs[PPC_REG_PC];
  pc = (unsigned long)UCONTEXT_REG(uc, PPC_REG_PC);
# elif defined(TAU_BGQ)
  //  201203 - Thanks to the Open|Speedshop team!
  pc = (unsigned long)((struct pt_regs *)(((&(uc->uc_mcontext))->regs))->nip);
# elif __x86_64__
  pc = (unsigned long)sc->rip;
# elif i386
  pc = (unsigned long)sc->eip;
# elif __ia64__
  pc = (unsigned long)sc->sc_ip;
# elif __powerpc64__
  // it could possibly be "link" - but that is supposed to be the return address.
  pc = (unsigned long)sc->regs->nip;
# elif __powerpc__
  // it could possibly be "link" - but that is supposed to be the return address.
  pc = (unsigned long)sc->regs->nip;
# elif __arm__
  pc = (unsigned long)sc->arm_pc;
# elif __aarch64__
  pc = (unsigned long)sc->pc;
# elif __riscv
  pc = ((ucontext_t *)p)->uc_mcontext.__gregs[REG_PC];
# elif __NEC__
  pc = (unsigned long)sc->IC;
#elif defined(TAU_FUJITSU)
  pc = ((struct sigcontext *)p)->sigc_regs.tpc;
# else
  issueUnavailableWarning("Warning, TAU Sampling does not work on unknown platform.\n");
  return 0;
# endif /* TAU_BGP, BGQ, __x86_64__, i386, __ia64__, __powerpc64__, __powerpc__, __arm__ */
  return pc;
#endif /* sun, APPLE, AIX */
}

extern "C" FILE* Tau_sampling_get_ebsTrace()
{
  struct tau_sampling_flags *flags = tau_sampling_flags();
  return flags ? flags->ebsTrace : NULL;
}

extern "C" void Tau_sampling_suspend(int tid)
{
  struct tau_sampling_flags *flags = tau_sampling_flags_by_tid(tid);
  if (flags) {
    flags->suspendSampling.store(1, std::memory_order_release);
  }
}

extern "C" void Tau_sampling_resume(int tid)
{
  struct tau_sampling_flags *flags = tau_sampling_flags_by_tid(tid);
  if (flags) {
    flags->suspendSampling.store(0, std::memory_order_release);
  }
}

extern "C" void Tau_sampling_timer_pause() {
#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
  if (!tau_thread_timer_map_initialized.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> guard(TheThreadTimerMapMutex());
  auto it = TheThreadTimerMap().find(RtsLayer::getTid());
  if(it != TheThreadTimerMap().end()) {
    struct itimerspec ts;
    ts.it_interval.tv_nsec = ts.it_value.tv_nsec = 0;
    ts.it_interval.tv_sec  = ts.it_value.tv_sec  = 0;
    TAU_VERBOSE("Pausing timer on thread %d\n", RtsLayer::getTid());
    int ret = timer_settime(it->second, 0, &ts, NULL);
    if(ret != 0) {
      fprintf(stderr, "TAU: Failed to pause timer\n");
    }
  }
#endif
}

extern "C" void Tau_sampling_timer_resume() {
#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
  if (!tau_thread_timer_map_initialized.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> guard(TheThreadTimerMapMutex());
  auto it = TheThreadTimerMap().find(RtsLayer::getTid());
  if(it != TheThreadTimerMap().end()) {
    int threshold = TauEnv_get_ebs_period();
    struct itimerspec ts;
    ts.it_interval.tv_nsec = ts.it_value.tv_nsec = (threshold % TAU_MILLION) * TAU_THOUSAND;
    ts.it_interval.tv_sec  = ts.it_value.tv_sec  = threshold / TAU_MILLION;
    TAU_VERBOSE("Resuming timer on thread %d\n", RtsLayer::getTid());
    int ret = timer_settime(it->second, 0, &ts, NULL);
    if(ret != 0) {
      fprintf(stderr, "TAU: Failed to resume timer\n");
    }
  }
#endif
}

// TODO: Why is this here?  For HPC Toolkit?
extern "C" void Tau_sampling_dlopen()
{
  fprintf(stderr, "TAU: got a dlopen\n");
}

/*******************************************
 * EBS Tracing Input/Output Routines
 *******************************************/

void Tau_sampling_outputTraceHeader(int tid)
{
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "# Format version: 0.2\n");
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace,
      "# $ | <timestamp> | <delta-begin> | <delta-end> | <metric 1> ... <metric N> | <tau callpath> | <location> [ PC callstack ]\n");
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace,
      "# %% | <delta-begin metric 1> ... <delta-begin metric N> | <delta-end metric 1> ... <delta-end metric N> | <tau callpath>\n");
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "# Metrics:");
  for (int i = 0; i < Tau_Global_numCounters; i++) {
    const char *name = TauMetrics_getMetricName(i);
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, " %s", name);
  }
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "\n");
}

void Tau_sampling_outputTraceCallpath(int tid)
{
  Profiler *profiler = TauInternal_CurrentProfiler(tid);
  // *CWL* 2012/3/18 - EBS traces cannot handle callsites for now. Do not track.
  if ((profiler->CallPathFunction != NULL) && (TauEnv_get_callpath())) {
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%lld", profiler->CallPathFunction->GetFunctionId());
  } else if (profiler->ThisFunction != NULL) {
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%lld", profiler->ThisFunction->GetFunctionId());
  }
}

void Tau_sampling_flushTraceRecord(int tid, TauSamplingRecord *record, void *pc, ucontext_t *context)
{
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "$ | %lld | ", record->timestamp);

#ifdef TAU_EXP_DISABLE_DELTAS
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "0 | 0 | ");
#else
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%lu | %lu | ", record->deltaStart, record->deltaStop);
#endif

  for (int i = 0; i < Tau_Global_numCounters; i++) {
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%.16G ", record->counters[i]);
  }

  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "| ");

  /* *CWL* - consider a check for TauEnv_get_callpath() here */
  Tau_sampling_outputTraceCallpath(tid);

  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, " | %p", (void*)(record->pc));

#ifdef TAU_UNWIND
  if (TauEnv_get_ebs_unwind() == 1) {
    Tau_sampling_outputTraceCallstack(tid, pc, context);
  }
#endif /* TAU_UNWIND */

  // do nothing?
  //fprintf(tau_sampling_flags()->ebsTrace, "");
}

void Tau_sampling_outputTraceStop(int tid, Profiler *profiler, double *stopTime)
{
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%% | ");

  for (int i = 0; i < Tau_Global_numCounters; i++) {
    double startTime = profiler->StartTime[i];    // gtod must be counter 0
    x_uint64 start = (x_uint64)startTime;
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%lld ", start);
  }
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "| ");

  for (int i = 0; i < Tau_Global_numCounters; i++) {
    x_uint64 stop = (x_uint64)stopTime[i];
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "%lld ", stop);
  }
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "| ");

  Tau_sampling_outputTraceCallpath(tid);
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "\n");
}

/*********************************************************************
 * Write Maps file for EBS Traces
 ********************************************************************/
int Tau_sampling_write_maps(int tid, int restart)
{
  const char *profiledir = TauEnv_get_profiledir();

  int node = RtsLayer::myNode();
  node = 0;
  char filename[4096];
  snprintf(filename, sizeof(filename),  "%s/ebstrace.map.%d.%d.%d.%d", profiledir, RtsLayer::getPid(), node, RtsLayer::myContext(), tid);

  FILE *output = fopen(filename, "a");

  FILE *mapsfile = fopen("/proc/self/maps", "r");
  if (mapsfile == NULL) {
    return -1;
  }

  char line[4096];
  char * str;
  while (!feof(mapsfile)) {
    str = fgets(line, 4096, mapsfile);
    if (str != NULL) {
      unsigned long start, end, offset;
      char module[4096];
      char perms[5];
      module[0] = 0;

      sscanf(line, "%lx-%lx %s %lx %*s %*u %[^\n]", &start, &end, perms, &offset, module);

      if (*module && ((strcmp(perms, "r-xp") == 0) || (strcmp(perms, "rwxp") == 0))) {
        fprintf(output, "%s %p %p %lu\n", module, (void*)start, (void*)end, offset);
      }
    }
  }
  fclose(output);

  return 0;
}

void Tau_sampling_outputTraceDefinitions(int tid)
{
  const char *profiledir = TauEnv_get_profiledir();
  char filename[4096];
  int node = RtsLayer::myNode();
  node = 0;
  snprintf(filename, sizeof(filename),  "%s/ebstrace.def.%d.%d.%d.%d", profiledir, RtsLayer::getPid(), node, RtsLayer::myContext(), tid);

  FILE *def = fopen(filename, "w");

  fprintf(def, "# Format:\n");
  fprintf(def, "# <id> | <name>\n");

  for (vector<FunctionInfo *>::iterator it = TheFunctionDB().begin(); it != TheFunctionDB().end(); it++) {
    FunctionInfo *fi = *it;
    if (strlen(fi->GetType()) > 0) {
      fprintf(def, "%lld | %s %s\n", fi->GetFunctionId(), fi->GetName(), fi->GetType());
    } else {
      fprintf(def, "%lld | %s\n", fi->GetFunctionId(), fi->GetName());
    }
  }
  fclose(def);

  /* write out the executable name at the end */
  char buffer[4096];
  memset(buffer, 0, 4096);
  int rc = readlink("/proc/self/exe", buffer, 4096);
  if (rc == -1) {
    fprintf(stderr, "TAU Sampling: Error, unable to read /proc/self/exe\n");
  } else {
    buffer[rc] = 0;
    fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "# exe: %s\n", buffer);
  }

  /* write out the node number */
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "# node: %d\n", RtsLayer::myNode());
  fprintf(tau_sampling_flags_by_tid(tid)->ebsTrace, "# thread: %d\n", tid);

  fclose(tau_sampling_flags_by_tid(tid)->ebsTrace);

#if (defined (TAU_BGP) || (TAU_BGQ))
  /* do nothing */
#else
  Tau_sampling_write_maps(tid, 0);
#endif /* TAU_BGP || TAU_BGQ */

}

void Tau_sampling_handle_sampleTrace(void *pc, ucontext_t *context, int tid,
                                     struct tau_sampling_flags *flags)
{

#ifdef TAU_USE_HPCTOOLKIT
  // *CWL* - special case for HPCToolkit because it relies on
  //         the runtime, or unwinding does not happen.
  if (hpctoolkit_process_started == 0) {
    printf("nope, quitting\n");
    return;
  }
#endif /* TAU_USE_HPCTOOLKIT */

  TauSamplingRecord theRecord;
  Profiler *profiler = TauInternal_CurrentProfiler(tid);
  if (profiler == NULL) {
    flags->samplesDroppedNoTimer++;
    return;
  }

  struct timeval tp;
  gettimeofday(&tp, 0);
  x_uint64 timestamp = ((x_uint64)tp.tv_sec * (x_uint64)1e6 + (x_uint64)tp.tv_usec);

  theRecord.timestamp = timestamp;
  theRecord.pc = (unsigned long)pc;
  theRecord.deltaStart = 0;
  theRecord.deltaStop = 0;

  double startTime = profiler->StartTime[0];    // gtod must be counter 0
  theRecord.deltaStart = (x_uint64)startTime;
  theRecord.deltaStop = 0;

  double values[TAU_MAX_COUNTERS];
  TauMetrics_getMetrics(tid, values, 0);
  for (int i = 0; i < Tau_Global_numCounters; i++) {
    theRecord.counters[i] = values[i];
    startTime = profiler->StartTime[i];
    theRecord.counterDeltaStart[i] = (x_uint64)startTime;
    theRecord.counterDeltaStop[i] = 0;
  }

  Tau_sampling_flushTraceRecord(tid, &theRecord, pc, context);

  /* set this to get the stop event */
  profiler->needToRecordStop = 1;

  /* if we are doing EBS sampling, set whether we want inclusive samples */
  /* that is, main->foo->mpi_XXX is a sample for main, foo and mpi_xxx */
  if (TauEnv_get_ebs_inclusive() > 0) {
    profiler = (Profiler *)Tau_query_parent_event(profiler);
    while (profiler != NULL) {
      profiler->needToRecordStop = 1;
      profiler = (Profiler *)Tau_query_parent_event(profiler);
    }
  }
}

/*********************************************************************
 * EBS Profiling Functions
 ********************************************************************/

void Tau_sampling_internal_initName2FuncInfoMapIfNecessary()
{
  static bool name2FuncInfoMapInitialized = false;
  if (!name2FuncInfoMapInitialized) {
    RtsLayer::LockEnv();
    name2FuncInfoMap = new map<string, FunctionInfo *>();
    name2FuncInfoMapInitialized = true;
    RtsLayer::UnLockEnv();
  }
}

char *Tau_sampling_getShortSampleName(const char *sampleName)
{
  return NULL;
}

#ifdef TAU_BFD
int Tau_get_lineno_for_function(tau_bfd_handle_t bfd_handle, unsigned long probeAddr, char const * funcname);
#else /* TAU_BFD */
int Tau_get_lineno_for_function(tau_bfd_handle_t bfd_handle, unsigned long probeAddr, char const * funcname) {
  return 10;
}
#endif /* TAU_BFD */

// Flag to check whether any external range has been registered
// (if not, can skip lookup)
static bool is_any_external_range_registered(bool set) {
    static bool result = false;
    if(set) {
      result = true;
    }
    return result;
}

// Check if an address is in an external range
ExternalRangeNode * lookup_external_range(uintptr_t addr) {
  static thread_local ExternalRangeMap * local_map = new ExternalRangeMap;

  if(!is_any_external_range_registered(false)) {
    return NULL;
  }

  // Ranges are keyed by start address in an ordered map, so the only candidate for
  // addr is the LAST range whose start is <= addr. upper_bound() gives the first
  // start > addr, so step back one to get it.
  
  // First, check local cache
  auto it = local_map->upper_bound(addr);
  // If in local cache, return from cache
  if(it != local_map->begin()) {
    ExternalRangeNode * node = (--it)->second;
    if(addr >= node->start && addr <= node->end) {
      return node;
    }
  }

  // Otherwise, look up in global map.
  {
    std::lock_guard<std::mutex> guard(TheExternalRangeMapMutex());
    auto global_it = TheExternalRangeMap().upper_bound(addr);
    if(global_it != TheExternalRangeMap().begin()) {
      ExternalRangeNode * node = (--global_it)->second;
      if(addr >= node->start && addr <= node->end) {
        // If match, store in local cache and return.
        local_map->emplace(node->start, node);
        return node;
      }
    }
  }
  return NULL;
}

void Tau_sampling_register_external_range(uintptr_t start, uintptr_t end, char * funcname, char * filename, unsigned int line_number_size, unsigned int * line_number_table) {
  is_any_external_range_registered(true);
  ExternalRangeNode * node = new ExternalRangeNode;
  node->start = start;
  node->end = end;
  node->name = funcname;
  node->source_file_name = filename;
  node->line_number_size = line_number_size;
  if(line_number_size > 0) {
    size_t table_offset = 0;
    node->line_number_table = (ExternalLineNumberInfo *)malloc(line_number_size*sizeof(ExternalLineNumberInfo));
    for(unsigned int line_entry = 0; line_entry < line_number_size; line_entry++) {
        node->line_number_table[line_entry].offset = line_number_table[table_offset++];
        node->line_number_table[line_entry].line_number = line_number_table[table_offset++];
    }                         
  } else {
    node->line_number_table = NULL;
  }
  std::lock_guard<std::mutex> guard(TheExternalRangeMapMutex());
  TheExternalRangeMap().emplace(start, node);
}                                                              

#if !defined(__APPLE__) && !defined(TAU_WINDOWS)
// Mirror of jl_frame_t from Julia's src/julia_internal.h
struct Tau_julia_frame_t {
  char * func_name;
  char * file_name;
  int line;
  void * ci;
  int fromC;
  int inlined;
};

typedef int (*Tau_jl_getFunctionInfo_t)(Tau_julia_frame_t ** frames, uintptr_t pointer, int skipC, int noInline);
typedef int (*Tau_jl_is_initialized_t)(void);

static Tau_jl_getFunctionInfo_t Tau_sampling_get_julia_resolver() {
  static Tau_jl_getFunctionInfo_t getFunctionInfo = NULL;
  static Tau_jl_is_initialized_t isInitialized = NULL;
  static std::once_flag lookup_once;
  std::call_once(lookup_once, []() {
    if (!TauEnv_get_ebs_julia_resolve()) {
      TAU_VERBOSE("TAU: Julia sample resolution disabled by TAU_EBS_JULIA_RESOLVE\n");
      return;
    }
    getFunctionInfo = (Tau_jl_getFunctionInfo_t)dlsym(RTLD_DEFAULT, "jl_getFunctionInfo");
    isInitialized = (Tau_jl_is_initialized_t)dlsym(RTLD_DEFAULT, "jl_is_initialized");
    if (getFunctionInfo == NULL || isInitialized == NULL) {
      getFunctionInfo = NULL;
      TAU_VERBOSE("TAU: Julia runtime not found; Julia sample resolution not available\n");
    } else {
      TAU_VERBOSE("TAU: Using Julia runtime to resolve unresolved sample addresses\n");
    }
  });
  if (getFunctionInfo == NULL || !isInitialized()) {
    return NULL;
  }
  return getFunctionInfo;
}

static bool Tau_sampling_resolve_julia(uintptr_t addr, TauBfdInfo & info) {
  Tau_jl_getFunctionInfo_t getFunctionInfo = Tau_sampling_get_julia_resolver();
  if (getFunctionInfo == NULL) {
    return false;
  }
  Tau_julia_frame_t * frames = NULL;
  int n_frames = getFunctionInfo(&frames, addr, 0, 0);
  bool resolved = false;
  for (int i = n_frames - 1; i >= 0; --i) {
    Tau_julia_frame_t & frame = frames[i];
    if (!resolved && frame.func_name != NULL && !frame.fromC) {
      resolved = true;
      info.probeAddr = addr;
      info.funcname = strdup(frame.func_name);
      info.filename = frame.file_name != NULL ? strdup(frame.file_name) : "";
      info.lineno = frame.line > 0 ? frame.line : 0;
    }
    free(frame.func_name);
    free(frame.file_name);
  }
  free(frames);
  return resolved;
}
#endif /* !__APPLE__ && !TAU_WINDOWS */

extern "C"
CallSiteInfo * Tau_sampling_resolveCallSite(unsigned long addr, char const * tag,
    char const * childName, char **newShortName, bool addAddress)
{
  TauInternalFunctionGuard protects_this_function;
  int printMessage=0;
  if (strcmp(tag, "UNWIND") == 0) {
    // if we are dealing with callsites, adjust for the fact that the
    //   return address is the next instruction.
    addr -= 1;
  }
  CallSiteInfo * callsite = new CallSiteInfo(addr);

  CallSiteCacheMap & callSiteCache = TheCallSiteCache();
  // Look up the cached entry under LockDB; resolve outside LockDB so
  // dynamic-loader calls (dladdr on macOS, dlsym for Julia) never run
  // while holding LockDB.
  CallSiteCacheNode * node = NULL;
  RtsLayer::LockDB();
  {
    CallSiteCacheMap::iterator it = callSiteCache.find(addr);
    if (it != callSiteCache.end()) {
      node = it->second;
    }
  }
  RtsLayer::UnLockDB();

  if (!node) {
    CallSiteCacheNode * candidate = new CallSiteCacheNode;
#if defined(__APPLE__)
#if defined(TAU_HAVE_CORESYMBOLICATION)
    candidate->resolved = Tau_coresymbolication_resolveInfo(addr, candidate->info);
#else
    Dl_info info;
    int rc = dladdr((const void *)addr, &info);
    if (rc == 0) {
      candidate->resolved = false;
    } else {
      candidate->resolved = true;
      candidate->info.probeAddr = addr;
      candidate->info.filename = strdup(info.dli_fname);
      candidate->info.funcname = strdup(info.dli_sname);
      candidate->info.lineno = 0; // Apple doesn't give us line numbers.
    }
#endif
#else
    if (TauEnv_get_bfd_lookup()) {
      candidate->resolved = Tau_bfd_resolveBfdInfo(Tau_bfd_getDefaultUnit(), addr, candidate->info);
    } else {
      candidate->resolved = false;
    }
    if(!candidate->resolved) {
      candidate->resolved = Tau_sampling_resolve_julia(addr, candidate->info);
    }
    if(!candidate->resolved) {
      if(is_any_external_range_registered(false)) {
          ExternalRangeNode * external_range = lookup_external_range(addr);  
          if(external_range != NULL) {
              candidate->resolved = true;
              candidate->info.probeAddr = addr;
              if(external_range->source_file_name != NULL) {
                candidate->info.filename = strdup(external_range->source_file_name);
              } else {
                candidate->info.filename = "";
              }
              candidate->info.funcname = strdup(external_range->name);
              candidate->info.lineno = 0;
              for(unsigned int line_entry = 0; line_entry < external_range->line_number_size; ++line_entry) {
                const ExternalLineNumberInfo & line_info = external_range->line_number_table[line_entry];
                uintptr_t subrange_end = external_range->start + line_info.offset;
                if(subrange_end > addr) {
                  candidate->info.lineno = line_info.line_number;
                  break;
                }
              }
          }
      }
    }
#endif
    RtsLayer::LockDB();
    CallSiteCacheMap::iterator it = callSiteCache.find(addr);
    if (it != callSiteCache.end() && it->second != NULL) {
      node = it->second;
      delete candidate;
    } else {
      callSiteCache[addr] = candidate;
      node = candidate;
      printMessage = 1;
    }
    RtsLayer::UnLockDB();
  }

  char * buff = NULL;

  // if the node was found by BFD, populate the callsite node
  if (node->resolved) {
    TauBfdInfo & resolvedInfo = node->info;
    // prevent some crashes due to not fully resolved locations
    if (resolvedInfo.funcname == NULL) {
	    resolvedInfo.funcname = "";
    }
    if (resolvedInfo.filename == NULL) {
	    resolvedInfo.filename = "";
    }
    char lineno[32];
    snprintf(lineno, sizeof(lineno),  "%d", resolvedInfo.lineno);
    // make sure we allocate enough space for the buffer!!!!
    if (childName) {
        if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FILE) {
            buff = (char*)malloc(strlen(tag) + strlen(childName) +
                    strlen(resolvedInfo.filename) + 32);
            sprintf(buff, "[%s] %s [@] [{%s} {0}]",
                tag, childName, resolvedInfo.filename);
        } else if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FUNCTION) {
            buff = (char*)malloc(strlen(tag) + strlen(childName) +
                    strlen(resolvedInfo.funcname) + strlen(resolvedInfo.filename) +
                    strlen(lineno) + 32);
            sprintf(buff, "[%s] %s [@] %s [{%s} {0}]",
                tag, childName, resolvedInfo.funcname,
                resolvedInfo.filename);
        } else if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FUNCTION_LINE) {
            buff = (char*)malloc(strlen(tag) + strlen(childName) +
                    strlen(resolvedInfo.funcname) + strlen(resolvedInfo.filename) +
                    strlen(lineno) + 32);
            sprintf(buff, "[%s] %s [@] %s [{%s} {%d}]",
                tag, childName, resolvedInfo.funcname,
                resolvedInfo.filename, Tau_get_lineno_for_function(Tau_bfd_getDefaultUnit(), addr, resolvedInfo.funcname));
        } else { // Line resolution
            buff = (char*)malloc(strlen(tag) + strlen(childName) +
                    strlen(resolvedInfo.funcname) +
                    strlen(resolvedInfo.filename) +
                    strlen(lineno) + 32);
            sprintf(buff, "[%s] %s [@] %s [{%s} {%d}]",
                tag, childName, resolvedInfo.funcname,
                resolvedInfo.filename, resolvedInfo.lineno);
        }
    } else {
        if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FILE) {
            buff = (char*)malloc(strlen(tag) +
                    strlen(resolvedInfo.filename) + 32);
            sprintf(buff, "[%s] [{%s} {0}]",
                tag, resolvedInfo.filename);
            *newShortName = (char*)malloc(strlen(resolvedInfo.filename) + 2);
            sprintf(*newShortName, "%s", resolvedInfo.filename);
        } else if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FUNCTION) {
            buff = (char*)malloc(strlen(tag) +
                    strlen(resolvedInfo.funcname) +
                    strlen(resolvedInfo.filename) + 32);
            sprintf(buff, "[%s] %s [{%s} {0}]",
                tag, resolvedInfo.funcname,
                resolvedInfo.filename);
            *newShortName = (char*)malloc(strlen(resolvedInfo.funcname) + 2);
            sprintf(*newShortName, "%s", resolvedInfo.funcname);
        } else if (TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_FUNCTION_LINE) {
            buff = (char*)malloc(strlen(tag) +
                    strlen(resolvedInfo.funcname) +
                    strlen(resolvedInfo.filename) + 32);
            sprintf(buff, "[%s] %s [{%s} {%d}]",
                tag, resolvedInfo.funcname,
                resolvedInfo.filename, Tau_get_lineno_for_function(Tau_bfd_getDefaultUnit(), addr, resolvedInfo.funcname));
            *newShortName = (char*)malloc(strlen(resolvedInfo.funcname) + 2);
            sprintf(*newShortName, "%s", resolvedInfo.funcname);
        } else { // Line resolution
            buff = (char*)malloc(strlen(tag) +
                    strlen(resolvedInfo.funcname) +
                    strlen(resolvedInfo.filename) +
                    strlen(lineno) + 32);
            sprintf(buff, "[%s] %s [{%s} {%d}]",
                tag, resolvedInfo.funcname,
                resolvedInfo.filename, resolvedInfo.lineno);
            *newShortName = (char*)malloc(strlen(resolvedInfo.filename) + strlen(lineno) + 2);
            sprintf(*newShortName, "%s.%d", resolvedInfo.filename, resolvedInfo.lineno);
        }
    }
  } else {
    char const * mapName = "UNKNOWN";
    if (TauEnv_get_bfd_lookup()) {
      TauBfdAddrMap const * addressMap = Tau_bfd_getAddressMap(Tau_bfd_getDefaultUnit(), addr);
      if (addressMap) {
        mapName = addressMap->name;
      }
    }
    if (addAddress) {
      char * tempAddrBuffer = (char*)malloc(32);    // not expecting more than 26 digits in addr
      if (childName) {
      buff = (char*)malloc(strlen(tag) + strlen(childName) + strlen(mapName) + 128);
        sprintf(buff, "[%s] [%s] [@] UNRESOLVED %s ADDR %p",
            tag, childName, mapName, (void *)addr);
      } else {
      buff = (char*)malloc(strlen(tag) + strlen(mapName) + 128);
        sprintf(buff, "[%s] UNRESOLVED %s ADDR %p",
            tag, mapName, (void *)addr);
      }
      sprintf(tempAddrBuffer, "ADDR %p", (void *)addr);
      // TODO: Leak?
      *newShortName = tempAddrBuffer;
    } else {
      if (childName) {
        buff = (char*)malloc(strlen(tag) + strlen(childName) + strlen(mapName) + 128);
        sprintf(buff, "[%s] [%s] [@] UNRESOLVED %s", tag, childName, mapName);
      } else {
	if (TauEnv_get_bfd_lookup()) {
          buff = (char*)malloc(strlen(tag) + strlen(mapName) + 128);
          sprintf(buff, "[%s] UNRESOLVED %s", tag, mapName);
        } else {
          buff = (char*)malloc(strlen(tag) + strlen(mapName) + 128);
          sprintf(buff, "[%s] UNRESOLVED %s ADDR %p", tag, mapName, (void*)addr);
        }
      }
      // TODO: Leak?
      *newShortName = strdup("UNRESOLVED");
    }
  }

  // TODO: Leak?
  //callsite->name = strdup(buff);
  callsite->name = buff;
  // only print this for new addresses
  if (printMessage==1) TAU_VERBOSE("Name %s, Address %p resolved to %s\n", *newShortName, (void*)addr, buff);
  return callsite;
}

string *Tau_sampling_getPathName(unsigned int index, CallStackInfo *callStack) {
  string *ret;
  vector<CallSiteInfo*> & sites = callStack->callSites;
  int startIdx;

  if (sites.size() <= 0) {
    fprintf(stderr, "ERROR: EBS attempted to access 0 length callstack\n");
    exit(-1);
  }
  if (index >= sites.size()) {
    fprintf(stderr, "ERROR: EBS attempted to access index %d of vector of length %ld\n", index, sites.size());
    exit(-1);
  }

  startIdx = (int)(sites.size()) - 1;
  stringstream buffer;
  buffer << (sites[startIdx])->name;
  // do some stupid conversions thanks to unsigned and signed behavior
  if (startIdx > 0) {
    int limit = (int)index;
    for (int i=startIdx-1; i>=limit; i--) {
	  buffer << " => ";
      buffer << (sites[i])->name;
    }
  }
  // copy the string so it doesn't go out of scope
  ret = new string(buffer.str());
  return ret;
}

CallStackInfo * Tau_sampling_resolveCallSites(const unsigned long * addresses)
{
  CallStackInfo * callStack = NULL;

  if (addresses) {
    int length = addresses[0];
    if (length > 0) {
      callStack = new CallStackInfo;
      bool addAddress = (TauEnv_get_ebs_keep_unresolved_addr() == 1);

      char * prevShortName = NULL;
      char * newShortName = NULL;
      callStack->callSites.push_back(Tau_sampling_resolveCallSite(
          addresses[1], "SAMPLE", NULL, &newShortName, addAddress));
      // move the pointers
      if (newShortName) {
        prevShortName = newShortName;
        newShortName = NULL;
      }
      for (int i = 2; i < length; ++i) {
        unsigned long address = addresses[i];
        callStack->callSites.push_back(Tau_sampling_resolveCallSite(
            address, "UNWIND",
            ((TauEnv_get_ebs_resolution() == TAU_EBS_RESOLUTION_LINE) ?
            prevShortName : NULL),
            &newShortName, addAddress));
        // free the previous short name now.
        if (prevShortName) {
          free(prevShortName);
          prevShortName = NULL;
          if (newShortName) {
            prevShortName = newShortName;
          }
        }
        // move the pointers
        if (newShortName) {
          prevShortName = newShortName;
          newShortName = NULL;
        }
      }
      if (newShortName) {
        free(newShortName);
      }
      if (prevShortName) {
        free(prevShortName);
      }
    }
  }
  return callStack;
}

void Tau_sampling_eventStopProfile(int tid, Profiler *profiler, double *stopTime)
{
  // No activity required for Sampling Profiling at event stop for now.
}

char *Tau_sampling_internal_stripCallPath(const char *callpath)
{
  char *pointer = NULL;
  char *temp = (char *)callpath;
  do {
    pointer = temp;
    temp = strstr(pointer, "=>");
    if (temp != NULL) {
      temp += 2;    // strip off the "=>"
      if (temp == NULL) {
        // takes care of case where string terminates with "=>"
        pointer = NULL;
      }
    }
  } while (temp != NULL);

  return strdup(pointer);
}

void Tau_sampling_finalizeProfile(int tid)
{
  TAU_VERBOSE("TAU: Finalizing sampling profiles on thread %d\n", tid);

  // Resolve all unresolved PC values.
  //
  // For resolution, each PC resolves to a unique CallSite tuple:
  //     filename X funcname X lineno
  // Each CallSite tuple maps to its own FunctionInfo object
  //

  // NOTE: This code ought to be at the start of a dlopen trap as well
  //       to take care of epoch changes.

  // Iterate through all known FunctionInfo to acquire candidate callsites
  // for resolution.
  TAU_VERBOSE("TAU: Preparing callsite candidates\n");
  vector<CallSiteCandidate*> candidates;

  RtsLayer::LockDB();
  // *CWL* NOTE: Cannot create intermediate FunctionInfo objects while
  //       we iterate TheFunctionDB()! Hence the candidates!
  for (vector<FunctionInfo*>::iterator fI_iter = TheFunctionDB().begin(); fI_iter != TheFunctionDB().end(); fI_iter++) {
    FunctionInfo * parentTauContext = *fI_iter;
    char resolved_address[1024] = "";
    /* If OMPT-TR6 is enabled, we need to resolve addresses that are embedded within the timer name, if they haven't already been
     * resolved. */
    if(strcmp(parentTauContext->GetPrimaryGroup(), "TAU_OPENMP") == 0 && !TauEnv_get_ompt_resolve_address_eagerly()) {
          Tau_ompt_resolve_callsite(*parentTauContext, resolved_address);
          string temp_ss(resolved_address);
          parentTauContext->SetName(temp_ss);
    }
    TauPathHashTable<TauPathAccumulator>* pathHistogram=parentTauContext->GetPathHistogram(tid);//pathHistogram[tid]; //TODO:DYNAPROF
    if ((pathHistogram == NULL) || (pathHistogram->size() == 0)) {
      // No samples encountered in this TAU context. Continue to next TAU context.
//      DEBUGMSG("Tau Context %s has no samples", parentTauContext->GetName());
      continue;
    }
    pathHistogram->resetIter();
    pair<unsigned long *, TauPathAccumulator> * item = pathHistogram->nextIter();
    while (item) {
      // This is a placeholder for more generic pcStack extraction routines.
      CallSiteCandidate * candidate = new CallSiteCandidate(item->first, item->second.count, parentTauContext);
//      DEBUGMSG("Tau Context %s has %d samples", candidate->tauContext->GetName(), candidate->sampleCount);
      for (int i = 0; i < Tau_Global_numCounters; i++) {
        candidate->counters[i] = item->second.accumulator[i];
      }
      candidates.push_back(candidate);
      delete item;
      item = pathHistogram->nextIter();
    }
  }
  RtsLayer::UnLockDB();

  // Initialization of maps for this thread if necessary.
  Tau_sampling_internal_initName2FuncInfoMapIfNecessary();

  // For each encountered sample PC in the non-empty TAU context,
  //
  //    resolve to the unique sample name as follows:
  //       <TAU Callpath Name> => <CallStack Path>
  //
  //    where <CallStack Path> is <CallSite> (=> <CallSite>)* and
  //       <CallSite> is:
  //       SAMPLE|UNWIND <funcname> [{filename} {lineno:colno}-{lineno:colno}]
  //
  //    note that <CallStack Path> is the generalization of a sample
  //       whether or not stack unwinding is invoked.
  //
  TAU_VERBOSE("TAU: Translating symbols to source code locations on thread %d\n", tid);
  vector<CallSiteCandidate *>::iterator cs_it;
  for (cs_it = candidates.begin(); cs_it != candidates.end(); cs_it++) {
    CallSiteCandidate * candidate = *cs_it;

    // STEP 0: Set up the metric values based on the candidate
    //         to eventually be assigned to various FunctionInfo
    //         entities.
    //double metricValue;

    // Determine the EBS_SOURCE metric index and update the appropriate
    //   sample approximations.
    int ebsSourceMetricIndex = TauMetrics_getMetricIndexFromName(TauEnv_get_ebs_source());
    if (ebsSourceMetricIndex == -1) {
      // *CWL* - Force it to be 0 and hope for the best.
      ebsSourceMetricIndex = 0;
    }
    unsigned int binFreq = candidate->sampleCount;
    //metricValue = binFreq*TauEnv_get_ebs_period();
    //metricValue = candidate->counters[0];

    // STEP 1: Resolve all addresses in a PC Stack.
    CallStackInfo * callStack = Tau_sampling_resolveCallSites(candidate->pcStack);

    // Name-to-function map iterator. To be shared for intermediate and callsite
    //   scenarios.
    map<string, FunctionInfo *>::iterator fi_it;

    // STEP 2: Find out if the Intermediate node for this candidate
    //         has been created. Intermediate nodes need to be handled
    //         in a persistent mode across candidates.
    FunctionInfo *intermediateGlobalLeaf = NULL;
    FunctionInfo *intermediatePathLeaf = NULL;
    stringstream intermediateGlobalLeafString;
    stringstream intermediatePathLeafString;

    // STEP 2a: Locate or create Leaf Entry - the CONTEXT node
    intermediateGlobalLeafString << "[CONTEXT] ";
	bool needToUpdateContext = false;
	if (strncmp(candidate->tauContext->GetName(), "OMP_", 4) == 0) {
	  needToUpdateContext = true;
	}
	char * tmpStr = Tau_sampling_internal_stripCallPath(candidate->tauContext->GetName());
    intermediateGlobalLeafString << tmpStr;
	free(tmpStr);
	const string& iglstring = intermediateGlobalLeafString.str();
    RtsLayer::LockDB();
    fi_it = name2FuncInfoMap->find(iglstring);
    if (fi_it == name2FuncInfoMap->end()) {
      // Create the FunctionInfo object for the leaf Intermediate object.
      intermediateGlobalLeaf =
	new FunctionInfo(iglstring,
			 candidate->tauContext->GetType(),
			 candidate->tauContext->GetProfileGroup(),
			 "TAU_SAMPLE_CONTEXT", true);
      name2FuncInfoMap->insert(std::pair<string, FunctionInfo*>(iglstring, intermediateGlobalLeaf));
    } else {
      intermediateGlobalLeaf = (FunctionInfo *)fi_it->second;
    }
    RtsLayer::UnLockDB();

    // Step 2b: Locate or create Full Path Entry. Requires name
    //   information about the Leaf Entry available.
    //   This is the TIMER => SAMPLES entry.
    intermediatePathLeafString << candidate->tauContext->GetName() << " ";
	intermediatePathLeafString << candidate->tauContext->GetType() << " => ";
	intermediatePathLeafString << iglstring;
	const string& iplstring = intermediatePathLeafString.str();
    RtsLayer::LockDB();
    fi_it = name2FuncInfoMap->find(iplstring);
    if (fi_it == name2FuncInfoMap->end()) {
      // Create the FunctionInfo object for the leaf Intermediate object.
      intermediatePathLeaf =
	new FunctionInfo(iplstring,
			 candidate->tauContext->GetType(),
			 candidate->tauContext->GetProfileGroup(),
			 "TAU_SAMPLE_CONTEXT|TAU_CALLPATH", true);
      name2FuncInfoMap->insert(std::pair<string, FunctionInfo*>(iplstring, intermediatePathLeaf));
    } else {
      intermediatePathLeaf = (FunctionInfo *)fi_it->second;
    }
    RtsLayer::UnLockDB();
    // Accumulate the histogram into the Intermediate FunctionInfo objects.
    intermediatePathLeaf->SetCalls(tid, intermediatePathLeaf->GetCalls(tid) + binFreq);
    intermediateGlobalLeaf->SetCalls(tid, intermediateGlobalLeaf->GetCalls(tid) + binFreq);
	if (needToUpdateContext) {
      candidate->tauContext->SetCalls(tid, intermediateGlobalLeaf->GetCalls(tid) + binFreq);
	}
    for (int m = 0; m < Tau_Global_numCounters; m++) {
      intermediatePathLeaf->AddInclTimeForCounter(candidate->counters[m], tid, m);
      intermediateGlobalLeaf->AddInclTimeForCounter(candidate->counters[m], tid, m);
	  if (needToUpdateContext) {
        candidate->tauContext->AddInclTimeForCounter(candidate->counters[m], tid, m);
        candidate->tauContext->AddExclTimeForCounter(candidate->counters[m], tid, m);
	  }
    }

    // STEP 3: For each sample, construct all FunctionInfo objects
    //    associated with the unwound addresses and the PC.
    //
    // Intermediate FunctionInfo objects must be found or created
    //    at this time.
    //
    // For Each Address
    //   1. Check and Create Leaf Entry
    //   2. Check and Create Path Entry (Requires Intermediate)
    if (callStack == NULL) {
      continue;
    }
    vector<CallSiteInfo *> & sites = callStack->callSites;
    // *CWL* - we need the index, which is why the iterator is not used.
    for (unsigned int i = 0; i < sites.size(); i++) {
      string * samplePathLeafString = Tau_sampling_getPathName(i, callStack);
      const string& sampleGlobalLeafString = sites[i]->name;
      FunctionInfo * samplePathLeaf = NULL;
      FunctionInfo * sampleGlobalLeaf = NULL;

      RtsLayer::LockDB();
      fi_it = name2FuncInfoMap->find(sampleGlobalLeafString);
      if (fi_it == name2FuncInfoMap->end()) {
        char const * sampleGroup = "TAU_UNWIND";
        if (sampleGlobalLeafString.find("UNWIND") == string::npos) {
          sampleGroup = "TAU_SAMPLE";
        }
        sampleGlobalLeaf = new FunctionInfo(sampleGlobalLeafString,
            candidate->tauContext->GetType(), candidate->tauContext->GetProfileGroup(), sampleGroup, true);
        name2FuncInfoMap->insert(std::pair<string, FunctionInfo*>(sampleGlobalLeafString, sampleGlobalLeaf));
      } else {
        sampleGlobalLeaf = (FunctionInfo*)fi_it->second;
      }
      RtsLayer::UnLockDB();

      stringstream callSiteKeyName;
	  callSiteKeyName << iplstring << " ";
	  callSiteKeyName << candidate->tauContext->GetType() << " => ";
	  callSiteKeyName << *samplePathLeafString;
      const string cskname(callSiteKeyName.str());
	  delete samplePathLeafString;
      // try to find the key
      RtsLayer::LockDB();
      fi_it = name2FuncInfoMap->find(cskname);
      if (fi_it == name2FuncInfoMap->end()) {
        char const * sampleGroup = "TAU_UNWIND|TAU_SAMPLE|TAU_CALLPATH";
        if (cskname.find("UNWIND") == string::npos) {
          sampleGroup = "TAU_SAMPLE|TAU_CALLPATH";
        }
        samplePathLeaf = new FunctionInfo(cskname, "",
            candidate->tauContext->GetProfileGroup(), sampleGroup, true);
        name2FuncInfoMap->insert(std::pair<string, FunctionInfo*>(cskname, samplePathLeaf));
      } else {
        samplePathLeaf = (FunctionInfo*)fi_it->second;
      }
      RtsLayer::UnLockDB();

      // Update the count and time for the end of the path for sampled event.
      samplePathLeaf->SetCalls(tid, samplePathLeaf->GetCalls(tid) + binFreq);
      sampleGlobalLeaf->SetCalls(tid, sampleGlobalLeaf->GetCalls(tid) + binFreq);

      for (int m = 0; m < Tau_Global_numCounters; m++) {
        samplePathLeaf->AddInclTimeForCounter(candidate->counters[m], tid, m);
        // Exclusive times are only incremented for actual sample data
        //   and not unwound data
        if (i == 0) {
          samplePathLeaf->AddExclTimeForCounter(candidate->counters[m], tid, m);
        }
        // Accumulate the count and time into the global leaf representative sampled event.
        sampleGlobalLeaf->AddInclTimeForCounter(candidate->counters[m], tid, m);
        if (i == 0) {
          sampleGlobalLeaf->AddExclTimeForCounter(candidate->counters[m], tid, m);
        }
      }
    }
    while (!callStack->callSites.empty()) {
      CallSiteInfo * tmp = callStack->callSites.back();
      callStack->callSites.pop_back();
	  free(tmp->name);
	  delete tmp;
    }
	delete callStack;
  }

  // Write out Metadata.
  //
  // *CWL* - overload node numbers (not scalable in ParaProf display) in
  //         preparation for a more scalable way of displaying per-node
  //         metadata information.
  //
  char tmpstr[512];
  char tmpname[512];
  snprintf(tmpname, sizeof(tmpname),  "TAU_EBS_SAMPLES_TAKEN_%d", tid);
  snprintf(tmpstr, sizeof(tmpstr),  "%lld", tau_sampling_flags_by_tid(tid)->numSamples);
  TAU_METADATA(tmpname, tmpstr);

  snprintf(tmpname, sizeof(tmpname),  "TAU_EBS_SAMPLES_DROPPED_TAU_%d", tid);
  snprintf(tmpstr, sizeof(tmpstr),  "%lld", tau_sampling_flags_by_tid(tid)->samplesDroppedTau);
  TAU_METADATA(tmpname, tmpstr);

  snprintf(tmpname, sizeof(tmpname),  "TAU_EBS_SAMPLES_DROPPED_SUSPENDED_%d", tid);
  snprintf(tmpstr, sizeof(tmpstr),  "%lld", tau_sampling_flags_by_tid(tid)->samplesDroppedSuspended);
  TAU_METADATA(tmpname, tmpstr);

  long long droppedNoTimer = tau_sampling_flags_by_tid(tid)->samplesDroppedNoTimer;
  if (droppedNoTimer > 0) {
    snprintf(tmpname, sizeof(tmpname),  "TAU_EBS_SAMPLES_DROPPED_NO_TIMER_%d", tid);
    snprintf(tmpstr, sizeof(tmpstr),  "%lld", droppedNoTimer);
    TAU_METADATA(tmpname, tmpstr);
  }

  long long droppedAlloc = tau_sampling_flags_by_tid(tid)->samplesDroppedAlloc;
  if (droppedAlloc > 0) {
    snprintf(tmpname, sizeof(tmpname),  "TAU_EBS_SAMPLES_DROPPED_ALLOC_%d", tid);
    snprintf(tmpstr, sizeof(tmpstr),  "%lld", droppedAlloc);
    TAU_METADATA(tmpname, tmpstr);
  }

  while (!candidates.empty()) {
    CallSiteCandidate * tmp = candidates.back();
    candidates.pop_back();
	delete tmp;
  }
}

void Tau_sampling_handle_sampleProfile(void *pc, ucontext_t *context, int tid,
                                       struct tau_sampling_flags *flags) {

  Profiler * profiler = TauInternal_CurrentProfiler(tid);
  if (profiler == NULL) {
    /* Drop samples arriving before the top-level timer is active (or after
     * teardown); creating a top-level timer requires non-recursive mutexes
     * and heap allocation, which are unsafe in signal context. */
    flags->samplesDroppedNoTimer++;
    return;
  }

  // ok to be temporary. Hash table on the other end will copy the details.
  // Layout: 
  //   pcStack[0] = count
  //   pcStack[1] = sample PC,
  //   pcStack[2..TAU_SAMP_NUM_ADDRESSES] = unwound PCs
  unsigned long pcStack[TAU_SAMP_NUM_ADDRESSES + 2] = { 0 };

#ifdef TAU_UNWIND
  if (TauEnv_get_ebs_unwind() == 1) {
    Tau_sampling_unwind(tid, profiler, pc, context, pcStack);
  } else {
    pcStack[0] = 1;
    pcStack[1] = (unsigned long)pc;
  }
#else
  pcStack[0] = 1;
  pcStack[1] = (unsigned long)pc;
#endif /* TAU_UNWIND */

  FunctionInfo * samplingContext;
  if (TauEnv_get_callsite() && (profiler->CallSiteFunction != NULL)) {
    samplingContext = profiler->CallSiteFunction;
  } else if (TauEnv_get_callpath() && (profiler->CallPathFunction != NULL)) {
    samplingContext = profiler->CallPathFunction;
  } else {
    samplingContext = profiler->ThisFunction;
  }

  if (samplingContext == NULL) {
    flags->samplesDroppedNoTimer++;
    return;
  }

  /* Get the current metric values */
  double values[TAU_MAX_COUNTERS] = { 0.0 };
  double deltaValues[TAU_MAX_COUNTERS] = { 0.0 };
  TauMetrics_getMetrics(tid, values, 0);
  //printf("tid = %d, values[0] = %f\n", tid, values[0]); fflush(stdout);

  int ebsSourceMetricIndex = TauMetrics_getMetricIndexFromName(TauEnv_get_ebs_source());
  int ebsPeriod = TauEnv_get_ebs_period();
  //printf("tid = %d, period = %d\n", tid, ebsPeriod); fflush(stdout);
  for (int i = 0; i < Tau_Global_numCounters; i++) {
    //printf("tid = %d, sampling previousTimestamp = %llu, period = %d\n", tid, flags->previousTimestamp[i], ebsPeriod); fflush(stdout);
    /*
     if (flags->previousTimestamp[i] == 0) {
     // "We don't believe you!". Should only happen for non EBS_SOURCE
     // metrics. Hypothesis - the first sample would find the
     // previousTimestamp for events unset.
     flags->previousTimestamp[i] == profiler->StartTime[i];
     }
     */
    if ((ebsSourceMetricIndex == i) && (values[i] < ebsPeriod)) {
      // "We don't believe you either!". Should only happen for EBS_SOURCE.
      // Hypothesis: Triggering PAPI overflows resets the values to 0.
      //             (or close to 0).
      deltaValues[i] = ebsPeriod;
      flags->previousTimestamp[i] += ebsPeriod;
    } else {
      deltaValues[i] = values[i] - flags->previousTimestamp[i];
       /*
       fprintf(stderr, "[%s] tid=%d ctr=%d, Delta computed as %f minus %lld = %f\n",
       samplingContext->GetName(),
       tid, i,
       values[i], flags->previousTimestamp[i], deltaValues[i]);
       */
      flags->previousTimestamp[i] = values[i];
    }
    //printf("tid = %d, sampling previousTimestamp = %llu, period = %d\n", tid, flags->previousTimestamp[i], ebsPeriod); fflush(stdout);
  }
  //printf("tid = %d, Delta = %f, period = %d\n", tid, deltaValues[0], ebsPeriod); fflush(stdout);
#if defined(TAU_OPENMP) && !defined(TAU_USE_OMPT_TR6) && !defined(TAU_USE_OMPT_TR7) && !defined(TAU_USE_OMPT_5_0)
  if (TauEnv_get_openmp_runtime_states_enabled() == 1) {
    // get the thread state, too!
#if defined(TAU_USE_OMPT) || defined(TAU_IBM_OMPT)
    // OMPT returns a character array
    std::string* state_name = NULL; //Tau_get_thread_ompt_state(tid);
    if (state_name != NULL) {
      // FYI, this won't actually create the state. Because that wouldn't be signal-safe.
      // Instead, it will look it up and return the ones we created during
      // the OpenMP Collector API initialization.
      FunctionInfo *stateContext = Tau_create_thread_state_if_necessary_string(*state_name);
      if (!stateContext->addPcSample(pcStack, tid, deltaValues)) {
        flags->samplesDroppedAlloc++;
      }
    }
#else
    // ORA returns an integer, which has to be mapped to a std::string
    int thread_state = Tau_get_thread_omp_state(tid);
    if (thread_state >= 0) {
      // FYI, this won't actually create the state. Because that wouldn't be signal-safe.
      // Instead, it will look it up and return the ones we created during
      // the OpenMP Collector API initialization.
      FunctionInfo *stateContext = Tau_create_thread_state_if_necessary_string(gTauOmpStates(thread_state));
      if (!stateContext->addPcSample(pcStack, tid, deltaValues)) {
        flags->samplesDroppedAlloc++;
      }
    }
#endif
  } else {
    if (!samplingContext->addPcSample(pcStack, tid, deltaValues)) {
      flags->samplesDroppedAlloc++;
    }
  }
#else
  // also do the regular context!
  if (!samplingContext->addPcSample(pcStack, tid, deltaValues)) {
    flags->samplesDroppedAlloc++;
  }
#endif
}

/*********************************************************************
 * Event triggers
 ********************************************************************/

/* Various unwinders might have their own implementation */
void Tau_sampling_event_start(int tid, void **addresses)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if(getSamplingThrInitialized(tid)) {
    // This is undefined when no unwind capability has been linked into TAU
#ifdef TAU_UNWIND
    if (TauEnv_get_ebs_unwind() == 1) {
        Tau_sampling_unwindTauContext(tid, addresses);
    }
#endif /* TAU_UNWIND */
  }

/* Kevin here. This code is a bad idea. I have disabled it for now.
 * Sampling and instrumentation can play together just fine, if a
 * timer starts / stops, it shouldn't affect the timers for sampling.
 * And SHOULDN'T affect the timers for sampling.
 */
#if 0
  if (TauEnv_get_profiling()) {
    // *CWL* - 8/18/2012. The new way of measuring a sample's contribution
    //         (in light of the uneven distribution of samples in threads)
    //         necessitates the use of a measured event's time stamp to
    //         serve as a bounding value for subsequent deductions.
    //
    //         Note that this is still a fudge. In the face of limited
    //         measured events, this can end up accounting metric
    //         contributions to samples that can sometimes seem bizarre.
    //         (e.g., Source=PAPI_TOT_CYC, Metric=PAPI_FP_OPS can result
    //         in strange attribution of values to samples depending on
    //         the interplay of high FLOPS/s events and low FLOPS/s
    //         events).
    //
    //         Without handling the event boundaries, another observed
    //         (bad) effect is in cases where PAPI_FP_OPS is used as
    //         TAU_EBS_SOURCE. A good chunk of the events leading up
    //         to a reasonable period of say 1,000,000 FP_OPS as a
    //         sample are likely to do very little FP_OPS. However,
    //         at the first sample, the deltas computed for the sample's
    //         TIME metric are likely to stretch all the way back to
    //         main() if event boundary limits are not established.
    //
    //         Statistical sampling, being what it is, can never avoid
    //         this fudging. The previous approach of counting had the
    //         advantage of limiting the fudge factor to some factor of
    //         TAU_EBS_PERIOD.

    double values[TAU_MAX_COUNTERS] = { 0.0 };
    TauMetrics_getMetrics(tid, values, 0);
    for (int i = 0; i < Tau_Global_numCounters; i++) {
      tau_sampling_flags()->previousTimestamp[i] = values[i];
      printf("tid = %d, event previousTimestamp = %llu\n", tid, tau_sampling_flags()->previousTimestamp[i]); fflush(stdout);
    }

  }
#endif
}

int Tau_sampling_event_stop(int tid, double *stopTime)
{
#ifndef TAU_EXP_DISABLE_DELTAS
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if(getSamplingThrInitialized(tid)) {
    struct tau_sampling_flags *flags = tau_sampling_flags_by_tid(tid);
    flags->samplingEnabled.store(0, std::memory_order_relaxed);

    Profiler *profiler = TauInternal_CurrentProfiler(tid);

    if (TauEnv_get_tracing()) {
        if (!profiler->needToRecordStop) {
        flags->samplingEnabled.store(1, std::memory_order_release);
        return 0;
        }
        Tau_sampling_outputTraceStop(tid, profiler, stopTime);
    }

    if (TauEnv_get_profiling()) {
        Tau_sampling_eventStopProfile(tid, profiler, stopTime);
    }

    flags->samplingEnabled.store(1, std::memory_order_release);
  }
#endif
  return 0;
}

/*********************************************************************
 * Sample Handling
 ********************************************************************/
extern "C" int Tau_sampling_in_handler(void)
{
  return tau_in_sampling_handler ? 1 : 0;
}

void Tau_sampling_handle_sample(void *pc, ucontext_t *context)
{
  if (!collectingSamples.load(std::memory_order_acquire) || tau_sampling_thread_exiting) {
    return;
  }

  struct SamplingHandlerGuard {
    sig_atomic_t prev;
    SamplingHandlerGuard() : prev(tau_in_sampling_handler) {
      tau_in_sampling_handler = 1;
    }
    ~SamplingHandlerGuard() {
      tau_in_sampling_handler = prev;
    }
  } handler_guard;

  int tid = -1;
  struct tau_sampling_flags *flags = tau_sampling_get_handler_flags(&tid);
  if (flags == NULL || !flags->samplingEnabled.load(std::memory_order_acquire)) {
    return;
  }

  flags->numSamples++;

  // Exclude TAU from sampling
  if ((Tau_global_get_insideTAU() > 0) && (!TauEnv_get_ebs_enabled_tau())) {
    flags->samplesDroppedTau++;
    return;
  }

  if (flags->suspendSampling.load(std::memory_order_acquire)) {
    flags->samplesDroppedSuspended++;
    return;
  }

  // disable sampling until we handle this sample
  {
    TauInternalFunctionGuard protects_this_region;
    flags->suspendSampling.store(1, std::memory_order_relaxed);
    if (TauEnv_get_tracing()) {
      Tau_sampling_handle_sampleTrace(pc, context, tid, flags);
    }

    if (TauEnv_get_profiling()) {
      Tau_sampling_handle_sampleProfile(pc, context, tid, flags);
    }
    flags->suspendSampling.store(0, std::memory_order_relaxed);
  } // insideTAU
}

extern "C" void TauMetrics_internal_alwaysSafeToGetMetrics(int tid, double values[]);

/*********************************************************************
 * Handler for itimer interrupt
 ********************************************************************/
void Tau_sampling_handler(int signum, siginfo_t *si, void *context)
{
  unsigned long pc;
  pc = get_pc(context);

#ifdef DEBUG_PROF
  double values[TAU_MAX_COUNTERS];
  TauMetrics_internal_alwaysSafeToGetMetrics(0, values);
#endif // DEBUG_PROF
  Tau_sampling_handle_sample((void *)pc, (ucontext_t *)context);

  // now, apply the application's action.
  if (application_sa.sa_handler == SIG_IGN || application_sa.sa_handler == SIG_DFL) {
    // if there is no handler, or the action is ignore
    // do nothing, because we are only handling SIGPROF
    // and if we do the "default", that would lead to termination.
    //return;
  } else {
    // Invoke the application's handler.
    if (application_sa.sa_flags & SA_SIGINFO) {
      (*application_sa.sa_sigaction)(signum, si, context);
    } else {
      (*application_sa.sa_handler)(signum);
    }
  }
#ifdef DEBUG_PROF
  double values2[TAU_MAX_COUNTERS];
  TauMetrics_internal_alwaysSafeToGetMetrics(0, values2);
  TAU_VERBOSE("Sampling took %f usec\n", values2[0] - values[0]);
#endif // DEBUG_PROF
}

/*********************************************************************
 * PAPI Overflow handler
 ********************************************************************/
void Tau_sampling_papi_overflow_handler(int EventSet, void *address, x_int64 overflow_vector, void *context)
{
/*
  int tid = RtsLayer::localThreadId();
  fprintf(stderr,"[%d] Overflow at %p! bit=0x%llx \n", tid, address,overflow_vector);
 */

  x_int64 value = (x_int64)address;

  if ((value & 0xffffffffff000000ll) == 0xffffffffff000000ll) {
    return;
  }

  Tau_sampling_handle_sample(address, (ucontext_t *)context);
}

#if defined(TAU_USE_PGS)
static void Tau_init_pgs_sampling_flags() {
    pthread_key_create (&tau_sampling_tls_key, NULL);
}
#endif

/*********************************************************************
 * Initialize the sampling trace system
 ********************************************************************/
// Set pid to 0 to determine dynamically
int Tau_sampling_init(int tid, pid_t pid)
{
  int ret;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  /* Materialize per-thread signal-handler TLS caches in normal context before
   * arming any timer to avoid lazy TLS allocation or mutex waits in SIGPROF. */
  tau_in_sampling_handler = 0;
  tau_sampling_thread_exiting = 0;
  if (pid == 0) {
#ifdef TAU_USE_TLS
    tau_sampling_teardown_guard.touch();
#endif
    (void)TauInternal_CurrentProfiler(tid);
    Tau_MemMgr_initThread(tid);
  }

  int threshold = TauEnv_get_ebs_period();

#ifdef TAU_UNWIND
  // Warn if unwind depth exceeds compile-time maximum
  {
    static bool depth_warned = false;
    int requested_depth = TauEnv_get_ebs_unwind_depth();
    if (!depth_warned && TauEnv_get_ebs_unwind() == 1 && requested_depth > TAU_SAMP_NUM_ADDRESSES) {
      depth_warned = true;
      fprintf(stderr, "TAU: Warning: requested EBS unwind depth of %d exceeds maximum of %d; "
          "will unwind %d frames instead. Rebuild TAU with -useropt=-DTAU_SAMP_NUM_ADDRESSES=%d "
          "to increase the maximum.\n",
          requested_depth, TAU_SAMP_NUM_ADDRESSES, TAU_SAMP_NUM_ADDRESSES, requested_depth);
    }
  }
#endif /* TAU_UNWIND */

#if defined(TAU_USE_PGS)
  static pthread_once_t key_initialized = PTHREAD_ONCE_INIT;
  pthread_once(&key_initialized, Tau_init_pgs_sampling_flags);
  struct tau_sampling_flags *tau_sampling_tls_flags = new struct tau_sampling_flags();
  pthread_setspecific(tau_sampling_tls_key, tau_sampling_tls_flags);
#elif defined(TAU_USE_TLS)
  {
    struct tau_sampling_flags *flags = tau_sampling_flags_by_tid(tid);
    flags->samplingEnabled.store(0, std::memory_order_relaxed);
    flags->suspendSampling.store(0, std::memory_order_relaxed);
    flags->numSamples = 0;
    flags->samplesDroppedTau = 0;
    flags->samplesDroppedSuspended = 0;
    flags->samplesDroppedNoTimer = 0;
    flags->samplesDroppedAlloc = 0;
    flags->ebsTrace = NULL;
  }
#else
  {
    struct tau_sampling_flags *flags = tau_sampling_flags();
    flags->samplingEnabled.store(0, std::memory_order_relaxed);
    flags->suspendSampling.store(0, std::memory_order_relaxed);
    flags->numSamples = 0;
    flags->samplesDroppedTau = 0;
    flags->samplesDroppedSuspended = 0;
    flags->samplesDroppedNoTimer = 0;
    flags->samplesDroppedAlloc = 0;
    flags->ebsTrace = NULL;
  }
#endif

  const char *profiledir = TauEnv_get_profiledir();

  int node = RtsLayer::myNode();
  char filename[4096];

  if (TauEnv_get_tracing()) {
    snprintf(filename, sizeof(filename),  "%s/ebstrace.raw.%d.%d.%d.%d", profiledir, RtsLayer::getPid(), node, RtsLayer::myContext(), tid);

    tau_sampling_flags_by_tid(tid)->ebsTrace = fopen(filename, "w");
    if (tau_sampling_flags_by_tid(tid)->ebsTrace == NULL) {
      fprintf(stderr, "Tau Sampling Error: Unable to open %s for writing\n", filename);
      exit(-1);
    }

    Tau_sampling_outputTraceHeader(tid);
  }

  // Nothing currently requires initialization work for sampling into
  //   profiles.
  /*
   if (TauEnv_get_profiling()) {
   }
   */

  /* Install the signal handler and resolve any deferred threads first, then
   * initialize per-thread metrics (e.g., PAPI EventSets) and baseline
   * timestamps BEFORE arming the OS timer. Arming the timer only after metric
   * initialization avoids delivering spurious SIGPROF interrupts to a thread
   * while it is still inside PAPI_create_eventset() / PAPI_start(). */
  bool useTimer = true;
#ifndef TAU_BGQ
  // TauEnv_get_ebs_source_orig() still returns the original value even
  // after it's overridden later with TauEnv_override_ebs_source.
  // This avoids a race condition where one thread changes
  // TAU_EBS_SOURCE, causing this check to evaluate false on
  // later-executing threads.
  useTimer = (strcmp(TauEnv_get_ebs_source_orig(), "itimer") == 0 ||
              strcmp(TauEnv_get_ebs_source_orig(), "TIME") == 0);
#endif // TAU_BGQ

  if (useTimer)
  {

  static bool sigaction_initialized = false;
  // Deferred thread sampling init will happen inside this same function,
  // so we only lock if we are NOT currently handling a deferred thread.
  // Use RAII so every error return releases LockEnv().
  struct EnvLockGuard {
    bool locked;
    EnvLockGuard(bool do_lock) : locked(do_lock) {
      if (locked) {
        RtsLayer::LockEnv();
      }
    }
    ~EnvLockGuard() {
      if (locked) {
        RtsLayer::UnLockEnv();
      }
    }
  } envLock(pid == 0);
  if(!sigaction_initialized) {
    TAU_VERBOSE("sigaction is being initialized on thread %d\n", tid);
    sigaction_initialized = true;
    struct sigaction act;

    // If TIME isn't on the list of TAU_METRICS, then do not sample.
    // Eventually, we could employ a best-effort attempt to add
    //   TAU_EBS_SOURCE to TAU_METRICS if TAU_EBS_SOURCE is not a
    //   a member of TAU_METRICS.
    int checkVal = TauMetrics_getMetricIndexFromName("TIME");
    if (checkVal == -1) {
        // *CWL* - Attempt other default (or pseudo-default) timer options.
        //         This is probably not the best nor most efficient way.
        //         The only saving grace is that these pseudo-default
        //         timers are probably not going to overlap in the same run.
        //
        //         Essentially, we don't
        //         really care what these timers do, if EBS_SOURCE=TIME, we
        //         just want to find ANY time-based metric to latch the
        //         data to.
        const char *temp = NULL;
        checkVal = TauMetrics_getMetricIndexFromName("TAUGPU_TIME");
        if (checkVal != -1) {
        temp = "TAUGPU_TIME";
        }

        checkVal = TauMetrics_getMetricIndexFromName("LINUX_TIMERS");
        if (checkVal != -1) {
        temp = "LINUX_TIMERS";
        }

        checkVal = TauMetrics_getMetricIndexFromName("BGL_TIMERS");
        if (checkVal != -1) {
        temp = "BGL_TIMERS";
        }

        checkVal = TauMetrics_getMetricIndexFromName("BGP_TIMERS");
        if (checkVal != -1) {
        temp = "BGP_TIMERS";
        }

        checkVal = TauMetrics_getMetricIndexFromName("BGQ_TIMERS");
        if (checkVal != -1) {
        temp = "BGQ_TIMERS";
        }

        checkVal = TauMetrics_getMetricIndexFromName("CRAY_TIMERS");
        if (checkVal != -1) {
        temp = "CRAY_TIMERS";
        }

        // If *some* pseudo-default timer is used, then override the EBS_SOURCE string.
        //   The overriden value will eventually be used in the final EBS data resolution
        //   phase to latch the EBS data to the appropriate metric data (which uses the
        //   EBS_SOURCE string to figure out the metric index).
        if (temp != NULL) {
        TauEnv_override_ebs_source(temp);
        } else {
        fprintf(stderr, "TAU Sampling Warning: No time-related metric found in TAU_METRICS. "
            "Sampling is disabled for TAU_EBS_SOURCE %s.\n", TauEnv_get_ebs_source());
        return -1;
        }
    }

    memset(&act, 0, sizeof(struct sigaction));
    ret = sigemptyset(&act.sa_mask);
    if (ret != 0) {
        fprintf(stderr, "TAU: Sampling error 1: %s\n", strerror(ret));
        return -1;
    }
    ret = sigaddset(&act.sa_mask, TAU_ALARM_TYPE);
    if (ret != 0) {
        fprintf(stderr, "TAU: Sampling error 2: %s\n", strerror(ret));
        return -1;
    }
    act.sa_sigaction = Tau_sampling_handler;

    // By default, we use SA_RESTART so that syscalls are automatically restarted instead of
    // returning EINTR.
    act.sa_flags = SA_RESTART | SA_SIGINFO;

    // initialize the application signal action, so we can apply it
    // after we run our signal handler
    struct sigaction query_action;
    // If the application explicitly disabled syscall restart, leave it that way.
    ret = sigaction(TAU_ALARM_TYPE, NULL, &query_action);
    if(query_action.sa_handler != SIG_DFL && query_action.sa_handler != SIG_IGN && !(query_action.sa_flags & SA_RESTART)) {
        act.sa_flags = SA_SIGINFO;
    }
    if (ret != 0) {
        fprintf(stderr, "TAU: Sampling error 3: %s\n", strerror(ret));
        return -1;
    }
    if (query_action.sa_handler == SIG_DFL || query_action.sa_handler == SIG_IGN) {
        ret = sigaction(TAU_ALARM_TYPE, &act, NULL);
        if (ret != 0) {
        fprintf(stderr, "TAU: Sampling error 4: %s\n", strerror(ret));
        return -1;
        }
        //DEBUGMSG("sigaction called");
        // the old handler was just the default or ignore.
        memset(&application_sa, 0, sizeof(struct sigaction));
        sigemptyset(&application_sa.sa_mask);
        application_sa.sa_handler = query_action.sa_handler;
    } else {
        // FIRST! check if this is us! (i.e. we got initialized twice)
        if (query_action.sa_sigaction == Tau_sampling_handler) {
#ifndef TAU_BGQ // It's ok to have multiple init on BGQ
        TAU_VERBOSE("[%d] WARNING! Tau_sampling_init called twice!\n", tid);
#endif
        } else {
        TAU_VERBOSE("[%d] WARNING! Tau_sampling_init found another handler!\n", tid);
        // install our handler, and save the old handler
        ret = sigaction(TAU_ALARM_TYPE, &act, &application_sa);
        if (ret != 0) {
            fprintf(stderr, "TAU: Sampling error 5: %s\n", strerror(ret));
            return -1;
        }
        //DEBUGMSG("sigaction called");
        }
    }
    tau_sampling_signal_installed.store(true, std::memory_order_release);
    // Since we've now initialized sigaction, we can start the timer on any deferred threads
    for(DeferredInitVector::iterator it = TheDeferredInitVector().begin(); it != TheDeferredInitVector().end(); ++it) {
        if(!getSamplingThrInitialized(it->tid)) {
            TAU_VERBOSE("Will create sampling timer for deferred thread %d\n", it->tid);
            setSamplingThrInitialized(it->tid, true);
            Tau_sampling_init(it->tid, it->pid);
        } else {
            TAU_VERBOSE("Skipping deferred thread %d because sampling has already been initialized.\n", it->tid);
        }
    }
  } else { //!sigaction_initialized
      TAU_VERBOSE("In init on thread %d, sigaction already initialized; skipping\n", tid);
  }
  } // if (useTimer) sigaction setup (envLock released here)

  // Initialize per-thread metrics (including PAPI EventSets) and baseline
  // timestamps before arming the sampling timer.
  double values[TAU_MAX_COUNTERS] = { 0 };
  // *CWL* - sampling_init can happen within the TAU init in the non-MPI case.
  //         So, we invoke a call that insists that TAU Metrics are available
  //         and ready to use. This requires that sampling init happens after
  //         metric init under all possible initialization conditions.
  TauMetrics_internal_alwaysSafeToGetMetrics(tid, values);
  for (int y = 0; y < Tau_Global_numCounters; y++) {
    tau_sampling_flags_by_tid(tid)->previousTimestamp[y] = values[y];
  }

  if (useTimer)
  {
/* on Linux systems, we have the option of sampling based on the Wall clock
 * on a per-thread basis.  We don't have this ability everywhere - on those
 * systems, we have to use ITIMER_PROF with setitimer. */
#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
   struct sigevent sev;
   memset (&sev,0,sizeof(sigevent));
   timer_t timerid = 0;
   sev.sigev_signo = TAU_ALARM_TYPE;
   sev.sigev_notify = SIGEV_THREAD_ID;
   sev.sigev_value.sival_ptr = &timerid;
#ifndef TAU_ANDROID
#ifndef TAU_FUJITSU
   sev.sigev_notify_thread_id = (pid == 0 ? syscall(__NR_gettid) : pid);
#endif /* TAU_FUJITSU */
#else
   sev.sigev_notify_thread_id = JNIThreadLayer::GetThreadSid();
   TAU_VERBOSE(" *** (S%d) send alarm to %d\n", gettid(), sev.sigev_notify_thread_id);
#endif
   ret = timer_create(CLOCK_REALTIME, &sev, &timerid);

   // If the thread no longer exists, we get EINVAL back from timer_create
   if(ret != 0 && errno == EINVAL && pid != 0) {
     TAU_VERBOSE("Invalid argument error while initializing sampling on deferred thread %d (pid=%jd). The thread may have exited already.\n", tid, (intmax_t)pid);
     return -1;
   } 
   
   if (ret != 0) {
     fprintf(stderr, "TAU: (node=%d, myThread=%d, tid=%d) Sampling error 6: %d: %s\n", RtsLayer::myNode(), RtsLayer::myThread(), tid, ret, strerror(errno));
     return -1;
   }

   // Only record the timer after confirming timer_create succeeded; "timerid"
   // is unspecified on failure, and a later timer_delete() on that handle
   // (from Tau_sampling_disable_signal's cleanup pass) is undefined behavior.
   {
     std::lock_guard<std::mutex> guard(TheThreadTimerMapMutex());
     TheThreadTimerMap()[pid == 0 ? RtsLayer::getTid() : pid] = timerid;
     tau_thread_timer_map_initialized.store(true, std::memory_order_release);
   }

   TAU_VERBOSE("Created sampling timer for TAU tid = %d, kernel TID = %jd, timer id = %jd\n", tid, (intmax_t)sev.sigev_notify_thread_id, (intmax_t)timerid);
   struct itimerspec it;

  /* this timer is in nanoseconds, but our parameters are in microseconds. */
  /* so don't divide by a billion, divide by a million, then scale to nanoseconds. */
  it.it_interval.tv_nsec = it.it_value.tv_nsec = (threshold % TAU_MILLION) * TAU_THOUSAND;
  it.it_interval.tv_sec = it.it_value.tv_sec = threshold / TAU_MILLION;

    ret = timer_settime (timerid, 0, &it, NULL);
  if (ret != 0) {
    fprintf(stderr, "TAU: Sampling error 7: %s\n", strerror(ret));
    return -1;
  }
  //TAU_VERBOSE("Thread %d (pthread id = %d) called timer_settime...\n", tid, syscall(__NR_gettid));

#else /* use itimer when not on Linux */
  struct itimerval ovalue, pvalue;
  getitimer(TAU_ITIMER_TYPE, &pvalue);

  static struct itimerval itval;
  itval.it_interval.tv_usec = itval.it_value.tv_usec = threshold % TAU_MILLION;
  itval.it_interval.tv_sec = itval.it_value.tv_sec = threshold / TAU_MILLION;
  //DEBUGMSG("threshold=%d, itimer=(%d, %d)", threshold, itval.it_interval.tv_usec, itval.it_interval.tv_sec);

  if(pid != 0) {
#ifndef __APPLE__
    fprintf(stderr, "TAU: WARNING: Sampling on thread %d was deferred, but this system does not have timer_create available."
            "Sampling on thread %d will not occur!\n", tid, tid);
    return -1;
#endif
    // A deferred thread shares the itimer armed by the thread calling MPI_Init.
  } else {
    ret = setitimer(TAU_ITIMER_TYPE, &itval, &ovalue);
    if (ret != 0) {
      fprintf(stderr, "TAU: Sampling error 8: %s\n", strerror(ret));
      return -1;
    }
  }
  //TAU_VERBOSE("Thread %d called setitimer...\n", tid);
  //DEBUGMSG("setitimer called");
#endif //SIGEV_THREAD_ID
  } // if (useTimer) timer arming

  tau_sampling_flags_by_tid(tid)->samplingEnabled.store(1, std::memory_order_release);
  collectingSamples.store(1, std::memory_order_release);
  return 0;
}

/*********************************************************************
 * Finalize the sampling trace system
 ********************************************************************/
int Tau_sampling_finalize(int tid)
{
  if (TauEnv_get_tracing() && !tau_sampling_flags_by_tid(tid)->ebsTrace) return 0;
  TAU_VERBOSE("TAU: <Node=%d.Thread=%d> finalizing sampling for %d...\n", RtsLayer::myNode(), Tau_get_local_tid(), tid); fflush(stdout);

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  /* Disable sampling first */
  tau_sampling_flags_by_tid(tid)->samplingEnabled.store(0, std::memory_order_release);
  if(tid == 0) {
    collectingSamples.store(0, std::memory_order_release);
  }

#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
  /* Cancel the per-thread POSIX timer so it cannot fire after TLS teardown.
   * We can only look up the kernel-TID keyed entry when called from the thread
   * being finalized; external calls (e.g. tid==0 finalizing all threads) skip
   * this because the target thread has already exited. */
  if (tid == RtsLayer::myThread() &&
      tau_thread_timer_map_initialized.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> guard(TheThreadTimerMapMutex());
    auto it = TheThreadTimerMap().find(RtsLayer::getTid());
    if (it != TheThreadTimerMap().end()) {
      timer_delete(it->second);
      TheThreadTimerMap().erase(it);
    }
  }
#endif

  struct itimerval itval;
  int ret;

  if (tid == 0) {
    // Cancel the interval timer (use TAU_ITIMER_TYPE, not ITIMER_REAL).
    itval.it_interval.tv_usec = itval.it_value.tv_usec = itval.it_interval.tv_sec = itval.it_value.tv_sec = 0;

    ret = setitimer(TAU_ITIMER_TYPE, &itval, 0);
    if (ret != 0) {
      /* ERROR */
    }
  }

  if (TauEnv_get_tracing()) {
    Tau_sampling_outputTraceDefinitions(tid);
  }

  if (TauEnv_get_profiling()) {
    Tau_sampling_finalizeProfile(tid);
  }

  /* Report dropped samples once in normal context (stdio is unsafe in SIGPROF). */
  {
    struct tau_sampling_flags *flags = tau_sampling_flags_by_tid(tid);
    if (flags->samplesDroppedAlloc > 0) {
      static std::atomic<bool> warnedAlloc(false);
      if (!warnedAlloc.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr,
                "TAU: Warning: EBS dropped %lld sample(s) on thread %d due to signal-safe "
                "memory/histogram unavailability (increase TAU_MEMMGR_MAX_BLOCKS if the "
                "mmap pool was exhausted; further threads omitted).\n",
                flags->samplesDroppedAlloc, tid);
      } else {
        TAU_VERBOSE("TAU: EBS dropped %lld sample(s) on thread %d due to signal-safe "
                    "memory/histogram unavailability.\n",
                    flags->samplesDroppedAlloc, tid);
      }
    }
    if (flags->samplesDroppedNoTimer > 0) {
      long long eligible = flags->numSamples - flags->samplesDroppedTau - flags->samplesDroppedSuspended;
      if (eligible > 0 && flags->samplesDroppedNoTimer >= eligible) {
        static std::atomic<bool> warnedNoTimer(false);
        if (!warnedNoTimer.exchange(true, std::memory_order_relaxed)) {
          fprintf(stderr,
                  "TAU: Warning: EBS dropped all %lld eligible sample(s) on thread %d "
                  "because no TAU timer was active (ensure a top-level timer runs on "
                  "manually registered threads; further threads omitted).\n",
                  flags->samplesDroppedNoTimer, tid);
        } else {
          TAU_VERBOSE("TAU: EBS dropped all %lld eligible sample(s) on thread %d "
                      "(no active TAU timer).\n",
                      flags->samplesDroppedNoTimer, tid);
        }
      } else {
        TAU_VERBOSE("TAU: EBS dropped %lld sample(s) on thread %d before top-level timer "
                    "init or after teardown.\n",
                    flags->samplesDroppedNoTimer, tid);
      }
    }
  }

  if (tid == 0) {
    // clear the hash map to eliminate memory leaks
    CallSiteCacheMap & mytab = TheCallSiteCache();
    for ( CallSiteCacheMap::iterator it = mytab.begin(); it != mytab.end(); ++it ) {
      CallSiteCacheNode * node = it->second;
      delete node;
    }
    TheCallSiteCache().clear();
    //TheCallSiteCache().erase(TheCallSiteCache().begin(), TheCallSiteCache().end());
#ifdef TAU_BFD
    //Tau_delete_bfd_units();
#endif
  }

  return 0;
}

// When using MPI, we don't start sampling until MPI_Init is done.
// However, some threads may be created before MPI_Init.
// Any such threads are pushed onto TheDeferredInitVector, and
// are initialized once MPI_Init happens.
extern "C" void Tau_sampling_defer_init(void) {
    TauInternalFunctionGuard protects_this_function;
    /* Materialize per-thread signal-handler TLS caches in normal context before
     * another thread later arms a deferred timer targeting this thread. */
    tau_in_sampling_handler = 0;
    tau_sampling_thread_exiting = 0;
    const int tid = RtsLayer::localThreadId();
    (void)TauInternal_CurrentProfiler(tid);
    Tau_MemMgr_initThread(tid);
#ifdef TAU_USE_TLS
    tau_sampling_teardown_guard.touch();
    (void)tau_sampling_flags_by_tid(tid);
#endif
#ifdef SIGEV_THREAD_ID
#ifndef TAU_ANDROID
#ifndef TAU_FUJITSU
#ifdef SYS_gettid
    const pid_t pid = syscall(SYS_gettid);
#elif defined(__NR_gettid)
    const pid_t pid = syscall(__NR_gettid);
#endif
#endif /* TAU_FUJITSU */
#else
    const pid_t pid = JNIThreadLayer::GetThreadSid();
#endif
#ifdef TAU_FX_AARCH64
    const pid_t pid = syscall(__NR_gettid);
#endif
#elif defined(__APPLE__)
    // On macOS, the process-wide itimer interrupts whichever thread is running, so a
    // deferred thread needs no timer of its own, only its sampling state set
    // up once MPI_Init is done.
    const pid_t pid = (pid_t)pthread_mach_thread_np(pthread_self());
#else
    fprintf(stderr, "TAU: WARNING: Thread %d was started before MPI_Init, but this system "
            "doesn't support timer_create. Thread %d will not be sampled!\n", tid, tid);
    const pid_t pid = 0;
    return;
#endif
    const DeferredInit d = DeferredInit(tid, pid);

    RtsLayer::LockEnv();
    TheDeferredInitVector().push_back(d);
    RtsLayer::UnLockEnv();
    TAU_VERBOSE("Deferring sampling start on thread tid=%d pid=%jd\n", tid, (intmax_t)pid);
}

/* *CWL* - This is workaround code for MPI where mvapich2 on Hera was
 found to conflict with EBS sampling operations if EBS was initialized
 before MPI_Init().
 */
extern "C" void Tau_sampling_init_if_necessary(void)
{

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  // sanity check - does the user want sampling at all?
  if (!TauEnv_get_ebs_enabled()) return;

  // If this is an MPI configuration of TAU, don't initialize sampling
  // if MPI_Init hasn't been called yet. This is necessary to prevent
  // problems where the sampling signal interferes with MPI startup.
#ifdef TAU_MPI
  if(Tau_get_usesMPI() == 0) {
    if (RtsLayer::myNode() < 0) {
      // MPI-configured TAU, but MPI has not started and no node has been
      // auto-assigned yet.  Defer to avoid signal conflicts during MPI init.
      Tau_sampling_defer_init();
      return;
    }
    // Node was auto-assigned (non-MPI app running against MPI-configured TAU).
    // Skip the MPI_Initialized check -- MPI will never be initialized.
  } else {
    int mpi_initialized = 0;
    PMPI_Initialized(&mpi_initialized);
    if(!mpi_initialized) {
      Tau_sampling_defer_init();
      return;
    }
  }
#endif

  int tid = RtsLayer::localThreadId();
  // have we initialized already?
  if (getSamplingThrInitialized(tid)) return;

  /* Greetings, intrepid thread developer. We had a problem with OpenMP applications
   * which did not call instrumented functions or regions from an OpenMP region. In
   * those cases, TAU does not get a chance to initialize sampling on any thread other
   * than thread 0. By making this region an OpenMP parallel region, we initialize
   * sampling on all (currently known) OpenMP threads. Any threads created after this
   * point may not be recognized by TAU. But this should catch the 99% case.
   * By the way, this doesn't work on PGI. the master thread does all the work,
   * and the other threads don't get initialized. Just hope that with PGI, there
   * are instrumented functions inside the parallel regions, otherwise sampling
   * will only work on thread 0.  */
#if 0 && defined(TAU_OPENMP) && !defined(TAU_PTHREAD) && !defined(__PGI)
  // if the master thread is in TAU, in a non-parallel region
  if (omp_get_num_threads() == 1) {
    /* FIRST! make sure that we don't process samples while in this code */

    /* WE HAVE TO DO THIS! Otherwise, we end up with deadlock. Don't worry,
     * it is OK, because we know(?) there are no other active threads
     * thanks to the #define three lines above this */
    int numEnvLocks = RtsLayer::getNumEnvLocks();
    int numDBLocks = RtsLayer::getNumDBLocks();
    int tmpLocks = numEnvLocks;
    // This looks strange, but we want to make sure we REALLY unlock the locks
    while (tmpLocks > 0) {
      tmpLocks = RtsLayer::UnLockEnv();
    }
    tmpLocks = numDBLocks;
    while (tmpLocks > 0) {
      tmpLocks = RtsLayer::UnLockDB();
    }

    // do this for all threads
	int dummy = 0;
	int all_threads = omp_get_max_threads();
#pragma omp parallel for ordered
    for (dummy = 0 ; dummy < all_threads ; dummy++) {
        // but do it sequentially.
		//
        // Protect TAU from itself
        TauInternalFunctionGuard protects_this_function;
#pragma omp ordered
      {
#pragma omp critical (creatingtopleveltimer)
        {
          // Getting the thread ID registers the OpenMP thread.
          int myTid = Tau_get_thread ();
          if (!getSamplingThrInitialized(myTid)) {
            Tau_sampling_init(myTid);
            setSamplingThrInitialized(myTid,true);
            TAU_VERBOSE("Thread %d, %d initialized sampling\n", tid, myTid);
          }
        }    // critical
      }    // ordered
    }    // for
    /* WE HAVE TO DO THIS! The environment was locked before we entered
     * this function, we unlocked it, so re-lock it for safety */
    for (tmpLocks = 0; tmpLocks < numDBLocks; tmpLocks++) {
      RtsLayer::LockDB();
    }
    for (tmpLocks = 0; tmpLocks < numEnvLocks; tmpLocks++) {
      RtsLayer::LockEnv();
    }
  }

#else
// handle all other cases!
  if (!getSamplingThrInitialized(tid)) {
    setSamplingThrInitialized(tid, true);
    Tau_sampling_init(tid, 0);
    TAU_VERBOSE("Thread %d initialized sampling\n", tid);
  }
#endif
}

/* Byte-addressed finalization vector; always grown and accessed under
 * RtsLayer::LockEnv() so concurrent thread teardown cannot race vector
 * reallocation against writes to thrFinalized[tid]. */
struct thrFinalizedVector : vector<uint8_t> {
    thrFinalizedVector() {
        // nothing
    }

    virtual ~thrFinalizedVector(){
        Tau_destructor_trigger();
    }
};

static inline void ensureThrFinalizedSize(thrFinalizedVector * v, int tid) {
    if (tid >= 0 && v->size() <= (size_t)tid) {
        v->resize((size_t)tid + 1, 0);
    }
}

extern "C"
void Tau_sampling_finalize_if_necessary(int tid)
{
    static bool main_finalized = false;

    TAU_VERBOSE("TAU: Finalize(if necessary) <Node=%d.Thread=%d> finalizing sampling...\n", RtsLayer::myNode(), tid); fflush(stderr);

    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;

    static thrFinalizedVector thrFinalized;

    // before wrapping things up, stop listening to signals.
    sigset_t x;
    sigemptyset(&x);
    sigaddset(&x, TAU_ALARM_TYPE);
#if defined(PTHREADS) || defined(TAU_OPENMP)
    pthread_sigmask(SIG_BLOCK, &x, NULL);
#else
    sigprocmask(SIG_BLOCK, &x, NULL);
#endif

#if !defined(__APPLE__) && !defined(TAU_WINDOWS)
    // Perform the one-time dlsym(RTLD_DEFAULT, ...) lookup for Julia before
    // acquiring LockEnv (which aliases LockDB), avoiding a loader-lock cycle
    // with the memory wrapper.
    (void)Tau_sampling_get_julia_resolver();
#endif

    if (tid == 0 && !main_finalized) {
      TAU_VERBOSE("TAU: <Node=%d.Thread=%d> finalizing sampling...\n", RtsLayer::myNode(), tid); fflush(stdout);
      RtsLayer::LockEnv();
      // check again, someone else might already have finalized by now.
      if (!main_finalized) {
        collectingSamples.store(0, std::memory_order_release);
        /* Disable the signal and cancel all timers now, before any static
         * locals are destroyed.  Tau_sampling_finalize() below only cancels
         * the calling thread's timer; worker-thread timers are handled here. */
        Tau_sampling_disable_signal();
        main_finalized = true;
      }
      RtsLayer::UnLockEnv();
    }

    RtsLayer::LockEnv();
    ensureThrFinalizedSize(&thrFinalized, tid);
    if (tid >= 0 && !thrFinalized[tid]) {
        tau_sampling_flags_by_tid(tid)->samplingEnabled.store(0, std::memory_order_release);
        thrFinalized[tid] = 1;
        Tau_sampling_finalize(tid);
    }
    RtsLayer::UnLockEnv();

    // Kevin: should we finalize all threads on this process? I think so.
    if (tid == 0) {
        int totalThreads = RtsLayer::getTotalThreads();
        for (int i = 0; i < totalThreads; i++) {
            RtsLayer::LockEnv();
            ensureThrFinalizedSize(&thrFinalized, i);
            if (!thrFinalized[i]) {
                thrFinalized[i] = 1;
                Tau_sampling_finalize(i);
            }
            RtsLayer::UnLockEnv();
        }
    }
}

/* Disable the sampling signal and cancel all outstanding timers.
 * Called before TAU's static locals in Tau_create_top_level_timer_if_necessary_task
 * are destroyed, so that in-flight or pending SIGPROF/SIGALRM signals cannot
 * race against the destructors and cause use-after-free crashes. */
void Tau_sampling_disable_signal() {
    const bool sig_installed = tau_sampling_signal_installed.load(std::memory_order_acquire);
#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
    const bool map_initialized = tau_thread_timer_map_initialized.load(std::memory_order_acquire);
    if (!sig_installed && !map_initialized) {
        return;
    }
#else
    if (!sig_installed) {
        return;
    }
#endif

    // Guard signal/timer teardown when invoked from static destructors
    // (such as ~TauTimerStaticsGuard) outside an enclosing TAU scope.
    TauInternalFunctionGuard protects_this_function;

    if (sig_installed) {
        /* Reset the signal action to SIG_IGN.  Pending signals to any thread are
         * discarded immediately; no future delivery will invoke the handler. */
        struct sigaction ign;
        memset(&ign, 0, sizeof(struct sigaction));
        ign.sa_handler = SIG_IGN;
        sigaction(TAU_ALARM_TYPE, &ign, NULL);
    }

#if defined(SIGEV_THREAD_ID) && !defined(TAU_BGQ) && !defined(TAU_FUJITSU)
    if (map_initialized) {
        /* Cancel all per-thread POSIX timers that were not already removed.
         * Tau_sampling_finalize() only cancels the timer for the calling thread,
         * so worker-thread timers remain live after finalization from thread 0. */
        std::lock_guard<std::mutex> guard(TheThreadTimerMapMutex());
        for (auto& kv : TheThreadTimerMap()) {
            timer_delete(kv.second);
        }
        TheThreadTimerMap().clear();
    }
#else
    if (sig_installed) {
        /* Cancel the process-wide interval timer. */
        struct itimerval zero;
        memset(&zero, 0, sizeof(struct itimerval));
        setitimer(TAU_ITIMER_TYPE, &zero, NULL);
    }
#endif
}

void Tau_sampling_stop_sampling() {
    collectingSamples.store(0, std::memory_order_release);
    Tau_sampling_disable_signal();
}

#ifdef __APPLE__
/* On macOS, an itimer survives exec, but the SIGPROF handler reverts to the default
 * action, which kills the new image before TAU can reinstall the handler.
 * Disarm the timer when we intercept the exec, restoring it if the exec fails. */
#include <spawn.h>

#define TAU_DYLD_INTERPOSE(replacement, replacee) \
  __attribute__((used)) static struct { const void * r; const void * o; } \
  tau_interpose_##replacee __attribute__((section("__DATA,__interpose"))) = \
  { (const void *)&replacement, (const void *)&replacee };

static bool Tau_sampling_suspend_itimer_for_exec(struct itimerval * saved) {
  if (!collectingSamples.load(std::memory_order_acquire)) return false;
  struct itimerval zero;
  memset(&zero, 0, sizeof(zero));
  return setitimer(TAU_ITIMER_TYPE, &zero, saved) == 0;
}

static void Tau_sampling_resume_itimer_after_exec(bool suspended, const struct itimerval * saved) {
  if (suspended) {
    setitimer(TAU_ITIMER_TYPE, saved, NULL);
  }
}

static int tau_interposed_execve(const char * path, char * const argv[], char * const envp[]) {
  struct itimerval saved;
  bool suspended = Tau_sampling_suspend_itimer_for_exec(&saved);
  int ret = execve(path, argv, envp);
  int saved_errno = errno;
  Tau_sampling_resume_itimer_after_exec(suspended, &saved);
  errno = saved_errno;
  return ret;
}
TAU_DYLD_INTERPOSE(tau_interposed_execve, execve)

static bool Tau_spawn_is_exec(const posix_spawnattr_t * attrp) {
  short flags = 0;
  return attrp != NULL && posix_spawnattr_getflags(attrp, &flags) == 0
      && (flags & POSIX_SPAWN_SETEXEC);
}

static int tau_interposed_posix_spawn(pid_t * pid, const char * path,
    const posix_spawn_file_actions_t * file_actions, const posix_spawnattr_t * attrp,
    char * const argv[], char * const envp[]) {
  struct itimerval saved;
  bool suspended = Tau_spawn_is_exec(attrp) && Tau_sampling_suspend_itimer_for_exec(&saved);
  int ret = posix_spawn(pid, path, file_actions, attrp, argv, envp);
  Tau_sampling_resume_itimer_after_exec(suspended, &saved);
  return ret;
}
TAU_DYLD_INTERPOSE(tau_interposed_posix_spawn, posix_spawn)

static int tau_interposed_posix_spawnp(pid_t * pid, const char * file,
    const posix_spawn_file_actions_t * file_actions, const posix_spawnattr_t * attrp,
    char * const argv[], char * const envp[]) {
  struct itimerval saved;
  bool suspended = Tau_spawn_is_exec(attrp) && Tau_sampling_suspend_itimer_for_exec(&saved);
  int ret = posix_spawnp(pid, file, file_actions, attrp, argv, envp);
  Tau_sampling_resume_itimer_after_exec(suspended, &saved);
  return ret;
}
TAU_DYLD_INTERPOSE(tau_interposed_posix_spawnp, posix_spawnp)
#endif /* __APPLE__ */

#endif //TAU_WINDOWS && TAU_ANDROID
