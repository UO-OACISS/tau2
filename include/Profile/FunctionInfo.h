/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 1997  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/***************************************************************************
 **	File 		: FunctionInfo.h				  **
 **	Description 	: TAU Profiling Package				  **
 **	Author		: Sameer Shende					  **
 **	Contact		: tau-bugs@cs.uoregon.edu                 	  **
 **	Documentation	: See http://www.cs.uoregon.edu/research/tau      **
 ***************************************************************************/

#ifndef _FUNCTIONINFO_H_
#define _FUNCTIONINFO_H_

#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#include <atomic>

using namespace std;

/////////////////////////////////////////////////////////////////////
//
// class FunctionInfo
//
// This class is intended to be instantiated once per function
// (or other code block to be timed) as a static variable.
//
// It will be constructed the first time the function is called,
// and that constructor registers this object (and therefore the
// function) with the timer system.
//
//////////////////////////////////////////////////////////////////////

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */
extern int Tau_Global_numCounters;
extern int Tau_Global_numGPUCounters;
#ifdef __cplusplus
}
#endif /* __cplusplus */

//TODO: DYNATHREAD
#define TAU_STORAGE(type, variable, init) type variable = init 
#define TAU_MULTSTORAGE(type, variable, init) type variable[TAU_MAX_COUNTERS] = {init}

#if defined(TAUKTAU) && defined(TAUKTAU_MERGE)
#include <Profile/KtauFuncInfo.h>
#endif /* TAUKTAU && TAUKTAU_MERGE */

#ifdef RENCI_STFF
#include "Profile/RenciSTFF.h"
#endif //RENCI_STFF

#include "Profile/TauEnv.h"

// For EBS Sampling Profiles with custom allocator support
#ifndef TAU_WINDOWS
#include <sys/types.h>
#include <unistd.h>
#include <map>

#include <Profile/TauPathHash.h>
#include "Profile/TauSampling.h"

#ifdef TAU_SS_ALLOC_SUPPORT
#include <Profile/TauSsAllocator.h>
#define SS_ALLOCATOR tau_ss_allocator
#else
#define SS_ALLOCATOR std::allocator
#endif //TAU_SS_ALLOC_SUPPORT
#endif //TAU_WINDOWS

// Forward declaration
namespace tau {
  class TauUserEvent;
}


class FunctionInfo
{
public:
  // Construct with the name of the function and its type.
  FunctionInfo(const char* name, const char * type,
	       TauGroup_t ProfileGroup = TAU_DEFAULT,
	       const char *ProfileGroupName = "TAU_DEFAULT", bool InitData = true);
  FunctionInfo(const char* name, const std::string& type,
	       TauGroup_t ProfileGroup = TAU_DEFAULT,
	       const char *ProfileGroupName = "TAU_DEFAULT", bool InitData = true);
  FunctionInfo(const std::string& name, const std::string& type,
	       TauGroup_t ProfileGroup = TAU_DEFAULT,
	       const char *ProfileGroupName = "TAU_DEFAULT", bool InitData = true);
  FunctionInfo(const std::string& name, const char * type,
	       TauGroup_t ProfileGroup = TAU_DEFAULT,
	       const char *ProfileGroupName = "TAU_DEFAULT", bool InitData = true);

  FunctionInfo(const FunctionInfo& X) ;
  // When we exit, we have to clean up.
  ~FunctionInfo();
  FunctionInfo& operator= (const FunctionInfo& X) ;

  void FunctionInfoInit(TauGroup_t PGroup, const char *PGroupName,
			bool InitData);

#if defined(TAUKTAU) && defined(TAUKTAU_MERGE)
  KtauFuncInfo* GetKtauFuncInfo(int tid) { return &( getFunctionMetric(tid)->KernelFunc); }
#endif /* TAUKTAU && TAUKTAU_MERGE */

  inline void ExcludeTime(double *t, int tid);
  inline void AddInclTime(double *t, int tid);
  inline void AddExclTime(double *t, int tid);

  inline void IncrNumCalls(int tid);
  inline void IncrNumSubrs(int tid);
  inline bool GetAlreadyOnStack(int tid);
  inline void SetAlreadyOnStack(bool value, int tid);
  // Combined hot-path helper: increments NumCalls and atomically checks/sets
  // AlreadyOnStack in a single getFunctionMetric call.  Returns true if the
  // function was *already* on the stack (i.e. AddInclFlag should be false).
  inline bool IncrCallsAndCheckStack(int tid);

#ifdef TAU_PROFILEMEMORY
  tau::TauUserEvent * MemoryEvent;
  tau::TauUserEvent * GetMemoryEvent(void) { return MemoryEvent; }
#endif // TAU_PROFILEMEMORY
#ifdef TAU_PROFILEHEADROOM
  tau::TauUserEvent * HeadroomEvent;
  tau::TauUserEvent * GetHeadroomEvent(void) { return HeadroomEvent; }
#endif // TAU_PROFILEHEADROOM

#ifdef RENCI_STFF
  // signatures for inclusive time for each counter in each thread
  ApplicationSignature** GetSignature(int tid) {
    return getFunctionMetric(tid)->Signatures;
  }
#endif //RENCI_STFF

private:
  bool setPathHistograms=false;
  // A record of the information unique to this function.
  // Statistics about calling this function.
  struct FunctionMetrics{//TODO: DYNATHREAD
#if defined(TAUKTAU) && defined(TAUKTAU_MERGE)
  TAU_STORAGE(KtauFuncInfo, KernelFunc);
#endif /* KTAU && KTAU_MERGE */

#ifdef RENCI_STFF
  // signatures for inclusive time for each counter in each thread
  TAU_MULTSTORAGE(ApplicationSignature*, Signatures, NULL);
#endif //RENCI_STFF

  TAU_STORAGE(long, NumCalls, 0);
  TAU_STORAGE(long, NumSubrs, 0);
  TAU_MULTSTORAGE(double, ExclTime, 0);
  TAU_MULTSTORAGE(double, InclTime, 0);
  TAU_STORAGE(bool, AlreadyOnStack, false);
  TAU_MULTSTORAGE(double, dumpExclusiveValues, 0);
  TAU_MULTSTORAGE(double, dumpInclusiveValues, 0);
  #if !defined(_AIX) && !defined(TAU_WINDOWS)
    //TODO: DYNAPROF the dynamic implementation of this needs more work
    TauPathHashTable<TauPathAccumulator> *pathHistogram=NULL;
  #endif /* _AIX */
  };


struct FMetricListVector : vector<FunctionMetrics *>{
    FMetricListVector() {
        // nothing
    }

    virtual ~FMetricListVector(){
	//destructed=true;
        Tau_destructor_trigger();
    }
};

// Metric list -- one entry per thread
FMetricListVector FMetricList;

// Mutex which protects FMetricList
std::mutex fInfoVectorMutex;

struct FMetricListVector_local : vector<FunctionMetrics *>{
    FMetricListVector_local() {
        // nothing
    }

    virtual ~FMetricListVector_local(){
        // Mark the cache as destroyed BEFORE clearing it, so that any signal
        // handler firing during teardown sees the flag and skips the cache.
        // Also call clear() so that size() becomes 0 before the base class
        // ~vector<> frees the buffer (without nulling _M_start/_M_finish),
        // preventing stale non-zero size() reads from freed memory.
        FunctionInfo::MetricThreadCacheDestroyed = true;
        this->clear();
    }
};

// Thread-local optimization for the FMetricList.
// We need a thread-local FMetricList, which means a thread-local member.
// C++ doesn't allow a thread_local member variable, only thread-local statics.
// Pthread TLS only allows a maximum of 1,024 such variables,
// and we need to support more timers than that.
//
// This keeps a sequential ID number for each FunctionInfo instance.
// This is used an an index into the static thread_local MetricThreadCache.
static thread_local FMetricListVector_local  MetricThreadCache;    //vector<FunctionMetrics*>* MetricThreadCache; // One entry per instance
//static thread_local FMetricListVector MetricThreadCache; // One entry per instance #Fixes opari bug, breaks pthreads
// Set to true by ~FMetricListVector_local to signal that MetricThreadCache has been
// destroyed. Trivial thread_local (no destructor) so its storage outlives the
// non-trivial TLS destructors. Checked in getFunctionMetric() to avoid accessing
// freed cache storage from a signal handler that fires during thread teardown.
static thread_local bool MetricThreadCacheDestroyed;
// Set to true while MetricThreadCache is being mutated (push_back / operator[]=).
// std::vector::push_back can reallocate, temporarily leaving internal pointers
// (_M_start / _M_finish / _M_end_of_storage) in a partially-updated state.
// A SIGPROF handler that calls getFunctionMetric() on the same thread during
// this window would read a garbage FunctionMetrics* from the cache, leading to
// a non-deterministic segfault in TauPathHashTable::get().
// By skipping the TLS cache fast-path whenever this flag is set, the signal
// handler falls through to the mutex-protected FMetricList slow-path instead.
// The mutex is always released before MetricThreadCache is touched, so it is
// safe to acquire at that point.  volatile ensures the compiler cannot hoist
// or reorder the flag stores relative to the push_back calls.
static thread_local volatile bool MetricThreadCacheBeingModified;
// Registered TAU thread ID that MetricThreadCache currently belongs to (-1
// until populated on first self-thread miss). Trivial TLS (no init guard or
// destructor) avoids freezing at 0 on pre-registration accesses and avoids
// triggering lazy OpenMP thread registration from foreign runtime/GPU threads.
static thread_local int MetricThreadCacheTid;
static std::atomic<uint64_t> next_id; // The next available ID; incremented when function_info_id is set.
uint64_t function_info_id; // This is set in FunctionInfo::FunctionInfoInit()
// Written once (to false) during shutdown; read on every getFunctionMetric() call by all
// threads. Must be atomic to avoid a data race under the C++ memory model.
static std::atomic<bool> use_metric_tls;
//static bool destructed;
//static thread_local bool destructed_local;
//bool& Tau_is_destroyed(void);
// getFunctionMetric(tid) returns the pointer to this instance's FunctionMetric 
// for the given tid. Uses thread-local cache if tid = this thread.
FunctionMetrics* getFunctionMetric(unsigned int tid){
    FunctionMetrics* MOut = NULL;
    /*if(destructed||destructed_local){
	    fprintf(stderr,"TAU Warning: getting function from destructed thread!\n");
	    return MOut;
    }*/
    const int itid = static_cast<int>(tid);

    // Use thread-local optimization if the current thread is requesting its own metrics.
    // After the first time a thread requests its own metrics, we no longer have to lock.
    // (If requesting a *different* thread's metrics, we have to use the slow path.)
    // Skip the cache if MetricThreadCacheDestroyed is true: this thread's TLS is being
    // torn down and MetricThreadCache may have already been destructed.  The base class
    // ~vector<> frees the buffer without nulling _M_start/_M_finish, so size() can still
    // return a stale non-zero value and operator[] would read freed memory.
    if(use_metric_tls.load(std::memory_order_relaxed) && itid == MetricThreadCacheTid && !MetricThreadCacheDestroyed && !MetricThreadCacheBeingModified){
        if(MetricThreadCache.size() > function_info_id) {
            MOut = MetricThreadCache.operator[](function_info_id);
            if(MOut != NULL) {
                return MOut;
            }
        }
    }
    // Not in thread-local cache, or cache not searched.
    // Grow FMetricList under the mutex, then release before touching TLS
    // (avoids malloc-under-lock and minimises lock hold time).
    {
        std::lock_guard<std::mutex> guard(fInfoVectorMutex);
        while(FMetricList.size()<=tid){
            FMetricList.push_back(new FunctionMetrics());
#ifndef TAU_WINDOWS
            if(setPathHistograms){//TODO: DYNAPROF
                int topThread=FMetricList.size()-1;
                FMetricList[topThread]->pathHistogram=new TauPathHashTable<TauPathAccumulator>(topThread);
            }
#endif
        }
        MOut=FMetricList[tid];
    } // lock released here; MOut points to a stable heap object

    // Populate TLS cache outside the lock.
    // Skip if MetricThreadCacheDestroyed: writing to a destructed vector is UB and unsafe
    // in a signal handler (push_back -> malloc is not async-signal-safe).
    // Also skip if MetricThreadCacheBeingModified: a SIGPROF handler may have re-entered
    // getFunctionMetric() while the outer call is mid-push_back; the outer call will
    // finish the update once the signal handler returns.
    if(use_metric_tls.load(std::memory_order_relaxed) && !MetricThreadCacheDestroyed && !MetricThreadCacheBeingModified) {
        const bool same_tid = (itid == MetricThreadCacheTid);
        if(same_tid || RtsLayer::isCurrentThread(itid)) {
            MetricThreadCacheBeingModified = true;
            if(!same_tid) {
                // Discard any entries cached under a pre-registration tid
                // (e.g., tid 0 on an untracked pthread before RegisterThread()).
                if(MetricThreadCacheTid != -1) {
                    MetricThreadCache.clear();
                }
                MetricThreadCacheTid = itid;
            }
            // Ensure the MetricThreadCache vector is long enough to hold the new entry.
            while(MetricThreadCache.size() <= function_info_id) {
                MetricThreadCache.push_back(NULL);
            }
            // Store the FunctionMetrics pointer in the thread-local cache
            MetricThreadCache.operator[](function_info_id) = MOut;
            MetricThreadCacheBeingModified = false;
        }
    }
    if(MOut==NULL){
	    fprintf(stderr,"TAU Warning: getFunctionMetric returning NULL!\n");
    }
    return MOut;

}

public:
  char *Name;
  char *Type;
  char *GroupName;
  char *AllGroups;
  char const * FullName;
  x_uint64 FunctionId;
  unsigned long StartAddr;
  unsigned long StopAddr;

  /* For EBS Sampling Profiles */
  // *CWL* - these need to be per-thread structures, just like the
  //         the data values above.
  //         They will also potentially need per-counter information
  //         eventually.
  //  map<unsigned long, unsigned int> *pcHistogram;
#ifndef TAU_WINDOWS
//#ifndef _AIX
  //TauPathHashTable<TauPathAccumulator> *pathHistogram[TAU_MAX_THREADS];

  // For CallSite discovery
  bool isCallSite;
  bool callSiteResolved;
  unsigned long callSiteKeyId;
  FunctionInfo *firstSpecializedFunction;
  char *ShortenedName;
  void SetShortName(std::string& str) { ShortenedName = strdup(str.c_str()); }
  const char* GetShortName() const { return ShortenedName; }
  inline TauPathHashTable<TauPathAccumulator>* GetPathHistogram(int tid){//TODO: DYNAPROF
    return getFunctionMetric(tid)->pathHistogram;
  }
  inline TauPathHashTable<TauPathAccumulator>* GetPathHistogramSignalSafe(unsigned int tid) {
    // Non-blocking, allocation-free lookup for async sampling signal handlers.
    // Reads the TLS cache without mutating it, and falls back to try_to_lock on
    // fInfoVectorMutex without growing FMetricList or allocating.
    if (use_metric_tls.load(std::memory_order_relaxed) &&
        !MetricThreadCacheDestroyed && !MetricThreadCacheBeingModified &&
        MetricThreadCacheTid == static_cast<int>(tid)) {
      if (MetricThreadCache.size() > function_info_id) {
        FunctionMetrics *m = MetricThreadCache.operator[](function_info_id);
        if (m != NULL) {
          return m->pathHistogram;
        }
      }
    }
    std::unique_lock<std::mutex> guard(fInfoVectorMutex, std::try_to_lock);
    if (!guard.owns_lock() || tid >= FMetricList.size() || FMetricList[tid] == NULL) {
      return NULL;
    }
    return FMetricList[tid]->pathHistogram;
  }
  inline int getPathHistogramSize()
  {
	return FMetricList.size();
  }

  /* EBS Sampling Profiles */
  bool addPcSample(unsigned long *pc, int tid, double interval[TAU_MAX_COUNTERS]);
//#endif /* _AIX */
#endif // TAU_WINDOWS

  inline double *getDumpExclusiveValues(int tid) {
    return getFunctionMetric(tid)->dumpExclusiveValues;
  }

  inline double *getDumpInclusiveValues(int tid) {
    return getFunctionMetric(tid)->dumpInclusiveValues;
  }

  // Cough up the information about this function.
  void SetName(std::string & str) { Name = strdup(str.c_str()); }
  const char* GetName() const { return Name; }

  void SetType(char const * str) {
    Type = strdup(str);
  }
  char const * GetType() const {
    return Type;
  }

  const char* GetPrimaryGroup() const { return GroupName; }
  const char* GetAllGroups() const { return AllGroups; }
  void SetPrimaryGroupName(const char *newname) {
    GroupName = strdup(newname);
    AllGroups = strdup(newname); /* to make it to the profile */
  }
  void SetPrimaryGroupName(std::string newname) {
    GroupName = strdup(newname.c_str());
    AllGroups = strdup(newname.c_str()); /* to make it to the profile */
  }

  char const * GetFullName(); /* created on demand, cached */

  x_uint64 GetFunctionId() ;
  long GetCalls(int tid) { return getFunctionMetric(tid)->NumCalls; }
  void SetCalls(int tid, long calls) { getFunctionMetric(tid)->NumCalls = calls; }
  long GetSubrs(int tid) {  return getFunctionMetric(tid)->NumSubrs; }
  void SetSubrs(int tid, long subrs) { getFunctionMetric(tid)->NumSubrs = subrs; }
  void ResetExclTimeIfNegative(int tid);


  double *getInclusiveValues(int tid){
    printf ("TAU: Warning, potentially evil function called\n");
    return getFunctionMetric(tid)->InclTime;
  }
  
  double *getExclusiveValues(int tid){
    printf ("TAU: Warning, potentially evil function called\n");
    return getFunctionMetric(tid)->ExclTime;
  }

  void getInclusiveValues(int tid, double *values){
    FunctionMetrics* tmp = getFunctionMetric(tid);
    if(tmp==NULL)return;
 	  
    for(int i=0; i<Tau_Global_numCounters; i++) {
        values[i] = tmp->InclTime[i];
    }
  }
  void getExclusiveValues(int tid, double *values){
    FunctionMetrics* tmp = getFunctionMetric(tid);
    if(tmp==NULL)return;
	  
    for(int i=0; i<Tau_Global_numCounters; i++) {
        values[i] = tmp->ExclTime[i];
    }
  }

  void SetExclTimeZero(int tid) {
    FunctionMetrics* tmp = getFunctionMetric(tid);
    if(tmp==NULL)return;
	  
    for(int i=0;i<Tau_Global_numCounters;i++) {
      tmp->ExclTime[i] = 0;
    }
  }
  void SetInclTimeZero(int tid) {
    FunctionMetrics* tmp = getFunctionMetric(tid);
    if(tmp==NULL)return;
	  
    for(int i=0;i<Tau_Global_numCounters;i++) {
      tmp->InclTime[i] = 0;
    }
  }

  //Returns the array of exclusive counter values.
  //double * GetExclTime(int tid) { return ExclTime[tid]; }
  double *GetExclTime(int tid);
  double *GetInclTime(int tid);
  inline void SetExclTime(int tid, double *excltime) {
    FunctionMetrics* tmp = getFunctionMetric(tid);
      if(tmp==NULL)return;
    for(int i=0;i<Tau_Global_numCounters;i++) {
      tmp->ExclTime[i] = excltime[i];
    }
  }
  inline void SetInclTime(int tid, double *incltime) {
    FunctionMetrics* tmp = getFunctionMetric(tid);
    if(tmp==NULL)return;	  
    for(int i=0;i<Tau_Global_numCounters;i++)
      tmp->InclTime[i] = incltime[i];
  }


  inline void AddInclTimeForCounter(double value, int tid, int counter) { getFunctionMetric(tid)->InclTime[counter] += value; }
  inline void AddExclTimeForCounter(double value, int tid, int counter) { getFunctionMetric(tid)->ExclTime[counter] += value; }
  inline void SetExclTimeForCounter(double value, int tid, int counter) { getFunctionMetric(tid)->ExclTime[counter] = value; }
  inline double GetInclTimeForCounter(int tid, int counter) { return getFunctionMetric(tid)->InclTime[counter]; }
  inline double GetExclTimeForCounter(int tid, int counter) { return getFunctionMetric(tid)->ExclTime[counter]; }

  TauGroup_t GetProfileGroup() const {return MyProfileGroup_; }
  void SetProfileGroup(TauGroup_t gr) {MyProfileGroup_ = gr; }


 /*if (RtsLayer::TheRankExclusionMode() != RtsLayer::SpatialExclusionMode::UNSET) {
        const int my_rank = RtsLayer::TheNode(); // Get current MPI rank
        switch (RtsLayer::TheRankExclusionMode()) {
            case RtsLayer::SpatialExclusionMode::INCLUDE:
                if (RtsLayer::TheRankExclusionSet().count(my_rank) == 0) return true;
                break;
            case RtsLayer::SpatialExclusionMode::EXCLUDE:
                if (RtsLayer::TheRankExclusionSet().count(my_rank) > 0) return true;
                break;
            case RtsLayer::SpatialExclusionMode::UNSET:
                 break;
        }
    }*/





  inline bool IsExcluded() const {

    if (RtsLayer::TheRankExclusionMode() != RtsLayer::SpatialExclusionMode::UNSET) {
        static thread_local uint64_t cached_rank_version = ~uint64_t(0); // Start with invalid version (UINT64_MAX)
        static thread_local bool is_this_rank_excluded = false;

        uint64_t current_rank_version = RtsLayer::TheRankExclusionVersion().load(std::memory_order_relaxed);

        if (cached_rank_version != current_rank_version) {
            // Cache is invalid, must recompute the result for this thread
            const int my_rank = RtsLayer::TheNode();
            const auto& rank_set = RtsLayer::TheRankExclusionSet();
            const bool rank_in_set = rank_set.count(my_rank) > 0;

            if (RtsLayer::TheRankExclusionMode() == RtsLayer::SpatialExclusionMode::INCLUDE) {
                is_this_rank_excluded = !rank_in_set;
            } else { // Mode is EXCLUDE
                is_this_rank_excluded = rank_in_set;
            }
            cached_rank_version = current_rank_version;
        }

        if (is_this_rank_excluded) return true;
    }	
	
	// Get a reference to the global blacklist mask.
  	const TauGroup_t& blacklist = RtsLayer::TheProfileBlackMask();
	const bool exclude_default =
        RtsLayer::TheExcludeDefaultGroup().load(std::memory_order_relaxed);

  	if (blacklist != 0 || exclude_default ) {
    bool is_blacklisted =  ((MyProfileGroup_ & blacklist) && (MyProfileGroup_ != TAU_DEFAULT)); //Everyt bit is set in TAU_DEFAULT so we exclude it from the TAU_EXCLUDE check
    if(is_blacklisted){
	    //printf("FOUND BLACKLIST!!!\n");
		return(true);
    }
	//printf("Excluding Default: %d, for group: %#lx\n",exclude_default, MyProfileGroup_);
	bool blacklisted_as_default =
            (exclude_default && (MyProfileGroup_ == TAU_DEFAULT));
    if (blacklisted_as_default)
	{return true;}
  }
  return false;
  }
  
  bool IsThrottled() const {
    /* Fast path 1: per-function throttle.
     * TAU_DISABLE == 0x00000000, so !MyProfileGroup_ means TAU's automatic
     * throttle has permanently disabled this function. */
    if (!MyProfileGroup_) return true;

    /* Fast path 2: global instrumentation kill-switch. tau_instrumentation_enabled 
     * is a direct GOT symbol, not a PLT call. */
    if (!tau_instrumentation_enabled) return true;

    /* Fast path 3: if the dynamic profiling-control API (group masks,
     * exclusion patterns, SIGUSR2 toggle) has never been invoked. */
    if (!tau_active_profiling) return false;

    /* Dynamic API checks (rarely reached). */
    if (!(MyProfileGroup_ & RtsLayer::TheProfileMask())) return true;
    return this->IsExcluded();
}


  static void disable_metric_cache() {
    use_metric_tls.store(false);
  }

private:
  TauGroup_t MyProfileGroup_;
};

// Global variables
std::vector<FunctionInfo*>& TheFunctionDB(void);
int& TheSafeToDumpData(void);
int& TheUsingDyninst(void);
int& TheUsingCompInst(void);

//
// For efficiency, make the timing updates inline.
//
inline void FunctionInfo::ExcludeTime(double *t, int tid) {
  // called by a function to decrease its parent functions time
  // exclude from it the time spent in child function
  FunctionMetrics* tmp = getFunctionMetric(tid);
  if(tmp==NULL)return;
  for (int i=0; i<Tau_Global_numCounters; i++) {
    tmp->ExclTime[i] -= t[i];
  }
}


inline void FunctionInfo::AddInclTime(double *t, int tid) {
  FunctionMetrics* tmp = getFunctionMetric(tid);
  if(tmp==NULL)return;
  for (int i=0; i<Tau_Global_numCounters; i++) {
    tmp->InclTime[i] += t[i]; // Add Inclusive time
  }
}

inline void FunctionInfo::AddExclTime(double *t, int tid) {
  FunctionMetrics* tmp = getFunctionMetric(tid);
  if(tmp==NULL)return;	
  for (int i=0; i<Tau_Global_numCounters; i++) {
    tmp->ExclTime[i] += t[i]; // Add Total Time to Exclusive time (-ve)
  }
}

inline void FunctionInfo::IncrNumCalls(int tid) {
  getFunctionMetric(tid)->NumCalls++; // Increment number of calls
} 

inline void FunctionInfo::IncrNumSubrs(int tid) {
  getFunctionMetric(tid)->NumSubrs++;  // increment # of subroutines
}

inline void FunctionInfo::SetAlreadyOnStack(bool value, int tid) {
  FunctionMetrics* tmp = getFunctionMetric(tid);
  if(tmp==NULL)return;
  tmp->AlreadyOnStack = value;
}

inline bool FunctionInfo::GetAlreadyOnStack(int tid) {
  return getFunctionMetric(tid)->AlreadyOnStack;
}

inline bool FunctionInfo::IncrCallsAndCheckStack(int tid) {
  FunctionMetrics* fm = getFunctionMetric(tid);
  if (fm == NULL) return false;
  fm->NumCalls++;
  if (fm->AlreadyOnStack) return true;
  fm->AlreadyOnStack = true;
  return false;
}


void tauCreateFI(void **ptr, const char *name, const char *type,
		 TauGroup_t ProfileGroup , const char *ProfileGroupName);
void tauCreateFI(void **ptr, const char *name, const std::string& type,
		 TauGroup_t ProfileGroup , const char *ProfileGroupName);
void tauCreateFI(void **ptr, const std::string& name, const char *type,
		 TauGroup_t ProfileGroup , const char *ProfileGroupName);
void tauCreateFI(void **ptr, const std::string& name, const std::string& type,
		 TauGroup_t ProfileGroup , const char *ProfileGroupName);
void tauCreateFI_signalSafe(void **ptr, const std::string& name, const char *type,
         TauGroup_t ProfileGroup, const char *ProfileGroupName);


#endif /* _FUNCTIONINFO_H_ */
/***************************************************************************
 * $RCSfile: FunctionInfo.h,v $   $Author: amorris $
 * $Revision: 1.57 $   $Date: 2010/03/19 00:21:13 $
 * POOMA_VERSION_ID: $Id: FunctionInfo.h,v 1.57 2010/03/19 00:21:13 amorris Exp $
 ***************************************************************************/
