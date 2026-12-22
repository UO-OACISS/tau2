/****************************************************************************
 **			TAU Portable Profiling Package			   **
 **			http://www.cs.uoregon.edu/research/tau	           **
 *****************************************************************************
 **    Copyright 1999  						   	   **
 **    Department of Computer and Information Science, University of Oregon **
 **    Advanced Computing Laboratory, Los Alamos National Laboratory        **
 ****************************************************************************/
/***************************************************************************
 **	File 		: TauCallPath.cpp				  **
 **	Description 	: TAU Profiling Package				  **
 **	Contact		: tau-team@cs.uoregon.edu 		 	  **
 **	Documentation	: See http://www.cs.uoregon.edu/research/tau      **
 ***************************************************************************/

//////////////////////////////////////////////////////////////////////
// Include Files 
//////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <atomic>

#ifdef TAU_DOT_H_LESS_HEADERS
#include <iostream>
#include <map>
#include <string>
#include <sstream>
#else /* TAU_DOT_H_LESS_HEADERS */
#include <iostream.h>
#include <map.h>
#include <string.h>
#include <sstream.h>
#endif /* TAU_DOT_H_LESS_HEADERS */

#include <Profile/Profiler.h>

using namespace std;
using namespace tau;

#include <Profile/TauPin.h>


#define TAU_CALLPATH_DEPTH_MIN 2

#if defined(__GNUC__) || defined(__clang__)
#define TAU_CALLPATH_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define TAU_CALLPATH_NOINLINE __attribute__((noinline))
#else
#define TAU_CALLPATH_UNLIKELY(x) (x)
#define TAU_CALLPATH_NOINLINE
#endif

// Stack buffer capacity for formulating callpath keys without heap allocation.
// Handles actual call stacks up to 63 frames deep even when TAU_CALLPATH_DEPTH
// is configured much larger (e.g., 300 under EBS + tracing).
static const int CALLPATH_STACK_KEY_MAX = 64;

// Per-thread 2-way set-associative edge cache: 512 sets x 2 ways = 1024 edges.
// Power-of-two set count allows cheap bitmask indexing.
static const size_t CALLPATH_CACHE_SETS = 512;
static const size_t CALLPATH_CACHE_MASK = CALLPATH_CACHE_SETS - 1;

// 128-byte leading/trailing padding isolates each thread's heap-allocated cache
// from adjacent allocations on 64-byte (x86_64/ARM64) and 128-byte (POWER/Apple)
// cache lines without relying on alignas().
static const size_t CALLPATH_CACHELINE_PAD = 128;

static inline long ptrToLong(const void *ptr)
{
  return (long)(uintptr_t)ptr;
}

struct CallpathCacheEntry {
  const FunctionInfo *parent;
  const FunctionInfo *child;
  FunctionInfo *result;
};

struct CallpathCacheSet {
  CallpathCacheEntry way[2];
  unsigned int nextVictim;
};

struct CallpathThreadCache {
  char padBefore[CALLPATH_CACHELINE_PAD];
  CallpathCacheSet sets[CALLPATH_CACHE_SETS];
  char padAfter[CALLPATH_CACHELINE_PAD];
};

// Trivial TLS fast-path pointer and teardown flag (no constructors/destructors,
// minimal .tbss footprint when TAU_CALLPATH=0). The cache itself is lazily
// heap-allocated only on threads that actually enter CallPathStart().
static thread_local CallpathThreadCache *tl_callpath_cache = NULL;
static thread_local bool tl_callpath_cache_destroyed = false;

namespace {
struct CallpathThreadCacheHolder {
  CallpathThreadCacheHolder() {}
  ~CallpathThreadCacheHolder() {
    // Mark destroyed before freeing so any instrumented C++ TLS destructor
    // running later on this thread falls back cleanly to the slow path.
    tl_callpath_cache_destroyed = true;
    CallpathThreadCache *c = tl_callpath_cache;
    tl_callpath_cache = NULL;
    if (c != NULL) {
      TauInternalFunctionGuard protects_this_function;
      free(c);
    }
  }
};
} // namespace

static TAU_CALLPATH_NOINLINE CallpathThreadCache *initCallpathThreadCache(void)
{
  if (tl_callpath_cache_destroyed) {
    return NULL;
  }
  // Register thread-exit cleanup only on threads that use callpaths.
  static thread_local CallpathThreadCacheHolder holder;
  TAU_UNUSED(holder);

  TauInternalFunctionGuard protects_this_function;
  CallpathThreadCache *c =
      (CallpathThreadCache *)calloc(1, sizeof(CallpathThreadCache));
  if (c != NULL) {
    tl_callpath_cache = c;
  }
  return c;
}

static inline size_t hashCallpathEdge(const FunctionInfo *parent,
                                      const FunctionInfo *child)
{
  // Mix pointer bits (typically 8- or 16-byte aligned) using golden-ratio and
  // splitmix multipliers so adjacent FunctionInfo allocations spread uniformly.
  uint64_t x = ((uint64_t)(uintptr_t)parent * 0x9e3779b97f4a7c15ULL) ^
               (((uint64_t)(uintptr_t)child + 0x517cc1b727220a95ULL) * 0xbf58476d1ce4e5b9ULL);
  x ^= x >> 32;
  return (size_t)(x & CALLPATH_CACHE_MASK);
}


///////////////////////////////////////////////////////////////////////////////
// Orders callpaths by comparing arrays of profiler addresses stored as longs.
// The first element of the array is the array length.
///////////////////////////////////////////////////////////////////////////////
struct CallpathMapCompare
{
  bool operator()(long const * l1, long const * l2) const
  {
    long const len = l1[0];
    if (len != l2[0]) return len < l2[0];
    for (long i = 1; i <= len; ++i) {
      if (l1[i] != l2[i]) return l1[i] < l2[i];
    }
    return false;
  }
};

///////////////////////////////////////////////////////////////////////////////
//
///////////////////////////////////////////////////////////////////////////////
struct CallpathMap : public std::map<long *, FunctionInfo *, CallpathMapCompare>
{
  virtual ~CallpathMap() {
    Tau_destructor_trigger();
  }
};

///////////////////////////////////////////////////////////////////////////////
//
///////////////////////////////////////////////////////////////////////////////
static CallpathMap & TheCallpathMap(void)
{
  static CallpathMap map;
  return map;
}


///////////////////////////////////////////////////////////////////////////////
// How deep should the callpath be? The default value is 2
///////////////////////////////////////////////////////////////////////////////
static int GetCallpathDepth(void)
{
#ifdef TAU_PROFILEPHASE
  return TAU_CALLPATH_DEPTH_MIN;
#else
  static std::atomic<int> cached_depth(0);
  int value = cached_depth.load(std::memory_order_relaxed);
  if (value != 0) {
    return value;
  }
  // Clamp locally before publishing so concurrent callers never observe an
  // unclamped intermediate value.
  value = TauEnv_get_callpath_depth();
  if (value < TAU_CALLPATH_DEPTH_MIN) {
    value = TAU_CALLPATH_DEPTH_MIN;
  }
  cached_depth.store(value, std::memory_order_relaxed);
  return value;
#endif /* TAU_PROFILEPHASE */
}


///////////////////////////////////////////////////////////////////////////////
// Populate stackBuf (capacity CALLPATH_STACK_KEY_MAX) if the actual callstack
// length up to maxDepth fits; otherwise allocate an exact-sized heap array in
// *heapOut and return it. Sets *outLen to the stored frame count (key[0]).
///////////////////////////////////////////////////////////////////////////////
static long *formulateComparisonKey(Profiler *current,
                                    long *stackBuf,
                                    int maxDepth,
                                    int *outLen,
                                    long **heapOut)
{
  *heapOut = NULL;
#ifdef TAU_PROFILEPHASE
  (void)maxDepth;
  // Phase profiles are always 2 deep: [ThisFunction, nearest phase or root].
  stackBuf[0] = 2;
  stackBuf[1] = ptrToLong(current->ThisFunction);
  stackBuf[2] = 0;
  Profiler *p = current->ParentProfiler;
  while (p != NULL) {
    stackBuf[2] = ptrToLong(p->ThisFunction);
    if (p->GetPhase()) break;
    p = p->ParentProfiler;
  }
  *outLen = 2;
  return stackBuf;
#else
  int limit = maxDepth;
  int fastLimit = (limit < CALLPATH_STACK_KEY_MAX - 1) ? limit : (CALLPATH_STACK_KEY_MAX - 1);
  int i = 1;
  Profiler *p = current;
  while (p != NULL && i <= fastLimit) {
    stackBuf[i++] = ptrToLong(p->ThisFunction);
    p = p->ParentProfiler;
  }
  if (p == NULL || (i - 1) >= limit) {
    int len = i - 1;
    stackBuf[0] = len;
    *outLen = len;
    return stackBuf;
  }

  // Actual callstack exceeds CALLPATH_STACK_KEY_MAX - 1 frames and maxDepth
  // allows more: count remaining frames up to maxDepth and allocate once.
  int total = i - 1;
  Profiler *scan = p;
  while (scan != NULL && total < limit) {
    ++total;
    scan = scan->ParentProfiler;
  }
  long *heapBuf = new long[total + 1];
  heapBuf[0] = total;
  memcpy(heapBuf + 1, stackBuf + 1, (size_t)(i - 1) * sizeof(long));
  while (p != NULL && i <= total) {
    heapBuf[i++] = ptrToLong(p->ThisFunction);
    p = p->ParentProfiler;
  }
  *outLen = total;
  *heapOut = heapBuf;
  return heapBuf;
#endif /* TAU_PROFILEPHASE */
}


///////////////////////////////////////////////////////////////////////////////
// Preserved public helper: returns a newly heap-allocated comparison array.
///////////////////////////////////////////////////////////////////////////////
long * TauFormulateComparisonArray(Profiler * current)
{
  int depth = GetCallpathDepth();
  /* Create a long array with size depth+1. We need to put the depth
   * in it as the 0th index */
  long * ary = new long[depth+1];
  memset(ary, 0, (depth+1)*sizeof(long));

#ifdef TAU_PROFILEPHASE

  // if I'm in phase, go upto the profiler that has a phase. if you don't find
  // one then it is the top level profiler
  ary[0] = 2;    // phase profiles are always 2 deep
  ary[1] = ptrToLong(current->ThisFunction);
  current = current->ParentProfiler;
  while (current) {
    ary[2] = ptrToLong(current->ThisFunction);
    if (current->GetPhase()) break; // Found the parent phase!
    current = current->ParentProfiler;
  }

#else /* TAU_PROFILEPHASE */

  int i=1;
  // start writing to index 1, we fill in the depth after
  for(; current && depth; ++i) {
    ary[i] = ptrToLong(current->ThisFunction);
    current = current->ParentProfiler;
    --depth;
  }
  ary[0] = i - 1; // set the depth

#endif /* TAU_PROFILEPHASE */

  return ary;
}


///////////////////////////////////////////////////////////////////////////////
//
///////////////////////////////////////////////////////////////////////////////
string TauFormulateNameString(Profiler * current)
{
  ostringstream buff;
  Profiler *stackPath[CALLPATH_STACK_KEY_MAX];
  Profiler **path = stackPath;
  bool heapAllocated = false;
  int actualDepth = 0;

#ifdef TAU_PROFILEPHASE

  // Phase profiles are always 2 deep
  // Store reversed to avoid string copies
  actualDepth = 2;
  path[0] = current;
  path[1] = current;
  Profiler *it = current;  /* iterate */
  while (it != NULL) {
    if ( it != current && (it->GetPhase() || (it->ParentProfiler == (Profiler *) NULL))) {
      path[0] = it;
      break; /* come out of the loop, got phase name in */
    }
    it = it->ParentProfiler;
  }

#else /* TAU_PROFILEPHASE */

  int depth = GetCallpathDepth();
  for (Profiler *p = current; p != NULL && actualDepth < depth; p = p->ParentProfiler) {
    ++actualDepth;
  }
  if (actualDepth == 0) {
    return "";
  }
  if (actualDepth > CALLPATH_STACK_KEY_MAX) {
    path = (Profiler **)malloc((size_t)actualDepth * sizeof(Profiler *));
    if (path == NULL) {
      return "";
    }
    heapAllocated = true;
  }
  // Reverse the callpath to avoid string copies
  Profiler *p = current;
  for (int idx = actualDepth - 1; p != NULL && idx >= 0; --idx) {
    path[idx] = p;
    p = p->ParentProfiler;
  }

#endif /* TAU_PROFILEPHASE */

  // Now we construct the name string by appending to the buffer
  FunctionInfo * fi;
  for (int i = 0; i < actualDepth - 1; ++i) {
    fi = path[i]->ThisFunction;
    buff << fi->GetName();
    if (fi->GetType()[0] != '\0')
      buff << " " << fi->GetType();
    buff << " => ";
  }
  fi = path[actualDepth - 1]->ThisFunction;
  buff << fi->GetName();
  if (fi->GetType()[0] != '\0')
    buff << " " << fi->GetType();

  if (heapAllocated) {
    free((void *)path);
  }

  // Return a new string object.
  // A smart STL implementation will not allocate a new buffer.
  return buff.str();
}


///////////////////////////////////////////////////////////////////////////////
// Cold path for CallPathStart(): resolves the callpath via TheCallpathMap()
// under LockDB(), creating a shared FunctionInfo on first encounter, and
// populates the thread-local 2-way edge cache. Kept out-of-line so the fast
// hit path keeps a minimal stack frame and avoids cold code in I-cache.
///////////////////////////////////////////////////////////////////////////////
static TAU_CALLPATH_NOINLINE FunctionInfo *resolveCallpathSlow(
    Profiler *current,
    const FunctionInfo *parentKey,
    const FunctionInfo *childKey,
    CallpathThreadCache *cache,
    size_t setIdx,
    long *precomputedKey,
    int precomputedLen,
    long **precomputedHeap)
{
  TauInternalFunctionGuard protects_this_function;

  long stackKey[CALLPATH_STACK_KEY_MAX];
  long *localHeap = NULL;
  long *comparison = precomputedKey;
  int keyLen = precomputedLen;

  if (comparison == NULL) {
    int depth = GetCallpathDepth();
    comparison = formulateComparisonKey(current, stackKey, depth, &keyLen, &localHeap);
  }

  // Resolve singleton before acquiring LockDB().
  CallpathMap &pathMap = TheCallpathMap();
  FunctionInfo *resolved = NULL;

  RtsLayer::LockDB();
  CallpathMap::iterator it = pathMap.find(comparison);
  if (it == pathMap.end()) {
    string callpathname = TauFormulateNameString(current);
    string grname = string("TAU_CALLPATH|") +
                    RtsLayer::PrimaryGroup(current->ThisFunction->GetAllGroups());
    resolved = new FunctionInfo(callpathname, "",
                                current->ThisFunction->GetProfileGroup(),
                                grname.c_str(), true);
    // Transfer an existing heap key if available; otherwise copy only the
    // exact keyLen + 1 entries so map storage stays compact.
    long *ownedKey = NULL;
    if (localHeap != NULL) {
      ownedKey = localHeap;
      localHeap = NULL;
    } else if (precomputedHeap != NULL && *precomputedHeap != NULL) {
      ownedKey = *precomputedHeap;
      *precomputedHeap = NULL;
    } else {
      ownedKey = new long[keyLen + 1];
      memcpy(ownedKey, comparison, (size_t)(keyLen + 1) * sizeof(long));
    }
    pathMap[ownedKey] = resolved;
  } else {
    resolved = it->second;
  }
  RtsLayer::UnLockDB();

  if (localHeap != NULL) {
    delete[] localHeap;
  }

  if (cache != NULL && parentKey != NULL && childKey != NULL) {
    CallpathCacheSet &set = cache->sets[setIdx];
    unsigned int slot;
    if (set.way[0].result == NULL) {
      slot = 0;
    } else if (set.way[1].result == NULL) {
      slot = 1;
    } else {
      slot = set.nextVictim & 1U;
      set.nextVictim = slot ^ 1U;
    }
    set.way[slot].parent = parentKey;
    set.way[slot].child = childKey;
    set.way[slot].result = resolved;
  }

  return resolved;
}


#if !defined(TAU_WINDOWS) && !defined(_AIX)
///////////////////////////////////////////////////////////////////////////////
// Cold path when both TAU_CALLPATH and TAU_CALLSITE are enabled: formulates
// the comparison key on the stack (when possible), forwards it to
// CallSiteAddPath(), and still uses the thread-local edge cache to avoid
// LockDB() on steady-state calls.
///////////////////////////////////////////////////////////////////////////////
static TAU_CALLPATH_NOINLINE FunctionInfo *callPathLookupWithCallsite(
    Profiler *current,
    int tid,
    const FunctionInfo *parentKey,
    const FunctionInfo *childKey)
{
  long stackKey[CALLPATH_STACK_KEY_MAX];
  long *heapKey = NULL;
  int keyLen = 0;
  int depth = GetCallpathDepth();
  long *comparison = formulateComparisonKey(current, stackKey, depth, &keyLen, &heapKey);

  // *CWL* - Send the path key off to be registered with CallSite discovery
  //         for later processing.
  current->CallSiteAddPath(comparison, tid);

  FunctionInfo *resolved = NULL;
  CallpathThreadCache *cache = NULL;
  size_t setIdx = 0;

  if (parentKey != NULL && childKey != NULL) {
    cache = tl_callpath_cache;
    if (TAU_CALLPATH_UNLIKELY(cache == NULL)) {
      cache = initCallpathThreadCache();
    }
    if (cache != NULL) {
      setIdx = hashCallpathEdge(parentKey, childKey);
      const CallpathCacheSet &set = cache->sets[setIdx];
      if (set.way[0].parent == parentKey && set.way[0].child == childKey) {
        resolved = set.way[0].result;
      } else if (set.way[1].parent == parentKey && set.way[1].child == childKey) {
        resolved = set.way[1].result;
      }
    }
  }

  if (resolved == NULL) {
    resolved = resolveCallpathSlow(current, parentKey, childKey, cache, setIdx,
                                   comparison, keyLen, &heapKey);
  }

  if (heapKey != NULL) {
    TauInternalFunctionGuard protects_this_function;
    delete[] heapKey;
  }

  return resolved;
}
#endif /* !TAU_WINDOWS && !_AIX */


//////////////////////////////////////////////////////////////////////
//
//////////////////////////////////////////////////////////////////////
void Profiler::CallPathStart(int tid)
{
  // Start the callpath profiling
  if (ParentProfiler == NULL) {
    // There's no callpath function when parentprofiler is null
    CallPathFunction = 0;
    return;
  }

  // There is a callpath
  if (ParentProfiler->CallPathFunction) {
    ParentProfiler->CallPathFunction->IncrNumSubrs(tid);
  }

  DEBUGPROFMSG("Inside CallPath Start " << ThisFunction->GetName() << endl;);

  // For any fixed TAU_CALLPATH_DEPTH >= 2, the child callpath is uniquely
  // determined by the 2-pointer edge (parentKey, ThisFunction):
  //   - Non-phase mode: ParentProfiler->CallPathFunction identifies the
  //     parent's truncated callpath suffix of length min(parent_depth, D),
  //     which always contains the min(parent_depth, D - 1) frames required
  //     to construct the child's key. Directly under the root profiler
  //     (ParentProfiler->CallPathFunction == NULL && ParentProfiler->ParentProfiler == NULL),
  //     ParentProfiler->ThisFunction is disjoint from all callpath
  //     FunctionInfo* objects and uniquely keys [ThisFunction, root].
  //   - Phase mode: the key is always 2 frames [ThisFunction, phase_or_root].
  const FunctionInfo *parentKey = NULL;
  const FunctionInfo *childKey = ThisFunction;
#ifdef TAU_PROFILEPHASE
  {
    Profiler *p = ParentProfiler;
    while (p != NULL) {
      parentKey = p->ThisFunction;
      if (p->GetPhase()) break;
      p = p->ParentProfiler;
    }
  }
#else
  parentKey = ParentProfiler->CallPathFunction;
  if (parentKey == NULL && ParentProfiler->ParentProfiler == NULL) {
    parentKey = ParentProfiler->ThisFunction;
  }
#endif

  FunctionInfo *resolved = NULL;

#if !defined(TAU_WINDOWS) && !defined(_AIX)
  if (TAU_CALLPATH_UNLIKELY(TauEnv_get_callsite())) {
    resolved = callPathLookupWithCallsite(this, tid, parentKey, childKey);
  } else
#endif /* !TAU_WINDOWS && !_AIX */
  {
    CallpathThreadCache *cache = NULL;
    size_t setIdx = 0;

    if (parentKey != NULL && childKey != NULL) {
      cache = tl_callpath_cache;
      if (TAU_CALLPATH_UNLIKELY(cache == NULL)) {
        cache = initCallpathThreadCache();
      }
      if (cache != NULL) {
        setIdx = hashCallpathEdge(parentKey, childKey);
        const CallpathCacheSet &set = cache->sets[setIdx];
        if (set.way[0].parent == parentKey && set.way[0].child == childKey) {
          resolved = set.way[0].result;
        } else if (set.way[1].parent == parentKey && set.way[1].child == childKey) {
          resolved = set.way[1].result;
        }
      }
    }

    if (TAU_CALLPATH_UNLIKELY(resolved == NULL)) {
      resolved = resolveCallpathSlow(this, parentKey, childKey, cache, setIdx,
                                     NULL, 0, NULL);
    }
  }

  CallPathFunction = resolved;

  // Increment call count and check/set AlreadyOnStack in one metric lookup.
  AddInclCallPathFlag = !CallPathFunction->IncrCallsAndCheckStack(tid);
}

void Profiler::CallPathStop(double * TotalTime, int tid)
{
  if (ParentProfiler && CallPathFunction) {
    if (AddInclCallPathFlag) {    // The first time it came on call stack
      CallPathFunction->SetAlreadyOnStack(false, tid);    // while exiting
      // And its ok to add both excl and incl times
      CallPathFunction->AddInclTime(TotalTime, tid);
    }
    CallPathFunction->AddExclTime(TotalTime, tid);
    if (ParentProfiler->CallPathFunction) {
      // Decrease the parent's exclusive time by the child's total time
      ParentProfiler->CallPathFunction->ExcludeTime(TotalTime, tid);
    }
  }
}

/***************************************************************************
 * $RCSfile: TauCallPath.cpp,v $   $Author: amorris $
 * $Revision: 1.32 $   $Date: 2010/02/22 18:38:38 $
 * TAU_VERSION_ID: $Id: TauCallPath.cpp,v 1.32 2010/02/22 18:38:38 amorris Exp $ 
 ***************************************************************************/
