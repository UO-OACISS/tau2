/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/paracomp/tau    **
*****************************************************************************
**    Copyright 2004  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/***************************************************************************
**	File 		: TauMemory.cpp 				  **
**	Description 	: TAU Profiling Package				  **
**	Author		: Sameer Shende					  **
**	Contact		: sameer@cs.uoregon.edu sameer@acl.lanl.gov 	  **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau      **
***************************************************************************/


//////////////////////////////////////////////////////////////////////
// Include Files
//////////////////////////////////////////////////////////////////////

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <tau_types.h>
#include <Profile/Profiler.h>
#include <Profile/TauMemory.h>
#include <Profile/TauInit.h>
#include <tau_internal.h>
#if (defined(__APPLE_CC__) || defined(TAU_APPLE_XLC) || defined(TAU_APPLE_PGI))
#include <malloc/malloc.h>
#elif defined(TAU_FREEBSD)
#include <stdlib.h>
#else
#include <malloc.h>
#endif
#include <errno.h>
#ifdef __PIN__
void *pvalloc(size_t size) {
   return malloc(size);
}
#endif /* __PIN__ */

#ifdef TAU_AIX
#define HAVE_POSIX_MEMALIGN 1
#undef HAVE_MEMALIGN
#undef HAVE_PVALLOC
#endif /* TAU_AIX */
#ifdef TAU_DOT_H_LESS_HEADERS
#include <iostream>
#include <map>
#include <deque>
#include <utility>
#include <vector>
#else /* TAU_DOT_H_LESS_HEADERS */
#include <iostream.h>
#include <map.h>
#include <deque.h>
#include <utility>
#include <vector>
#endif /* TAU_DOT_H_LESS_HEADERS */

#ifdef TAU_BGP
#include <kernel_interface.h>
#endif

#if defined(TAU_WINDOWS)
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <sys/time.h>
#include <sys/resource.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#endif
#include <stdint.h>

#if !defined(TAU_CATAMOUNT) && (defined(__QK_USER__) || defined(__LIBCATAMOUNT__ ))
#define TAU_CATAMOUNT
#endif /* __QK_USER__ || __LIBCATAMOUNT__ */
#ifdef TAU_CATAMOUNT
#include <catamount/catmalloc.h>
#endif /* TAU_CATAMOUNT */

#ifdef TAU_BEACON
#include <Profile/TauBeacon.h>
#endif /* TAU_BEACON */

using namespace std;
using namespace tau;

// MAP_ANON is a synonym for MAP_ANONYMOUS
#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define  MAP_ANONYMOUS MAP_ANON
#endif

#include <Profile/TauPin.h>

bool wrapper_registered = false;
wrapper_enable_handle_t wrapper_enable_handle = NULL;
wrapper_disable_handle_t wrapper_disable_handle = NULL;
wrapper_suppress_push_handle_t wrapper_suppress_push_handle = NULL;
wrapper_suppress_pop_handle_t wrapper_suppress_pop_handle = NULL;
/* Records a Tau_memory_wrapper_enable() call that arrived before the wrapper
 * library registered its handles (e.g., before dl_auditor released dynamic
 * wrapper initialization) so registration can arm the main thread immediately. */
static std::atomic<bool> wrapper_enable_pending{false};
extern "C" {
/* One-way latch: set to 1 the first time Tau_memory_wrapper_register() is called.
 * Avoids slower function call. */
int tau_memory_wrapper_active = 0;
/* One-way latch: set to 1 the first time TAU_MEMDBG creates a guarded mmap allocation. */
int tau_memory_has_guarded_allocs = 0;
}

extern "C" int Tau_trigger_memory_rss_hwm(bool use_context, const char * prefix = nullptr);

// Returns true if the given allocation size should be protected
static inline bool AllocationShouldBeProtected(size_t size)
{
  return (TauEnv_get_memdbg() && !(
      (TauEnv_get_memdbg_overhead() && (TauEnv_get_memdbg_overhead_value() < TauAllocation::BytesOverhead())) ||
      (TauEnv_get_memdbg_alloc_min() && (size < TauEnv_get_memdbg_alloc_min_value())) ||
      (TauEnv_get_memdbg_alloc_max() && (size > TauEnv_get_memdbg_alloc_max_value()))));
}

static inline void BuildTimerName(char * buff, char const * funcname, char const * filename, int lineno)
{
  if ((lineno == TAU_MEMORY_UNKNOWN_LINE) &&
      !(strncmp(filename, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_FILE_STRLEN)))
  {
    sprintf(buff, "%s", funcname);
  } else {
    sprintf(buff, "%s [{%s} {%d,1}-{%d,1}]", funcname, filename, lineno, lineno);
  }
}

// Declare static member vars
std::mutex TauAllocation::mtx;
std::mutex TauAllocation::event_mtx;
std::mutex TauAllocation::leak_mtx;

// Tracks the thread currently holding TauAllocation::mtx so disabled-wrapper
// guarded-allocation checks can skip re-entering mtx when std::map frees or
// allocates internal tree nodes while the lock is held.
static std::atomic<uintptr_t> tau_alloc_mtx_owner{0};

static inline uintptr_t tau_memory_self_id()
{
#if defined(TAU_WINDOWS)
  uintptr_t id = (uintptr_t)GetCurrentThreadId();
#else
  uintptr_t id = (uintptr_t)pthread_self();
#endif
  return id ? id : (uintptr_t)1;
}

struct TauAllocMapLock {
  std::mutex & m;
  explicit TauAllocMapLock(std::mutex & mtx_ref) : m(mtx_ref) {
    m.lock();
    tau_alloc_mtx_owner.store(tau_memory_self_id(), std::memory_order_release);
  }
  ~TauAllocMapLock() {
    tau_alloc_mtx_owner.store(0, std::memory_order_release);
    m.unlock();
  }
  TauAllocMapLock(const TauAllocMapLock&) = delete;
  TauAllocMapLock& operator=(const TauAllocMapLock&) = delete;
};

// RAII guard: pushes a nested memory-wrapper suppression level for the
// duration of TAU-internal map/allocator operations so std::map node
// allocations/deallocations bypass the wrapper and cannot re-enter
// TauAllocation::mtx.
struct TauMemoryWrapperLocalDisable {
  TauMemoryWrapperLocalDisable()  { Tau_memory_wrapper_push_suppress(); }
  ~TauMemoryWrapperLocalDisable() { Tau_memory_wrapper_pop_suppress(); }
  TauMemoryWrapperLocalDisable(const TauMemoryWrapperLocalDisable&) = delete;
  TauMemoryWrapperLocalDisable& operator=(const TauMemoryWrapperLocalDisable&) = delete;
};

//////////////////////////////////////////////////////////////////////
// Triggers leak detection
//////////////////////////////////////////////////////////////////////
void TauAllocation::DetectLeaks(void)
{
  // Guard internal container and event allocations from re-entering the memory
  // wrapper even when DetectLeaks() is called directly.
  TauInternalFunctionGuard protects_this_function;

  // Resolve the lazy-init singleton before acquiring mtx so its constructor
  // (which calls Tau_init_initializeTAU()) never executes while holding mtx.
  allocation_map_t const & alloc_map = AllocationMap();

  // Snapshot live, not-yet-reported allocations under mtx and release mtx
  // before constructing or triggering TauUserEvents (which acquire LockDB()).
  // Holding mtx across LockDB() can AB-BA deadlock with another thread that
  // holds LockDB() and enters FreeIfGuarded()/ReallocIfGuarded() under TAU_MEMDBG.
  std::vector<std::pair<TauUserEvent *, size_t>> leaks;
  bool had_reported_leaks = false;
  {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    for (allocation_map_t::const_iterator it = alloc_map.begin(); it != alloc_map.end(); ++it) {
      TauAllocation * alloc = it->second;
      // Entries retained for TAU_MEMDBG_PROTECT_FREE have allocated == false;
      // entries already emitted on an earlier teardown pass have leak_reported == true.
      if (!alloc->IsAllocated()) continue;
      if (alloc->leak_reported) {
        had_reported_leaks = true;
        continue;
      }
      TauUserEvent * event = alloc->alloc_event;
      if (event == nullptr) continue;

      alloc->leak_reported = true;
      leaks.push_back(std::make_pair(event, alloc->user_size));
    }
  }

  if (leaks.empty()) {
    if (!had_reported_leaks) {
      TAU_VERBOSE("TAU: No memory leaks detected\n");
    }
    return;
  }

  // Heap ownership is process-wide across threads, so report leaks on thread 0
  // (which is always present in profile, merged, and snapshot teardown dumps).
  std::lock_guard<std::mutex> leak_lck(leak_mtx);
  TauMemoryWrapperLocalDisable wd;
  leak_event_map_t & leak_map = __leak_event_map();
  TAU_VERBOSE("TAU: There are %zu memory leaks\n", leaks.size());

  for (size_t i = 0; i < leaks.size(); ++i) {
    TauUserEvent * event = leaks[i].first;
    size_t size = leaks[i].second;

    TauUserEvent * leak_event = nullptr;
    leak_event_map_t::iterator jt = leak_map.find(event);
    if (jt == leak_map.end()) {
      std::string tmp("MEMORY LEAK! " + event->GetName());
      leak_event = new TauUserEvent(tmp.c_str());
      leak_map[event] = leak_event;
    } else {
      leak_event = jt->second;
    }
    leak_event->TriggerEvent(size, 0);
  }
}

//////////////////////////////////////////////////////////////////////
// Read/write allocation map
//////////////////////////////////////////////////////////////////////
TauAllocation::allocation_map_t & TauAllocation::__allocation_map()
{
  static allocation_map_t alloc_map;
  return alloc_map;
}

//////////////////////////////////////////////////////////////////////
// Read/write leak event map
// Immortal heap-allocated map: avoids registering a __cxa_atexit
// destructor during wrapped allocations (which can deadlock on glibc's
// __exit_funcs_lock) and avoids exit-time static construction hazards.
//////////////////////////////////////////////////////////////////////
TauAllocation::leak_event_map_t & TauAllocation::__leak_event_map()
{
  static leak_event_map_t * leak_event_map = new leak_event_map_t();
  return *leak_event_map;
}

/* Immortal lookup caches for per-location memory events: raw pointers have
 * trivial destructors so first use never invokes __cxa_atexit during a
 * wrapped allocation (and never races static destruction at exit). */
static TauAllocation::event_map_t & AllocEventMap()
{
  static TauAllocation::event_map_t * m = new TauAllocation::event_map_t();
  return *m;
}

static TauAllocation::event_map_t & DeallocEventMap()
{
  static TauAllocation::event_map_t * m = new TauAllocation::event_map_t();
  return *m;
}

static TauAllocation::event_map_t & ErrorEventMap()
{
  static TauAllocation::event_map_t * m = new TauAllocation::event_map_t();
  return *m;
}

void TauAllocation::InitEventMaps()
{
  (void)AllocEventMap().size();
  (void)DeallocEventMap().size();
  (void)ErrorEventMap().size();
  (void)__leak_event_map().size();
}

//////////////////////////////////////////////////////////////////////
// Total bytes allocated
//////////////////////////////////////////////////////////////////////
std::atomic<size_t> & TauAllocation::__bytes_allocated()
{
  static std::atomic<size_t> bytes{0};
  return bytes;
}

//////////////////////////////////////////////////////////////////////
// Total bytes deallocated
//////////////////////////////////////////////////////////////////////
std::atomic<size_t> & TauAllocation::__bytes_deallocated()
{
  static std::atomic<size_t> bytes{0};
  return bytes;
}

//////////////////////////////////////////////////////////////////////
// Bytes of memory protection overhead
//////////////////////////////////////////////////////////////////////
std::atomic<size_t> & TauAllocation::__bytes_overhead()
{
  static std::atomic<size_t> bytes{0};
  return bytes;
}

//////////////////////////////////////////////////////////////////////
// Search for an allocation record by base address
//////////////////////////////////////////////////////////////////////
TauAllocation * TauAllocation::Find(allocation_map_t::key_type const & key)
{
  TauAllocation * found = NULL;
  if (key) {
    TauAllocMapLock lck(mtx);
    allocation_map_t const & alloc_map = AllocationMap();
    allocation_map_t::const_iterator it = alloc_map.find(key);
    if (it != alloc_map.end()) {
      found = it->second;
    }
  }
  return found;
}

//////////////////////////////////////////////////////////////////////
// Atomically remove and return an allocation record by base address.
// Transfers exclusive ownership to the caller so no concurrent free or
// realloc can access or delete the same TauAllocation record.
//////////////////////////////////////////////////////////////////////
TauAllocation * TauAllocation::Extract(allocation_map_t::key_type const & key)
{
  TauAllocation * found = NULL;
  if (key) {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find(key);
    if (it != alloc_map.end()) {
      found = it->second;
      alloc_map.erase(it);
    }
  }
  return found;
}

//////////////////////////////////////////////////////////////////////
// Insert or replace this record in __allocation_map() under mtx,
// deleting any stale record that previously occupied the same address.
//////////////////////////////////////////////////////////////////////
void TauAllocation::PublishToMap()
{
  TauAllocation * stale = NULL;
  {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find(user_addr);
    if (it != alloc_map.end()) {
      if (it->second != this) {
        stale = it->second;
        it->second = this;
      }
    } else {
      alloc_map[user_addr] = this;
    }
  }
  delete stale;
}

//////////////////////////////////////////////////////////////////////
// Complete deallocation bookkeeping and delete an already-extracted
// tracked TauAllocation record.
//////////////////////////////////////////////////////////////////////
void TauAllocation::FinishExtractedDeallocation(char const * filename, int lineno)
{
  tracked = true;
  allocated = false;
  size_t const sz = user_size;
  __bytes_deallocated().fetch_add(sz, std::memory_order_relaxed);
  TriggerDeallocationEvent(sz, filename, lineno);
  TriggerHeapMemoryUsageEvent();
  delete this;
}

//////////////////////////////////////////////////////////////////////
// Thread-safe deallocation for Tau_free(): atomically extracts tracked
// records from __allocation_map() BEFORE calling system free(ptr) so
// glibc cannot hand ptr to another thread while the old record is still
// visible in the map.
//////////////////////////////////////////////////////////////////////
void TauAllocation::FreePointer(void * ptr, char const * filename, int lineno)
{
  TauAllocation * alloc = NULL;
  bool is_tracked = false;
  bool already_deallocated = false;
  bool protect_free = TauEnv_get_memdbg_protect_free();

  {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find((addr_t)ptr);
    if (it != alloc_map.end()) {
      alloc = it->second;
      is_tracked = alloc->IsTracked();
      if (is_tracked) {
        alloc_map.erase(it);
      } else if (!protect_free) {
        alloc_map.erase(it);
      } else if (!alloc->allocated) {
        already_deallocated = true;
      }
    }
  }

  if (!alloc) {
    TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
    free(ptr);
    return;
  }

  if (is_tracked) {
    free(ptr);
    alloc->FinishExtractedDeallocation(filename, lineno);
  } else if (already_deallocated) {
    alloc->TriggerErrorEvent("Deallocation of unallocated memory", filename, lineno);
  } else {
    alloc->Deallocate(filename, lineno);
  }
}

//////////////////////////////////////////////////////////////////////
// Single-pass lookup + extraction + deallocation for free_wrapper().
// Caller must already hold TauInternalFunctionGuard (wrapper disabled).
// Returns 1 if ptr was tracked/guarded by TAU and handled, 0 otherwise.
//////////////////////////////////////////////////////////////////////
int TauAllocation::FreePointerIfTracked(void * ptr, void (*free_fn)(void *),
    void ** active_free_check, char const * filename, int lineno)
{
  // Reject same-thread re-entry while this thread already holds mtx so an
  // internal std::map node deallocation can never self-deadlock on mtx.
  uintptr_t const owner = tau_alloc_mtx_owner.load(std::memory_order_acquire);
  if (owner != 0 && owner == tau_memory_self_id()) {
    return 0;
  }

  TauAllocation * alloc = NULL;
  bool is_tracked = false;
  bool already_deallocated = false;
  bool const protect_free = TauEnv_get_memdbg_protect_free();

  {
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find((addr_t)ptr);
    if (it != alloc_map.end()) {
      alloc = it->second;
      is_tracked = alloc->IsTracked();
      if (is_tracked || !protect_free) {
        alloc_map.erase(it);
      } else if (!alloc->allocated) {
        already_deallocated = true;
      }
    }
  }

  if (!alloc) {
    return 0;
  }

  /* Clear re-entrant _dl_update_slotinfo guard before returning ptr to glibc
   * so any subsequent internal allocation reusing ptr is freed normally. */
  if (active_free_check) {
    *active_free_check = NULL;
  }

  if (TauEnv_get_show_memory_functions()) {
    char name[1024];
    BuildTimerName(name, "void free(void*) C", filename, lineno);
    TAU_PROFILE_TIMER(t, name, "", TAU_USER);
    TAU_PROFILE_START(t);
    if (is_tracked) {
      if (free_fn) {
        free_fn(ptr);
      } else {
        free(ptr);
      }
      alloc->FinishExtractedDeallocation(filename, lineno);
    } else if (already_deallocated) {
      alloc->TriggerErrorEvent("Deallocation of unallocated memory", filename, lineno);
    } else {
      alloc->Deallocate(filename, lineno);
    }
    TAU_PROFILE_STOP(t);
  } else {
    if (is_tracked) {
      if (free_fn) {
        free_fn(ptr);
      } else {
        free(ptr);
      }
      alloc->FinishExtractedDeallocation(filename, lineno);
    } else if (already_deallocated) {
      alloc->TriggerErrorEvent("Deallocation of unallocated memory", filename, lineno);
    } else {
      alloc->Deallocate(filename, lineno);
    }
  }
  return 1;
}

//////////////////////////////////////////////////////////////////////
// Thread-safe tracked realloc/reallocf: extracts any existing record
// for ptr BEFORE calling system realloc() so address reuse by another
// thread after a moving realloc cannot collide with or UAF the old
// TauAllocation record.
//////////////////////////////////////////////////////////////////////
void * TauAllocation::ReallocTracked(void * ptr, size_t size, bool free_on_fail,
    char const * filename, int lineno)
{
  TauAllocation * oldAlloc = ptr ? Extract(ptr) : NULL;

  /* If the original allocation was a guarded memdbg mmap allocation whose new
   * size no longer qualifies for protection, migrate it to system memory rather
   * than passing an mmap'd address to system realloc(). */
  if (oldAlloc && !oldAlloc->IsTracked()) {
    void * newPtr = NULL;
    if (size > 0) {
      newPtr = malloc(size);
      if (newPtr) {
        size_t copy_size = (size > oldAlloc->user_size) ? oldAlloc->user_size : size;
        memcpy(newPtr, (void *)oldAlloc->user_addr, copy_size);
        oldAlloc->Deallocate(filename, lineno);
        Tau_track_memory_allocation(newPtr, size, filename, lineno);
      } else if (free_on_fail) {
        oldAlloc->Deallocate(filename, lineno);
      } else {
        oldAlloc->PublishToMap();
      }
    } else {
      oldAlloc->Deallocate(filename, lineno);
    }
    return newPtr;
  }

#ifdef HAVE_REALLOCF
  void * newPtr = free_on_fail ? reallocf(ptr, size) : realloc(ptr, size);
#else
  void * newPtr = realloc(ptr, size);
#endif
  FinishTrackedReallocation(oldAlloc, newPtr, ptr, size, free_on_fail, filename, lineno);
  return newPtr;
}

//////////////////////////////////////////////////////////////////////
// Complete bookkeeping for a tracked reallocation given an extracted
// oldAlloc (may be NULL) and the result of system realloc/reallocf.
//////////////////////////////////////////////////////////////////////
void TauAllocation::FinishTrackedReallocation(TauAllocation * oldAlloc, void * newPtr,
    void * ptr, size_t size, bool free_on_fail, char const * filename, int lineno)
{
  if (!newPtr) {
    if (oldAlloc) {
      if (size == 0 || free_on_fail) {
        oldAlloc->FinishExtractedDeallocation(filename, lineno);
      } else {
        // System realloc failed with size > 0; original ptr remains valid.
        oldAlloc->PublishToMap();
      }
    }
    return;
  }

  if (oldAlloc && (addr_t)newPtr == oldAlloc->user_addr) {
    // In-place resize: ptr was not freed and no other thread could reuse it.
    size_t const old_size = oldAlloc->user_size;
    oldAlloc->tracked = true;
    oldAlloc->allocated = true;
    if (old_size != size) {
      if (old_size > size) {
        __bytes_deallocated().fetch_add(old_size - size, std::memory_order_relaxed);
        oldAlloc->TriggerDeallocationEvent(old_size - size, filename, lineno);
      } else {
        __bytes_allocated().fetch_add(size - old_size, std::memory_order_relaxed);
        oldAlloc->TriggerAllocationEvent(size - old_size, filename, lineno);
      }
      oldAlloc->user_size = size;
      oldAlloc->alloc_size = size;
    }
    oldAlloc->PublishToMap();
    TriggerHeapMemoryUsageEvent();
    return;
  }

  // Moving realloc (or fresh allocation when ptr == NULL).
  if (oldAlloc) {
    size_t const old_size = oldAlloc->user_size;
    __bytes_deallocated().fetch_add(old_size, std::memory_order_relaxed);
    oldAlloc->TriggerDeallocationEvent(old_size, filename, lineno);
    delete oldAlloc;
  }

  if (size > 0) {
    Tau_track_memory_allocation(newPtr, size, filename, lineno);
  } else {
    TriggerHeapMemoryUsageEvent();
  }
}

//////////////////////////////////////////////////////////////////////
// Find the allocation record that contains the given address
//////////////////////////////////////////////////////////////////////
TauAllocation * TauAllocation::FindContaining(void * ptr)
{
  TauAllocation * found = NULL;
  if (ptr) {
    TauAllocMapLock lck(mtx);
    allocation_map_t const & allocMap = AllocationMap();
    allocation_map_t::const_iterator it;
    for(it = allocMap.begin(); it != allocMap.end(); it++) {
      TauAllocation * const alloc = it->second;
      if (alloc->Contains(ptr)) {
        found = alloc;
        break;
      }
    }
  }
  return found;
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void * TauAllocation::Allocate(size_t size, size_t align, size_t min_align,
    const char * filename, int lineno)
{
#ifndef PAGE_SIZE
  size_t const PAGE_SIZE = Tau_page_size();
#endif
  bool const protect_above = TauEnv_get_memdbg_protect_above();
  bool const protect_below = TauEnv_get_memdbg_protect_below();
  bool const fill_gap = TauEnv_get_memdbg_fill_gap();

  // Fail or not, this is a TAU allocation not a tracked system allocation
  tracked = false;

  // Check size
  if (!size && !TauEnv_get_memdbg_zero_malloc()) {
    TriggerErrorEvent("Allocation of zero bytes", filename, lineno);
    return NULL;
  }

  // Check alignment
  if(!align) {
    align = TauEnv_get_memdbg_alignment();
    if (size < align) {
      // Align to the next lower power of two
      align = size;
      while (align & (align-1)) {
        align &= align-1;
      }
    }
    if (!align) {
      align = 1;
    }
  }

  // Alignment must be a power of two
  if ((int)align != ((int)align & -(int)align)) {
    TriggerErrorEvent("Alignment is not a power of two", filename, lineno);
    return NULL;
  }

  // Alignment must be a multiple of the minimum alignment (a power of two)
  if (min_align && ((align < min_align) || (align & (min_align-1)))) {
    char s[256];
    snprintf(s, sizeof(s),  "Alignment is not a multiple of %ld", min_align);
    TriggerErrorEvent(s, filename, lineno);
    return NULL;
  }

  // Round up to the next page boundary
  alloc_size = ((size + PAGE_SIZE-1) & ~(PAGE_SIZE-1));
  // Include space for protection pages
  if (protect_above)
    alloc_size += PAGE_SIZE;
  if (protect_below)
    alloc_size += PAGE_SIZE;
  if (align > PAGE_SIZE)
    alloc_size += align - PAGE_SIZE;
  // Zero-byte allocations with TAU_MEMDBG_ZERO_MALLOC=1 and no guard pages
  // (e.g. TAU_MEMDBG_PROTECT_FREE alone) still require at least one mapped page.
  if (alloc_size == 0)
    alloc_size = PAGE_SIZE;

#if defined(TAU_WINDOWS)

  alloc_addr = (addr_t)VirtualAlloc(NULL, (DWORD)alloc_size, (DWORD)MEM_COMMIT, (DWORD)PAGE_READWRITE);
  if (!alloc_addr) {
    TAU_VERBOSE("TAU: ERROR - VirtualAlloc(%ld) failed\n", alloc_size);
    return NULL;
  }

#else

  static addr_t suggest_start = NULL;

#if defined(MAP_ANONYMOUS)
  alloc_addr = (addr_t)mmap((void*)suggest_start, alloc_size, PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
#else
  static int fd = -1;
  if (fd == -1) {
    if ((fd = open("/dev/zero", O_RDWR)) < 0) {
      TAU_VERBOSE("TAU: ERROR - open() on /dev/zero failed\n");
      return NULL;
    }
  }
  alloc_addr = (addr_t)mmap((void*)suggest_start, alloc_size, PROT_NONE, MAP_PRIVATE, fd, 0);
#endif

  if (alloc_addr == MAP_FAILED) {
    char * errstr = strerror(errno);
    TAU_VERBOSE("TAU: ERROR - mmap(%ld) failed: %s\n", alloc_size, errstr);
    return NULL;
  }

  // Suggest the next allocation begin after this one
  suggest_start = alloc_addr + alloc_size;

#endif

  if (protect_below) {
    // Address range with requested alignment and adjacent to guard page
    user_addr = (addr_t)(((size_t)alloc_addr + PAGE_SIZE + align-1) & ~(align-1));
    user_size = size;
    // Lower guard page address and size
    lguard_addr = alloc_addr;
    lguard_size = (size_t)(user_addr - alloc_addr) & ~(PAGE_SIZE-1);
    // Front gap address and size
    lgap_addr = (addr_t)((size_t)user_addr & ~(PAGE_SIZE-1));
    lgap_size = (size_t)(user_addr - lgap_addr);

    if (protect_above) {
      // Upper guard page address and size
      uguard_addr = (addr_t)((size_t)(user_addr + user_size + PAGE_SIZE-1) & ~(PAGE_SIZE-1));
      uguard_size = (size_t)(alloc_addr + alloc_size - uguard_addr);
      // Back gap address and size
      ugap_addr = user_addr + user_size;
      ugap_size = (size_t)(uguard_addr - ugap_addr);

      // Permit access to all except the upper and lower guard pages
      Unprotect(lgap_addr, (size_t)(uguard_addr - lgap_addr));
      // Deny access to the lower guard page
      Protect(lguard_addr, lguard_size);
      // Deny access to the upper guard page
      Protect(uguard_addr, uguard_size);
    } else {
      // Upper guard page address and size
      uguard_addr = NULL;
      uguard_size = 0;
      // Back gap address and size
      ugap_addr = user_addr + user_size;
      ugap_size = (size_t)(alloc_addr + alloc_size - ugap_addr);

      // Permit access to all except the lower guard page
      Unprotect(lgap_addr, (size_t)(alloc_addr + alloc_size - lgap_addr));
      // Deny access to the lower guard page
      Protect(lguard_addr, lguard_size);
    }
  } else if (protect_above) {
    // Address range with requested alignment and adjacent to guard page
    user_addr = (addr_t)(((size_t)alloc_addr + alloc_size - PAGE_SIZE - size) & ~(align-1));
    user_size = size;
    // Lower guard page address and size
    lguard_addr = NULL;
    lguard_size = 0;
    // Upper guard page address and size
    uguard_addr = (addr_t)((size_t)(user_addr + user_size + PAGE_SIZE-1) & ~(PAGE_SIZE-1));
    uguard_size = (size_t)(alloc_addr + alloc_size - uguard_addr);
    // Front gap address and size
    lgap_addr = alloc_addr;
    lgap_size = (size_t)(user_addr - alloc_addr);
    // Back gap address and size
    ugap_addr = user_addr + user_size;
    ugap_size = (size_t)(uguard_addr - ugap_addr);

    // Permit access to all except the upper guard page
    Unprotect(alloc_addr, (size_t)(uguard_addr - alloc_addr));
    // Deny access to the upper guard page
    Protect(uguard_addr, uguard_size);
  } else {
    // No guard pages (e.g. TAU_MEMDBG_PROTECT_FREE alone): align within the
    // mapped region and permit read/write access until Deallocate() protects it.
    user_addr = (addr_t)(((size_t)alloc_addr + align - 1) & ~(align - 1));
    user_size = size;
    lguard_addr = NULL;
    lguard_size = 0;
    uguard_addr = NULL;
    uguard_size = 0;
    lgap_addr = alloc_addr;
    lgap_size = (size_t)(user_addr - alloc_addr);
    ugap_addr = user_addr + user_size;
    ugap_size = (size_t)(alloc_addr + alloc_size - ugap_addr);

    Unprotect(alloc_addr, alloc_size);
  }

  if (fill_gap) {
    unsigned char const fill_pattern = TauEnv_get_memdbg_fill_gap_value();
    if(lgap_size) memset(lgap_addr, fill_pattern, lgap_size);
    if(ugap_size) memset(ugap_addr, fill_pattern, ugap_size);
  }

  allocated = true;
  leak_reported = false;
  /* Populate alloc_event before publishing this record into __allocation_map()
   * so no concurrent thread can delete this object while alloc_event is written. */
  TriggerAllocationEvent(user_size, filename, lineno);

  __bytes_allocated().fetch_add(user_size, std::memory_order_relaxed);
  __bytes_overhead().fetch_add(alloc_size - user_size, std::memory_order_relaxed);
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(&tau_memory_has_guarded_allocs, 1, __ATOMIC_RELEASE);
#else
  tau_memory_has_guarded_allocs = 1;
#endif
  PublishToMap();

  TriggerMemDbgOverheadEvent();
  TriggerHeapMemoryUsageEvent();

//  printf("%s:%d :: alloc=(%p, %ld), user=(%p, %ld), "
//      "lguard=(%p, %ld), uguard=(%p, %ld), lgap=(%p, %ld), ugap=(%p, %ld)\n",
//      filename, lineno, alloc_addr, alloc_size, user_addr, user_size,
//      lguard_addr, lguard_size, uguard_addr, uguard_size,
//      lgap_addr, lgap_size, ugap_addr, ugap_size);
//  fflush(stdout);

  // All done with bookkeeping, get back to the user
  return user_addr;
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::ReleaseGuardedMemory(bool protect_free)
{
  if (!protect_free) {
#if defined(TAU_WINDOWS)

    addr_t tmp_addr = alloc_addr;
    size_t tmp_size = alloc_size;
    SIZE_T retQuery;
    MEMORY_BASIC_INFORMATION MemInfo;
    BOOL ret;

    // release physical memory committed to virtual address space
    while (tmp_size > 0) {
      retQuery = VirtualQuery((void*)tmp_addr, &MemInfo, sizeof(MemInfo));

      if (retQuery < sizeof(MemInfo)) {
        TAU_VERBOSE("TAU: ERROR - VirtualQuery() failed\n");
      }

      if (MemInfo.State == MEM_COMMIT) {
        ret = VirtualFree((LPVOID)MemInfo.BaseAddress, (DWORD)MemInfo.RegionSize, (DWORD) MEM_DECOMMIT);
        if (!ret) {
          TAU_VERBOSE("TAU: ERROR - VirtualFree(%p,%ld,MEM_DECOMMIT) failed\n", tmp_addr, tmp_size);
        }
      }

      tmp_addr += MemInfo.RegionSize;
      tmp_size -= MemInfo.RegionSize;
    }

    // release virtual address space
    ret = VirtualFree((LPVOID)alloc_addr, (DWORD)0, (DWORD)MEM_RELEASE);
    if (!ret) {
      TAU_VERBOSE("TAU: ERROR - VirtualFree(%p, %ld, MEM_RELEASE) failed\n", alloc_addr, alloc_size);
    }
#else
    if (munmap(alloc_addr, alloc_size) < 0) {
      char * errstr = strerror(errno);
      TAU_VERBOSE("TAU: ERROR - munmap(%p, %ld) failed: %s\n", alloc_addr, alloc_size, errstr);
    }
#endif
  } else {
    // TAU_MEMDBG_PROTECT_FREE is set, so don't deallocate just protect
    Protect(alloc_addr, alloc_size);
  }

  __bytes_deallocated().fetch_add(user_size, std::memory_order_relaxed);
  if (protect_free) {
    __bytes_overhead().fetch_add(user_size, std::memory_order_relaxed);
  } else {
    __bytes_overhead().fetch_sub(alloc_size - user_size, std::memory_order_relaxed);
  }
}

//////////////////////////////////////////////////////////////////////
// Safe guarded-allocation deallocation for threads whose memory wrapper
// is disabled (e.g. non-TAU runtime helper threads or TAU-internal paths).
// Must not access dynamic ELF TLS, RtsLayer::myThread(), or emit TAU events.
//////////////////////////////////////////////////////////////////////
int TauAllocation::FreeIfGuarded(void * ptr)
{
  if (!ptr || !tau_memory_has_guarded_allocs) {
    return 0;
  }
  if (tau_alloc_mtx_owner.load(std::memory_order_acquire) == tau_memory_self_id()) {
    return 0;
  }

  bool const protect_free = TauEnv_get_memdbg_protect_free();
  TauAllocation * alloc = NULL;
  bool already_deallocated = false;

  {
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find((addr_t)ptr);
    if (it == alloc_map.end() || it->second->IsTracked()) {
      return 0;
    }
    alloc = it->second;
    if (!alloc->allocated) {
      already_deallocated = true;
    } else {
      alloc->allocated = false;
      if (!protect_free) {
        alloc_map.erase(it);
      }
    }
  }

  if (already_deallocated) {
    return 1;
  }

  alloc->ReleaseGuardedMemory(protect_free);
  if (!protect_free) {
    delete alloc;
  }
  return 1;
}

//////////////////////////////////////////////////////////////////////
// Safe guarded-allocation migration for realloc() on threads whose memory
// wrapper is disabled. Migrates guarded mmap memory to system heap rather
// than passing an mmap pointer to system realloc().
//////////////////////////////////////////////////////////////////////
int TauAllocation::ReallocIfGuarded(void * ptr, size_t size, void ** out_ptr)
{
  if (!ptr || !tau_memory_has_guarded_allocs) {
    return 0;
  }
  if (tau_alloc_mtx_owner.load(std::memory_order_acquire) == tau_memory_self_id()) {
    return 0;
  }

  if (size == 0) {
    if (FreeIfGuarded(ptr)) {
      *out_ptr = NULL;
      return 1;
    }
    return 0;
  }

  bool const protect_free = TauEnv_get_memdbg_protect_free();
  TauAllocation * alloc = NULL;
  size_t old_size = 0;

  {
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find((addr_t)ptr);
    if (it == alloc_map.end() || it->second->IsTracked()) {
      return 0;
    }
    alloc = it->second;
    if (!alloc->allocated) {
      *out_ptr = NULL;
      return 1;
    }
    old_size = alloc->user_size;
  }

  /* Wrapper is disabled on this thread, so malloc() resolves to system malloc. */
  void * new_ptr = malloc(size);
  if (!new_ptr) {
    *out_ptr = NULL;
    return 1;
  }

  size_t const copy_size = (size > old_size) ? old_size : size;
  memcpy(new_ptr, ptr, copy_size);

  bool release_old = false;
  {
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find((addr_t)ptr);
    if (it != alloc_map.end() && it->second == alloc && alloc->allocated) {
      alloc->allocated = false;
      if (!protect_free) {
        alloc_map.erase(it);
      }
      release_old = true;
    }
  }

  if (release_old) {
    alloc->ReleaseGuardedMemory(protect_free);
    if (!protect_free) {
      delete alloc;
    }
  }

  *out_ptr = new_ptr;
  return 1;
}

//////////////////////////////////////////////////////////////////////
// Returns the exact usable byte size for a guarded mmap allocation so
// malloc_usable_size() does not read a nonexistent glibc chunk header.
//////////////////////////////////////////////////////////////////////
int TauAllocation::UsableSizeIfGuarded(void * ptr, size_t * out_size)
{
  if (!ptr || !tau_memory_has_guarded_allocs) {
    return 0;
  }
  if (tau_alloc_mtx_owner.load(std::memory_order_acquire) == tau_memory_self_id()) {
    return 0;
  }

  TauAllocMapLock lck(mtx);
  allocation_map_t const & alloc_map = AllocationMap();
  allocation_map_t::const_iterator it = alloc_map.find((addr_t)ptr);
  if (it == alloc_map.end() || it->second->IsTracked()) {
    return 0;
  }
  *out_size = it->second->user_size;
  return 1;
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::Deallocate(const char * filename, int lineno)
{
  bool const protect_free = TauEnv_get_memdbg_protect_free();
  bool already_deallocated = false;
  size_t sz = 0;

  // Atomically check and clear allocated (and remove from __allocation_map()
  // when !protect_free) under mtx before releasing or protecting memory so
  // concurrent double-free, DetectLeaks(), and OS address reuse cannot race.
  {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    // Fail or not, this is a TAU allocation not a tracked system allocation
    tracked = false;
    if (!allocated) {
      already_deallocated = true;
    } else {
      allocated = false;
      sz = user_size;
      if (!protect_free) {
        allocation_map_t & alloc_map = __allocation_map();
        allocation_map_t::iterator it = alloc_map.find(user_addr);
        if (it != alloc_map.end() && it->second == this) {
          alloc_map.erase(it);
        }
      }
    }
  }

  // Error if this allocation has already been deallocated
  if (already_deallocated) {
    TriggerErrorEvent("Deallocation of unallocated memory", filename, lineno);
    return;
  }

  ReleaseGuardedMemory(protect_free);

  TriggerDeallocationEvent(sz, filename, lineno);
  TriggerMemDbgOverheadEvent();
  TriggerHeapMemoryUsageEvent();

  if (!protect_free) {
    // If free memory isn't protected then we don't need this record anymore
    delete this;
  }
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void * TauAllocation::Reallocate(size_t size, size_t align, size_t min_align,
    const char * filename, int lineno)
{
  TauAllocation * resized = new TauAllocation(*this);
  size_t copy_size = (size > user_size) ? user_size : size;

  void * ptr = resized->Allocate(size, align, min_align, filename, lineno);
  if (ptr) {
    memcpy(ptr, (void*)user_addr, copy_size);
    Deallocate(filename, lineno);
  } else {
    delete resized;
  }

  TriggerHeapMemoryUsageEvent();
  return ptr;
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TrackAllocation(void * ptr, size_t size, const char * filename, int lineno)
{
  tracked = true;
  allocated = true;
  leak_reported = false;

  if (ptr && size) {
    addr_t addr = (addr_t)ptr;
    alloc_addr = addr;
    alloc_size = size;
    user_addr = addr;
    user_size = size;

    /* Populate alloc_event before publishing this record into __allocation_map()
     * so no concurrent thread can delete this object while alloc_event is written. */
    TriggerAllocationEvent(user_size, filename, lineno);

    __bytes_allocated().fetch_add(user_size, std::memory_order_relaxed);
    PublishToMap();

    TriggerHeapMemoryUsageEvent();
  } else if (!size && !TauEnv_get_memdbg_zero_malloc()) {
    TriggerErrorEvent("Allocation of zero bytes", filename, lineno);
  }
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TrackDeallocation(const char * filename, int lineno)
{
  tracked = true;
  allocated = false;

  size_t const sz = user_size;
  {
    TauMemoryWrapperLocalDisable wd;
    TauAllocMapLock lck(mtx);
    allocation_map_t & alloc_map = __allocation_map();
    allocation_map_t::iterator it = alloc_map.find(user_addr);
    if (it != alloc_map.end() && it->second == this) {
      alloc_map.erase(it);
    }
  }

  __bytes_deallocated().fetch_add(sz, std::memory_order_relaxed);
  TriggerDeallocationEvent(sz, filename, lineno);
  TriggerHeapMemoryUsageEvent();

  // We don't need this record anymore
  delete this;
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TrackReallocation(void * ptr, size_t size, const char * filename, int lineno)
{
  addr_t addr = (addr_t)ptr;

  // Don't do anything if nothing changed
  if (user_addr == addr && user_size == size) return;

  if (user_addr) {
    if (size) {
      if (user_addr == addr) {
        if (user_size > size) {
          __bytes_deallocated().fetch_add(user_size - size, std::memory_order_relaxed);
          TriggerDeallocationEvent(user_size - size, filename, lineno);
        } else {
          __bytes_allocated().fetch_add(size - user_size, std::memory_order_relaxed);
          TriggerAllocationEvent(size - user_size, filename, lineno);
        }
        tracked = true;
        allocated = true;
        user_size = size;
        alloc_size = size;
      } else {
        // Track deallocation of old memory without destroying this object
        {
          TauMemoryWrapperLocalDisable wd;
          TauAllocMapLock lck(mtx);
          allocation_map_t & alloc_map = __allocation_map();
          allocation_map_t::iterator it = alloc_map.find(user_addr);
          if (it != alloc_map.end() && it->second == this) {
            alloc_map.erase(it);
          }
        }
        __bytes_deallocated().fetch_add(user_size, std::memory_order_relaxed);
        TriggerDeallocationEvent(user_size, filename, lineno);

        // Reuse this object to track the new resized allocation
        TrackAllocation(ptr, size, filename, lineno);
        return;
      }
    } else {
      TrackDeallocation(filename, lineno);
      return;
    }
  } else {
    TrackAllocation(ptr, size, filename, lineno);
    return;
  }
  TriggerHeapMemoryUsageEvent();
}


// Incremental string hashing function.
// Uses Paul Hsieh's SuperFastHash, the same as in Google Chrome.
unsigned long TauAllocation::LocationHash(unsigned long hash, char const * data)
{
#define get16bits(d) ((((x_uint32)(((const x_uint8 *)(d))[1])) << 8)\
                       +(x_uint32)(((const x_uint8 *)(d))[0]) )

  x_uint32 tmp;
  int len;
  int rem;

#ifndef TAU_NEC_SX
  TAU_ASSERT((data != NULL), "Null string passed to TauAllocation::LocationHash");
#endif /* TAU_NEC_SX */

  // Optimize for the common case
  if (hash == TAU_MEMORY_UNKNOWN_LINE) {
    // If we suspect the common case, compare data to TAU_MEMORY_UNKNOWN_FILE
    // while simultaneously getting strlen(data).
    char const * pd = data;
    char const * pu = TAU_MEMORY_UNKNOWN_FILE;
    len = 0;
    while (*pu && *pd) {
      ++pu;
      ++pd;
      ++len;
    }
    if (len == TAU_MEMORY_UNKNOWN_FILE_STRLEN && *pu == *pd) {
      // Return a portable special case hash, which is actually the hash of the
      // null string with a zero seed, instead of the arch-dependent hash.
      return 0;
    } else {
      // Finish getting the length
      while (*pd) {
        ++pd;
        ++len;
      }
    }
  } else {
    len = strlen(data);
  }

  // Loop unrolling
  rem = len & 3;
  len >>= 2;

  for (; len > 0; len--) {
    hash += get16bits(data);
    tmp = (get16bits(data + 2) << 11) ^ hash;
    hash = (hash << 16) ^ tmp;
    data += 2 * sizeof(x_uint16);
    hash += hash >> 11;
  }

  switch (rem) {
  case 3:
    hash += get16bits(data);
    hash ^= hash << 16;
    hash ^= ((signed char)data[sizeof(x_uint16)]) << 18;
    hash += hash >> 11;
    break;
  case 2:
    hash += get16bits(data);
    hash ^= hash << 11;
    hash += hash >> 17;
    break;
  case 1:
    hash += (signed char)*data;
    hash ^= hash << 10;
    hash += hash >> 1;
    break;
  }

  hash ^= hash << 3;
  hash += hash >> 5;
  hash ^= hash << 4;
  hash += hash >> 17;
  hash ^= hash << 25;
  hash += hash >> 6;

  return hash;

#undef get16bits
}


//////////////////////////////////////////////////////////////////////
// Records memory used at the current time
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerHeapMemoryUsageEvent(const char * prefix) {
  static std::atomic<void *> evt_cache{nullptr};
  void * evt = evt_cache.load(std::memory_order_acquire);
  if (!evt) {
    if (prefix == nullptr || prefix[0] == '\0') {
      evt = Tau_get_userevent("Heap Memory Used (KB)");
    } else {
      std::string tmpstr(prefix);
      tmpstr += "Heap Memory Used (KB)";
      evt = Tau_get_userevent(tmpstr.c_str());
    }
    evt_cache.store(evt, std::memory_order_release);
  }
  /* Make the measurement on thread 0, because we are
   * recording the heap for the process. */
  int tid = 0;
  if (TauEnv_get_thread_per_gpu_stream()) {
    tid = RtsLayer::myThread();
  }
  Tau_userevent_thread(evt, Tau_max_RSS(), tid);
}

//////////////////////////////////////////////////////////////////////
// Records memory remaining at the current time
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerMemoryHeadroomEvent(void) {
  TAU_REGISTER_CONTEXT_EVENT(evt, "Memory Headroom Left (MB)");
  TAU_CONTEXT_EVENT(evt, Tau_estimate_free_memory());
}

//////////////////////////////////////////////////////////////////////
// Records memory overhead consumed by memory debugger
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerMemDbgOverheadEvent() {
  TAU_REGISTER_EVENT(evt, "Memory Debugger Overhead (KB)");
  TAU_EVENT(evt, BytesOverhead() >> 10);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerAllocationEvent(size_t size, char const * filename, int lineno)
{
  static std::atomic<TauContextUserEvent *> unknown_event{nullptr};
  TauContextUserEvent * event = nullptr;
  bool const is_unknown = (lineno == TAU_MEMORY_UNKNOWN_LINE) &&
      (strncmp(filename, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_FILE_STRLEN) == 0);

  if (is_unknown) {
    event = unknown_event.load(std::memory_order_acquire);
  }

  if (!event) {
    event_map_t & event_map = AllocEventMap();
    unsigned long file_hash = is_unknown ? 0UL : LocationHash(lineno, filename);

    // Use event_mtx (ordered before LockDB()) rather than mtx so constructing
    // TauContextUserEvent never holds mtx across LockDB() and cannot AB-BA
    // deadlock with FreeIfGuarded()/ReallocIfGuarded().
    {
      TauMemoryWrapperLocalDisable wd;
      std::lock_guard<std::mutex> lck(event_mtx);
      event_map_t::iterator it = event_map.find(file_hash);
      if (it == event_map.end()) {
        if (is_unknown) {
          event = new TauContextUserEvent("Heap Allocate");
        } else {
          const int len = strlen(filename)+128;
          char * name = new char[len];
          snprintf(name, len,  "Heap Allocate <file=%s, line=%d>", filename, lineno);
          event = new TauContextUserEvent(name);
          delete[] name;
        }
        event_map[file_hash] = event;
      } else {
        event = it->second;
      }
    }
    if (is_unknown) {
      unknown_event.store(event, std::memory_order_release);
    }
  }

  event->TriggerEvent(size);
  alloc_event = event->getContextUserEvent();
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerDeallocationEvent(size_t size, char const * filename, int lineno)
{
  static std::atomic<TauContextUserEvent *> unknown_event{nullptr};
  TauContextUserEvent * e = nullptr;
  bool const is_unknown = (lineno == TAU_MEMORY_UNKNOWN_LINE) &&
      (strncmp(filename, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_FILE_STRLEN) == 0);

  if (is_unknown) {
    e = unknown_event.load(std::memory_order_acquire);
  }

  if (!e) {
    event_map_t & event_map = DeallocEventMap();
    unsigned long file_hash = is_unknown ? 0UL : LocationHash(lineno, filename);

    // Use event_mtx (ordered before LockDB()) rather than mtx; see TriggerAllocationEvent().
    {
      TauMemoryWrapperLocalDisable wd;
      std::lock_guard<std::mutex> lck(event_mtx);
      event_map_t::iterator it = event_map.find(file_hash);
      if (it == event_map.end()) {
        if (is_unknown) {
          e = new TauContextUserEvent("Heap Free");
        } else {
          const int len = strlen(filename)+128;
          char * name = new char[len];
          snprintf(name, len,  "Heap Free <file=%s, line=%d>", filename, lineno);
          e = new TauContextUserEvent(name);
          delete[] name;
        }
        event_map[file_hash] = e;
      } else {
        e = it->second;
      }
    }
    if (is_unknown) {
      unknown_event.store(e, std::memory_order_release);
    }
  }

  e->TriggerEvent(size);
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
void TauAllocation::TriggerErrorEvent(char const * descript, char const * filename, int lineno)
{
  event_map_t & event_map = ErrorEventMap();

  unsigned long file_hash = LocationHash(lineno, filename);
  TauContextUserEvent * e;

  // Use event_mtx (ordered before LockDB()) rather than mtx; see TriggerAllocationEvent().
  {
    TauMemoryWrapperLocalDisable wd;
    std::lock_guard<std::mutex> lck(event_mtx);
    event_map_t::iterator it = event_map.find(file_hash);
    if (it == event_map.end()) {
        char * name;
        if ((lineno == TAU_MEMORY_UNKNOWN_LINE) &&
            !(strncmp(filename, TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_FILE_STRLEN)))
        {
        const int len = strlen(descript)+128;
        name = new char[len];
        snprintf(name, len,  "Memory Error! %s", descript);
        } else {
        const int len = strlen(descript)+strlen(filename)+128;
        name = new char[len];
        snprintf(name, len,  "Memory Error! %s <file=%s, line=%d>", descript, filename, lineno);
        }
        e = new TauContextUserEvent(name);
        event_map[file_hash] = e;
        delete[] name;
    } else {
        e = it->second;
    }
  }

  e->TriggerEvent(1);
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
int TauAllocation::Protect(addr_t addr, size_t size)
{
#if defined(TAU_WINDOWS)

  SIZE_T OldProtect, retQuery;
  MEMORY_BASIC_INFORMATION MemInfo;
  size_t tail_size;
  BOOL ret;

  while(size > 0) {
    retQuery = VirtualQuery((void*)addr, &MemInfo, sizeof(MemInfo));
    if (retQuery < sizeof(MemInfo)) {
      TAU_VERBOSE("TAU: ERROR - VirtualQuery() failed\n");
    }
    tail_size = (size > MemInfo.RegionSize) ? MemInfo.RegionSize : size;
    ret = VirtualProtect((LPVOID)addr, (DWORD)tail_size, (DWORD)PAGE_READWRITE, (PDWORD) &OldProtect);
    if (!ret) {
      TAU_VERBOSE("TAU: ERROR - VirtualProtect(%p, %ld) failed\n", addr, tail_size);
      return ret;
    }

    addr += tail_size;
    size -= tail_size;
  }
  return ret;

#else

  int ret = 0;
  if ((ret = mprotect((void*)addr, size, PROT_NONE))) {
    char * errstr = strerror(errno);
    TAU_VERBOSE("TAU: ERROR - mprotect(%p, %ld, PROT_NONE) failed: %s\n", addr, size, errstr);
  }
  return ret;

#endif
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
int TauAllocation::Unprotect(addr_t addr, size_t size)
{
#if defined(TAU_WINDOWS)

  SIZE_T OldProtect, retQuery;
  MEMORY_BASIC_INFORMATION MemInfo;
  size_t tail_size;
  BOOL ret;

  while (size > 0) {
    retQuery = VirtualQuery((void*)addr, &MemInfo, sizeof(MemInfo));
    if (retQuery < sizeof(MemInfo)) {
      TAU_VERBOSE("TAU: ERROR - VirtualQuery() failed\n");
    }
    tail_size = (size > MemInfo.RegionSize) ? MemInfo.RegionSize : size;
    ret = VirtualProtect((LPVOID)addr, (DWORD)tail_size, (DWORD)PAGE_NOACCESS, (PDWORD)&OldProtect);
    if (!ret) {
      TAU_VERBOSE("TAU: ERROR - VirtualProtecct(%p, %ld) failed\n", addr, tail_size);
      return ret;
    }

    addr += tail_size;
    size -= tail_size;
  }
  return ret;

#else

  int ret = 0;
  if ((ret = mprotect((void*)addr, size, PROT_READ|PROT_WRITE))) {
    TAU_VERBOSE("TAU: ERROR - mprotect(%p, %ld, PROT_READ|PROT_WRITE) failed\n", addr, size);
  }
  return ret;

#endif
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_memory_initialize(void)
{
  TauInternalFunctionGuard protects_this_function;

  // Trigger allocation and event map construction before the memory wrapper
  // is armed so wrapped allocations never perform first-time static init.
  static TauAllocation::allocation_map_t const & alloc = TauAllocation::AllocationMap();
  (void)alloc.size();
  TauAllocation::InitEventMaps();

  atexit(Tau_memory_wrapper_disable);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
int Tau_memory_is_tau_allocation(void * ptr)
{
  Tau_global_incr_insideTAU();
  TauAllocation * alloc = TauAllocation::Find(ptr);
  Tau_global_decr_insideTAU();
  return alloc != NULL;
}

extern "C"
int Tau_memory_wrapper_free(void * ptr, void (*free_fn)(void *), void ** active_free_check)
{
#ifdef HAVE_FREE
  if (!ptr) {
    return 1;
  }
  TauInternalFunctionGuard protects_this_function;
  return TauAllocation::FreePointerIfTracked(ptr, free_fn, active_free_check,
      TAU_MEMORY_UNKNOWN_FILE, TAU_MEMORY_UNKNOWN_LINE);
#else
  (void)ptr;
  (void)free_fn;
  (void)active_free_check;
  return 0;
#endif
}

extern "C"
int Tau_memory_free_if_guarded(void * ptr)
{
  return TauAllocation::FreeIfGuarded(ptr);
}

extern "C"
int Tau_memory_realloc_if_guarded(void * ptr, size_t size, void ** out_ptr)
{
  return TauAllocation::ReallocIfGuarded(ptr, size, out_ptr);
}

extern "C"
int Tau_memory_usable_size_if_guarded(void * ptr, size_t * out_size)
{
  return TauAllocation::UsableSizeIfGuarded(ptr, out_size);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_memory_wrapper_register(wrapper_enable_handle_t enable_handle, wrapper_disable_handle_t disable_handle)
{
  wrapper_enable_handle = enable_handle;
  wrapper_disable_handle = disable_handle;
  wrapper_registered = true;
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(&tau_memory_wrapper_active, 1, __ATOMIC_RELEASE);
#else
  tau_memory_wrapper_active = 1;
#endif
  if (wrapper_enable_pending.exchange(false, std::memory_order_acq_rel) &&
      enable_handle && !Tau_global_getLightsOut()) {
    enable_handle();
  }
}

extern "C"
void Tau_memory_wrapper_register_suppression(wrapper_suppress_push_handle_t push_handle,
    wrapper_suppress_pop_handle_t pop_handle)
{
  wrapper_suppress_push_handle = push_handle;
  wrapper_suppress_pop_handle = pop_handle;
}

//////////////////////////////////////////////////////////////////////
// Lifecycle enable/disable (arm thread on init/register; disarm on exit)
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_memory_wrapper_enable(void)
{
  if (Tau_global_getLightsOut()) {
    return;
  }
  if (wrapper_enable_handle) {
    wrapper_enable_handle();
  } else {
    wrapper_enable_pending.store(true, std::memory_order_release);
  }
}

extern "C"
void Tau_memory_wrapper_disable(void)
{
  if (wrapper_disable_handle) {
    wrapper_disable_handle();
  }
}

//////////////////////////////////////////////////////////////////////
// Nested temporary suppression (async-signal-safe, allocation-free)
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_memory_wrapper_push_suppress(void)
{
  if (wrapper_suppress_push_handle) {
    wrapper_suppress_push_handle();
  } else if (wrapper_disable_handle) {
    wrapper_disable_handle();
  }
}

extern "C"
void Tau_memory_wrapper_pop_suppress(void)
{
  if (wrapper_suppress_pop_handle) {
    wrapper_suppress_pop_handle();
  } else if (wrapper_enable_handle && Tau_global_get_insideTAU() == 0 && !Tau_global_getLightsOut()) {
    wrapper_enable_handle();
  }
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
int Tau_memory_wrapper_is_registered(void)
{
  return wrapper_registered;
}


//////////////////////////////////////////////////////////////////////
// Get the system page size
//////////////////////////////////////////////////////////////////////
extern "C"
size_t Tau_page_size(void)
{
#ifdef PAGE_SIZE
  return (size_t)PAGE_SIZE;
#else
  static size_t page_size = 0;
  if (!page_size) {
    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;
#if defined(TAU_WINDOWS)
    SYSTEM_INFO SystemInfo;
    GetSystemInfo(&SystemInfo);
    page_size = (size_t)SystemInfo.dwPageSize;
#elif defined(_SC_PAGESIZE)
    page_size = (size_t)sysconf(_SC_PAGESIZE);
#elif defined(_SC_PAGE_SIZE)
    page_size = (size_t)sysconf(_SC_PAGE_SIZE);
#else
    page_size = getpagesize();
#endif
  }
  return page_size;
#endif
}

//////////////////////////////////////////////////////////////////////
// Get memory size (max resident set size) in KB
//////////////////////////////////////////////////////////////////////
extern "C"
double Tau_max_RSS(void)
{
  size_t const allocated = TauAllocation::BytesAllocated();
  if (allocated) {
    size_t const deallocated = TauAllocation::BytesDeallocated();
    size_t const bytes = (allocated > deallocated) ? (allocated - deallocated) : 0;
    return (double)bytes / 1024.0;
  } else {
#if defined(HAVE_MALLINFO_DISABLED)
    // this doesn't work when the system has more than 4GB memory.
    // the components in the mallinfo structure are ints, and can't
    // store the total number of bytes above 4GB without overflow.
    // use the 'getrusage' method, instead - see below
    struct mallinfo minfo = mallinfo();
    double used = minfo.hblkhd + minfo.usmblks + minfo.uordblks;
    return used / 1024.0;
#elif (defined(TAU_BGP) || defined(TAU_BGQ))
    uint32_t heap_size;
    Kernel_GetMemorySize( KERNEL_MEMSIZE_HEAP, &heap_size );
    return (double)heap_size / 1024.0;
#elif defined(TAU_CATAMOUNT)
    size_t fragments;
    unsigned long total_free, largest_free, total_used;
    if (!heap_info(&fragments, &total_free, &largest_free, &total_used)) {
      return (double)total_used / 1024.0;
    } else {
      return 0.0;
    }
#elif (! (defined (TAU_WINDOWS) || defined (CRAYCC)) )
    struct rusage res;
    getrusage(RUSAGE_SELF, &res);
    return (double) res.ru_maxrss;
#else
    TAU_VERBOSE("TAU: WARNING - Couldn't determine RSS\n");
    return 0;
#endif
  }
}

//////////////////////////////////////////////////////////////////////
// The amount of memory available for use (in MB)
//////////////////////////////////////////////////////////////////////
extern "C"
int Tau_estimate_free_memory(void)
{
  /* Catamount has a heap_info call that returns the available memory headroom */
#if defined(TAU_CATAMOUNT)
  size_t fragments;
  unsigned long total_free, largest_free, total_used;
  if (heap_info(&fragments, &total_free, &largest_free, &total_used) == 0) {
    // return free memory in MB
    return (int)(total_free/(1024*1024));
  }
  return 0; /* if it didn't work */
#elif defined(TAU_BGP)
  uint32_t available_heap;
  Kernel_GetMemorySize( KERNEL_MEMSIZE_ESTHEAPAVAIL, &available_heap );
  return available_heap / (1024*1024);
#else
  #define TAU_BLOCK_COUNT 1024
  char * blocks[TAU_BLOCK_COUNT];
  char * ptr;
  int freemem = 0;
  int factor = 1;

  int i = 0; /* initialize it */
  while (1) {
    ptr = (char*)malloc(factor * 1024 * 1024); /* 1MB chunk */
    if (ptr && i < TAU_BLOCK_COUNT) {
      blocks[i++] = ptr;
      freemem += factor; /* assign the MB allocated */
      factor *= 2; /* try with twice as much the next time */
    } else {
      if (factor == 1) break;
      factor = 1; /* try with a smaller chunk size */
    }
  }

  for (int j = 0; j < i; j++)
    free(blocks[j]);

  return freemem;

#endif /* TAU_CATAMOUNT */
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_detect_memory_leaks(void)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if (TauEnv_get_track_memory_leaks()) {
    TauAllocation::DetectLeaks();
  }
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_track_memory_allocation(void * ptr, size_t size, char const * filename, int lineno)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if (!ptr || !size) {
    if (!size && !TauEnv_get_memdbg_zero_malloc()) {
      TauAllocation tmp;
      tmp.TrackAllocation(ptr, size, filename, lineno);
    }
    return;
  }

  TauAllocation * alloc = new TauAllocation;
  alloc->TrackAllocation(ptr, size, filename, lineno);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_track_memory_deallocation(void * ptr, char const * filename, int lineno)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  TauAllocation * alloc = TauAllocation::Extract(ptr);
  if (alloc) {
    alloc->TrackDeallocation(filename, lineno);
  } else {
    TAU_VERBOSE("TAU: WARNING - No allocation record found for %p\n", ptr);
  }
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_track_memory_reallocation(void * newPtr, void * ptr, size_t size,
    char const * filename, int lineno)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  TauAllocation * oldAlloc = ptr ? TauAllocation::Extract(ptr) : NULL;
  TauAllocation::FinishTrackedReallocation(oldAlloc, newPtr, ptr, size, false, filename, lineno);
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_malloc(size_t size, const char * filename, int lineno)
{
#ifdef HAVE_MALLOC
  void * ptr;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * malloc(size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, 0, 0, filename, lineno);
  } else {
    ptr = malloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else{
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, 0, 0, filename, lineno);
  } else {
    ptr = malloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
}

  return ptr;
#else
  return NULL;
#endif
}


//////////////////////////////////////////////////////////////////////
// Tau_calloc calls the before and after routines and allocates memory
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_calloc(size_t count, size_t size, const char * filename, int lineno)
{
#ifdef HAVE_CALLOC
  void * ptr;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if (count != 0 && size > ((size_t)-1) / count) {
    errno = ENOMEM;
    return NULL;
  }
  size_t const total_size = count * size;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * calloc(size_t, size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(total_size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(total_size, 0, 0, filename, lineno);
    if (ptr) {
      memset(ptr, 0, total_size);
    } else {
      delete alloc;
    }
  } else {
    ptr = calloc(count, size);
    Tau_track_memory_allocation(ptr, total_size, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else{
  if (AllocationShouldBeProtected(total_size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(total_size, 0, 0, filename, lineno);
    if (ptr) {
      memset(ptr, 0, total_size);
    } else {
      delete alloc;
    }
  } else {
    ptr = calloc(count, size);
    Tau_track_memory_allocation(ptr, total_size, filename, lineno);
  }
}

  return ptr;
#else
  return NULL;
#endif
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_realloc(void * ptr, size_t size, const char * filename, int lineno)
{
#ifdef HAVE_REALLOC
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * realloc(void*, size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = NULL;
    if (ptr) {
      if (size) {
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          ptr = alloc->Reallocate(size, 0, 0, filename, lineno);
        } else {
          // Trying to resize an allocation made outside TAU
          // Use system's realloc so we know the allocation size then copy
          // to a guarded allocation
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          void * tmpPtr = realloc(ptr, size);
          if (tmpPtr) {
            alloc = new TauAllocation;
            void * newPtr = alloc->Allocate(size, 0, 0, filename, lineno);
            memcpy(newPtr, tmpPtr, size);
            free(tmpPtr);
            ptr = newPtr;
          } else {
            // If the system realloc failed then we aren't going to succeed either
            ptr = NULL;
          }
        }
      } else {
        // Calling realloc with size == 0 is the same as calling free(ptr)
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          alloc->Deallocate(filename, lineno);
        } else {
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          free(ptr);
        }
        ptr = NULL;
      }
    } else {
      alloc = new TauAllocation;
      ptr = alloc->Allocate(size, 0, 0, filename, lineno);
    }
  } else {
    ptr = TauAllocation::ReallocTracked(ptr, size, false, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else{
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = NULL;
    if (ptr) {
      if (size) {
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          ptr = alloc->Reallocate(size, 0, 0, filename, lineno);
        } else {
          // Trying to resize an allocation made outside TAU
          // Use system's realloc so we know the allocation size then copy
          // to a guarded allocation
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          void * tmpPtr = realloc(ptr, size);
          if (tmpPtr) {
            alloc = new TauAllocation;
            void * newPtr = alloc->Allocate(size, 0, 0, filename, lineno);
            memcpy(newPtr, tmpPtr, size);
            free(tmpPtr);
            ptr = newPtr;
          } else {
            // If the system realloc failed then we aren't going to succeed either
            ptr = NULL;
          }
        }
      } else {
        // Calling realloc with size == 0 is the same as calling free(ptr)
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          alloc->Deallocate(filename, lineno);
        } else {
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          free(ptr);
        }
        ptr = NULL;
      }
    } else {
      alloc = new TauAllocation;
      ptr = alloc->Allocate(size, 0, 0, filename, lineno);
    }
  } else {
    ptr = TauAllocation::ReallocTracked(ptr, size, false, filename, lineno);
  }
}
  return ptr;
#else
  return NULL;
#endif
}


//////////////////////////////////////////////////////////////////////
// Tau_free calls Tau_free_before and free's the memory allocated
//////////////////////////////////////////////////////////////////////
extern "C"
void Tau_free(void * ptr, char const * filename, int lineno)
{
#ifdef HAVE_FREE
  if (ptr) {
    // Protect TAU from itself
    TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
    char name[1024];
    BuildTimerName(name, "void free(void*) C", filename, lineno);
    TAU_PROFILE_TIMER(t, name, "", TAU_USER);
    TAU_PROFILE_START(t);
    TauAllocation::FreePointer(ptr, filename, lineno);
    TAU_PROFILE_STOP(t);
}
else{
    TauAllocation::FreePointer(ptr, filename, lineno);
}
  }
#endif
}



//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_memalign(size_t alignment, size_t size, const char * filename, int lineno)
{
#ifdef HAVE_MEMALIGN
  void * ptr;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * memalign(size_t, size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, alignment, 0, filename, lineno);
  } else {
    ptr = memalign(alignment, size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else {
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, alignment, 0, filename, lineno);
  } else {
    ptr = memalign(alignment, size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
}
  return ptr;
#else
  return NULL;
#endif
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
int Tau_posix_memalign(void **ptr, size_t alignment, size_t size,
    const char * filename, int lineno)
{
#ifdef HAVE_POSIX_MEMALIGN
  int retval;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "int posix_memalign(void**, size_t, size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(size)) {
    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0 || (alignment % sizeof(void*)) != 0) {
      retval = EINVAL;
    } else {
      TauAllocation * alloc = new TauAllocation;
      void * alloc_ptr = alloc->Allocate(size, alignment, sizeof(void*), filename, lineno);
      if (alloc_ptr) {
        *ptr = alloc_ptr;
        retval = 0;
      } else {
        delete alloc;
        if (size == 0) {
          *ptr = NULL;
          retval = 0;
        } else {
          retval = ENOMEM;
        }
      }
    }
  } else {
    retval = posix_memalign(ptr, alignment, size);
    if (retval == 0) {
      Tau_track_memory_allocation(*ptr, size, filename, lineno);
    }
  }
  TAU_PROFILE_STOP(t);
}
else{
  if (AllocationShouldBeProtected(size)) {
    if (alignment < sizeof(void*) || (alignment & (alignment - 1)) != 0 || (alignment % sizeof(void*)) != 0) {
      retval = EINVAL;
    } else {
      TauAllocation * alloc = new TauAllocation;
      void * alloc_ptr = alloc->Allocate(size, alignment, sizeof(void*), filename, lineno);
      if (alloc_ptr) {
        *ptr = alloc_ptr;
        retval = 0;
      } else {
        delete alloc;
        if (size == 0) {
          *ptr = NULL;
          retval = 0;
        } else {
          retval = ENOMEM;
        }
      }
    }
  } else {
    retval = posix_memalign(ptr, alignment, size);
    if (retval == 0) {
      Tau_track_memory_allocation(*ptr, size, filename, lineno);
    }
  }
}
  return retval;
#else
  *ptr = NULL;
  return ENOMEM;
#endif
}


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_valloc(size_t size, const char * filename, int lineno)
{
#ifdef HAVE_VALLOC
  void * ptr;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * valloc(size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, Tau_page_size(), 0, filename, lineno);
  } else {
    ptr = valloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else {
  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, Tau_page_size(), 0, filename, lineno);
  } else {
    ptr = valloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
}
  return ptr;
#else
  return NULL;
#endif
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_pvalloc(size_t size, const char * filename, int lineno)
{
#ifdef HAVE_PVALLOC
#ifndef PAGE_SIZE
  size_t const PAGE_SIZE = Tau_page_size();
#endif

  void * ptr;

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * pvalloc(size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);

  // pvalloc allocates the smallest set of complete pages
  // that can hold the requested number of bytes
  size = (size + PAGE_SIZE-1) & ~(PAGE_SIZE-1);

  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, PAGE_SIZE, 0, filename, lineno);
  } else {
    ptr = pvalloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else {

  // pvalloc allocates the smallest set of complete pages
  // that can hold the requested number of bytes
  size = (size + PAGE_SIZE-1) & ~(PAGE_SIZE-1);

  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = new TauAllocation;
    ptr = alloc->Allocate(size, PAGE_SIZE, 0, filename, lineno);
  } else {
    ptr = pvalloc(size);
    Tau_track_memory_allocation(ptr, size, filename, lineno);
  }
}
  return ptr;
#else
  return NULL;
#endif
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_reallocf(void * ptr, size_t size, const char * filename, int lineno)
{
#ifdef HAVE_REALLOCF
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

if(TauEnv_get_show_memory_functions()) {
  char name[1024];
  BuildTimerName(name, "void * reallocf(void*, size_t) C", filename, lineno);
  TAU_PROFILE_TIMER(t, name, "", TAU_USER);
  TAU_PROFILE_START(t);

  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = NULL;
    if (ptr) {
      if (size) {
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          ptr = alloc->Reallocate(size, 0, 0, filename, lineno);
          if (!ptr) {
            alloc->Deallocate(filename, lineno);
          }
        } else {
          // Trying to resize an allocation made outside TAU
          // Use system's realloc so we know the allocation size then copy
          // to a guarded allocation
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          void * tmpPtr = reallocf(ptr, size);
          if (tmpPtr) {
            alloc = new TauAllocation;
            void * newPtr = alloc->Allocate(size, 0, 0, filename, lineno);
            memcpy(newPtr, tmpPtr, size);
            free(tmpPtr);
            ptr = newPtr;
          } else {
            // If the system reallocf failed then we aren't going to succeed either
            ptr = NULL;
          }
        }
      } else {
        // Calling reallocf with size == 0 is the same as calling free(ptr)
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          alloc->Deallocate(filename, lineno);
        } else {
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          free(ptr);
        }
        ptr = NULL;
      }
    } else {
      alloc = new TauAllocation;
      ptr = alloc->Allocate(size, 0, 0, filename, lineno);
    }
  } else {
    ptr = TauAllocation::ReallocTracked(ptr, size, true, filename, lineno);
  }
  TAU_PROFILE_STOP(t);
}
else {

  if (AllocationShouldBeProtected(size)) {
    TauAllocation * alloc = NULL;
    if (ptr) {
      if (size) {
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          ptr = alloc->Reallocate(size, 0, 0, filename, lineno);
          if (!ptr) {
            alloc->Deallocate(filename, lineno);
          }
        } else {
          // Trying to resize an allocation made outside TAU
          // Use system's realloc so we know the allocation size then copy
          // to a guarded allocation
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          void * tmpPtr = reallocf(ptr, size);
          if (tmpPtr) {
            alloc = new TauAllocation;
            void * newPtr = alloc->Allocate(size, 0, 0, filename, lineno);
            memcpy(newPtr, tmpPtr, size);
            free(tmpPtr);
            ptr = newPtr;
          } else {
            // If the system reallocf failed then we aren't going to succeed either
            ptr = NULL;
          }
        }
      } else {
        // Calling reallocf with size == 0 is the same as calling free(ptr)
        alloc = TauAllocation::Find(ptr);
        if (alloc) {
          alloc->Deallocate(filename, lineno);
        } else {
          TAU_VERBOSE("TAU: WARNING - Allocation record for %p not found.\n", ptr);
          free(ptr);
        }
        ptr = NULL;
      }
    } else {
      alloc = new TauAllocation;
      ptr = alloc->Allocate(size, 0, 0, filename, lineno);
    }
  } else {
    ptr = TauAllocation::ReallocTracked(ptr, size, true, filename, lineno);
  }
}
  return ptr;
#else
  return NULL;
#endif
}

const char * get_status_file() {
  return "/proc/self/status";
}

//////////////////////////////////////////////////////////////////////
// Tau_open_status returns the file descriptor of /proc/self/status
//////////////////////////////////////////////////////////////////////
extern "C" int Tau_open_status(void) {

#ifndef TAU_WINDOWS
  const char * filename = get_status_file();
  int fd = open (filename, O_RDONLY);
#else
  int fd = -1;
#endif /* TAU_WINDOWS */

  if (fd == -1) {
    perror("Couldn't open /proc/self/status for tracking memory");
  }

  return fd;
}

//////////////////////////////////////////////////////////////////////
// Tau_read_status returns the VmRSS and VmHWM (high water mark of
// RSS or resident set size) to give an accurate idea of the memory
// footprint of the program. It gets this from parsing /proc/self/status
//////////////////////////////////////////////////////////////////////
extern "C" int Tau_read_status(int fd, long long * rss, long long * hwm,
    long long * threads, long long * nvswitch, long long * vswitch) {
  char buf[2048];
  int ret, i, j, bytesread;
  memset(buf, 0, 2048);

  /*
  ret = lseek(fd, 0, SEEK_SET);
  if (ret == -1) {
    perror("lseek failure on /proc/self/status");
    return ret;
  }
  */

  bytesread = read(fd, buf, 2048);
  if (bytesread == -1) {
    perror("Error reading from /proc/self/status");
    return bytesread;
  }
  *hwm = 0LL;
  *rss = 0LL;
  *threads = 0LL;
  *vswitch = 0LL;
  *nvswitch = 0LL;
  // Split the data into lines
  char * line = strtok(buf, "\n");
  const char * _vmHWM = "VmHWM:";
  const char * _vmRSS = "VmRSS:";
  const char * _Threads = "Threads:";
  const char * _voluntary_ctxt_switches = "voluntary_ctxt_switches:";
  const char * _nonvoluntary_ctxt_switches = "nonvoluntary_ctxt_switches:";
  while (line != NULL) {
    if (strstr(line, _vmHWM) != NULL) {
        char * tmp = line + strlen(_vmHWM) + 1;
        char * pEnd;
        *hwm = strtol(tmp, &pEnd, 10);
    }
    else if (strstr(line, _vmRSS) != NULL) {
        char * tmp = line + strlen(_vmRSS) + 1;
        char * pEnd;
        *rss = strtol(tmp, &pEnd, 10);
    }
    else if (strstr(line, _Threads) != NULL) {
        char * tmp = line + strlen(_Threads) + 1;
        char * pEnd;
        *threads = strtol(tmp, &pEnd, 10);
    }
    else if (strstr(line, _voluntary_ctxt_switches) != NULL) {
        char * tmp = line + strlen(_voluntary_ctxt_switches) + 1;
        char * pEnd;
        *vswitch = strtol(tmp, &pEnd, 10);
    }
    else if (strstr(line, _nonvoluntary_ctxt_switches) != NULL) {
        char * tmp = line + strlen(_nonvoluntary_ctxt_switches) + 1;
        char * pEnd;
        *nvswitch = strtol(tmp, &pEnd, 10);
    }
    line = strtok(NULL, "\n");
  }
  return ret;
}

//////////////////////////////////////////////////////////////////////
// Tau_close_status closes the file descriptor associated with /proc/self/status
//////////////////////////////////////////////////////////////////////
extern "C" int Tau_close_status(int fd) {
  int ret=close(fd);

  if (ret == -1) {
    perror("close failed on /proc/self/status");
  }
  return ret;
}

//////////////////////////////////////////////////////////////////////
// Tau_trigger_memory_rss_hwm triggers resident memory size and high water
// mark events
//////////////////////////////////////////////////////////////////////
extern "C" int Tau_trigger_memory_rss_hwm(bool use_context, const char * prefix) {
  TauInternalFunctionGuard protects_this_function;
  int fd = Tau_open_status();
  if (fd == -1) return 0; // failure
  //printf("***** %d,%d,%s\n", RtsLayer::myNode(), __LINE__, __func__); fflush(stdout);

  long long vmrss = 0;
  long long vmhwm = 0;
  long long threads = 0;
  long long nvswitch = 0;
  long long vswitch = 0;

  Tau_read_status(fd, &vmrss, &vmhwm, &threads, &nvswitch, &vswitch);
  close(fd);

  int tid = 0;
  if (TauEnv_get_thread_per_gpu_stream()) {
    tid = RtsLayer::myThread();
  }

    if (use_context) {
        TAU_REGISTER_CONTEXT_EVENT(proc_vmhwm, "Peak Memory Usage Resident Set Size (VmHWM) (KB)");
        TAU_REGISTER_CONTEXT_EVENT(proc_rss, "Memory Footprint (VmRSS) (KB)");
        TAU_REGISTER_CONTEXT_EVENT(stat_threads, "Threads");
        TAU_REGISTER_CONTEXT_EVENT(stat_voluntary, "Voluntary Context Switches");
        TAU_REGISTER_CONTEXT_EVENT(stat_nonvoluntary, "Non-voluntary Context Switches");
        TAU_CONTEXT_EVENT(proc_rss, (double) vmrss);
        TAU_CONTEXT_EVENT(proc_vmhwm, (double) vmhwm);
        TAU_CONTEXT_EVENT(stat_threads, (double) threads);
        TAU_CONTEXT_EVENT(stat_voluntary, (double) vswitch);
        TAU_CONTEXT_EVENT(stat_nonvoluntary, (double) nvswitch);
    } else {
        std::string pfix{prefix == nullptr ? "" : prefix};
        std::string tmpstr{pfix};
        tmpstr += "Peak Memory Usage Resident Set Size (VmHWM) (KB)";
        static void * proc_vmhwm_no_context = Tau_get_userevent(tmpstr.c_str());
        tmpstr = pfix;
        tmpstr += "Memory Footprint (VmRSS) (KB)";
        static void * proc_rss_no_context = Tau_get_userevent(tmpstr.c_str());
        tmpstr = pfix;
        tmpstr += "Threads";
        static void * stat_threads_no_context = Tau_get_userevent(tmpstr.c_str());
        tmpstr = pfix;
        tmpstr += "Voluntary Context Switches";
        static void * stat_voluntary_no_context = Tau_get_userevent(tmpstr.c_str());
        tmpstr = pfix;
        tmpstr += "Non-voluntary Context Switches";
        static void * stat_nonvoluntary_no_context = Tau_get_userevent(tmpstr.c_str());
        Tau_userevent_thread(proc_rss_no_context, (double) vmrss, tid);
        Tau_userevent_thread(proc_vmhwm_no_context, (double) vmhwm, tid);
        Tau_userevent_thread(stat_threads_no_context, (double) threads, tid);
        Tau_userevent_thread(stat_voluntary_no_context, (double) vswitch, tid);
        Tau_userevent_thread(stat_nonvoluntary_no_context, (double) nvswitch, tid);
    }

#ifdef TAU_BEACON
  TauBeaconPublish((double) vmrss, "KB", "MEMORY", "Memory Footprint (VmRSS - Resident Set Size)");
  TauBeaconPublish((double) vmhwm, "KB", "MEMORY", "Peak Memory Usage (VmHWM - High Water Mark)");
#endif /* TAU_BEACON */
  // TAU_VERBOSE("Tau_trigger_memory_rss_hwm: rss = %lld, hwm = %lld in KB\n", vmrss, vmhwm);
return 1; // SUCCESS
}

//////////////////////////////////////////////////////////////////////
// Handle the tracking of a class of memory event
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_track_mem_event_always(const char * name, const char * prefix, size_t size) {
  const size_t prefix_len = strlen(prefix);
  const size_t name_len = strlen(name);
  const size_t event_len = prefix_len + name_len + 2;
  char stack_buf[512];
  TauInternalFunctionGuard protects_this_function(event_len > sizeof(stack_buf));
  std::string heap_buf;
  const char * event_name;
  if (event_len <= sizeof(stack_buf)) {
    memcpy(stack_buf, prefix, prefix_len);
    stack_buf[prefix_len] = ' ';
    memcpy(stack_buf + prefix_len + 1, name, name_len + 1);
    event_name = stack_buf;
  } else {
    heap_buf.reserve(event_len);
    heap_buf.append(prefix, prefix_len);
    heap_buf.push_back(' ');
    heap_buf.append(name, name_len);
    event_name = heap_buf.c_str();
  }
  if(TauEnv_get_mem_callpath()) {
    TAU_TRIGGER_CONTEXT_EVENT(event_name, (double)size);
  } else {
    TAU_TRIGGER_EVENT(event_name, (double)size);
  }
}

extern "C" void Tau_track_mem_event(const char * name, const char * prefix, size_t size) {
  if(!TauEnv_get_mem_class_present(name)) {
    return;
  }
  Tau_track_mem_event_always(name, prefix, size);
}

//////////////////////////////////////////////////////////////////////
// One-shot tracking of class allocation
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_track_class_allocation(const char * name, size_t size) {
  Tau_track_mem_event(name, "alloc", size);
}

//////////////////////////////////////////////////////////////////////
// One-shot tracking of class deallocation
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_track_class_deallocation(const char * name, size_t size) {
  Tau_track_mem_event(name, "free", size);
}

typedef std::pair<std::string, size_t> alloc_entry_t;
typedef std::deque<alloc_entry_t> alloc_stack_t;

#if defined(TAU_USE_TLS) && !defined(TAU_INTEL_COMPILER) // Intel compiler doesn't like __thread for non-POD object
// thread local storage
static alloc_stack_t * tau_alloc_stack(void)
{
  static __thread alloc_stack_t * alloc_stack_tls = NULL;
  if(alloc_stack_tls == NULL) {
    alloc_stack_tls = new alloc_stack_t();
  }
  return alloc_stack_tls;
}
#elif defined(TAU_USE_DTLS) && !defined(TAU_INTEL_COMPILER)
// thread local storage
static alloc_stack_t * tau_alloc_stack(void)
{
  static __declspec(thread) alloc_stack_t alloc_stack_tls;
  return &alloc_stack_tls;
}
#else
// worst case - array of flags, one for each thread.
static thread_local alloc_stack_t * stack_cache=0;
std::mutex allocStackVectorMutex;
static inline alloc_stack_t  * tau_alloc_stack(void)
{
  static vector <alloc_stack_t *> alloc_stack_vec;//[TAU_MAX_THREADS] = {NULL};
  if(stack_cache!=0){
    return stack_cache;
  }
  // Query local thread ID before acquiring allocStackVectorMutex: under
  // OpenMP without Pthreads, Tau_get_local_tid() may lazily register the
  // thread and start a top-level timer.
  int tid = Tau_get_local_tid();
  if (tid < 0) {
    tid = 0;
  }
  alloc_stack_t *stack = NULL;
  {
    std::lock_guard<std::mutex> guard(allocStackVectorMutex);
    size_t utid = static_cast<size_t>(tid);
    while (alloc_stack_vec.size() <= utid) {
      alloc_stack_vec.push_back(NULL);
    }
    if (alloc_stack_vec[utid] == NULL) {
      alloc_stack_vec[utid] = new alloc_stack_t();
    }
    stack = alloc_stack_vec[utid];
  }
  stack_cache = stack;
  return stack;
}
#endif


//////////////////////////////////////////////////////////////////////
// Start an object allocation region
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_start_class_allocation(const char * name, size_t size, int include_in_parent) {
  TauInternalFunctionGuard protects_this_function;
  alloc_stack_t * alloc_stack = tau_alloc_stack();
  if(include_in_parent) {
    for(alloc_stack_t::iterator it = alloc_stack->begin(); it != alloc_stack->end(); it++) {
        it->second = it->second + size;
    }
  }
  alloc_stack->push_back(std::make_pair(std::string(name), size));
}


//////////////////////////////////////////////////////////////////////
// Stop an object allocation region
//////////////////////////////////////////////////////////////////////
extern "C" void Tau_stop_class_allocation(const char * name, int record) {
  TauInternalFunctionGuard protects_this_function;
  alloc_stack_t * alloc_stack = tau_alloc_stack();
  const alloc_entry_t p = alloc_stack->back();
  std::string name_str(name);
  if(name_str != p.first) {
    std::cerr << "ERROR: Overlapping allocations. Found " << p.first << " but " << name << " expected." << std::endl;
    abort();
  }
  if(record) {
    Tau_track_mem_event_always(name, "alloc", p.second);
  }
  alloc_stack->pop_back();
  if(record) {
    if(alloc_stack->size() > 0) {
      std::string path = name_str;
      for(alloc_stack_t::iterator it = alloc_stack->begin(); it != alloc_stack->end(); it++) {
        path += " <= " + it->first;
      }
      Tau_track_mem_event_always(path.c_str(), "alloc", p.second);
    }
  }
}


#if 0

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"

#undef memchr
#undef memcmp

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
void * Tau_memcpy(void *dst, const void *src, size_t size, const char * filename, int lineno)
{
  return memcpy(dst, src, size);
}

#undef memmove
#undef memset

int strcasecmp(const char *s1, const char *s2);

int strncasecmp(const char *s1, const char *s2, size_t n);

char *index(const char *s, int c);

char *rindex(const char *s, int c);

char *stpcpy(char *dest, const char *src);

//char *strcat(char *dest, const char *src);
//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
char * Tau_strcat(char *dst, const char *src, const char * filename, int lineno)
{
  return strcat(dst, src);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
char * Tau_strncat(char *dst, const char *src, size_t size, const char * filename, int lineno)
{
  return strncat(dst, src, size);
}

char *strchr(const char *s, int c);


//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////

int __tau_strcmp(char const * s1, char const * s2)
{
  while (*s1 || *s2) {
    if (*s1 != *s2) return *s1 - *s2;
    ++s1, ++s2;
  }
  return 0;
}
int Tau_strcmp(char const * s1, char const * s2, const char * filename, int lineno)
{
  // Maybe do something with filename/lineno...
  Tau_global_incr_insideTAU();
  int retval = __tau_strcmp(s1, s2);
  Tau_global_decr_insideTAU();
  return retval;
}


int strcoll(const char *s1, const char *s2);

//char *strcpy(char *dest, const char *src);
//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
char * Tau_strcpy(char *dst, const char *src, const char * filename, int lineno)
{
  return strcpy(dst, src);
}

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
char * Tau_strncpy(char *dst, const char *src, size_t size, const char * filename, int lineno)
{
  return strncpy(dst, src, size);
}



size_t strcspn(const char *s, const char *reject);

//////////////////////////////////////////////////////////////////////
// TODO: Docs
//////////////////////////////////////////////////////////////////////
extern "C"
char * Tau_strdup(const char *str, const char * filename, int lineno)
{
  char * ptr;

  size_t size = strlen(str) + 1;

  Tau_global_incr_insideTAU();
  if (TauEnv_get_memdbg()) {
    TauAllocation * alloc = new TauAllocation;
    ptr = (char*)alloc->Allocate(size, 0, 0, filename, lineno);
    memcpy((void*)ptr, (void*)str, size);
  } else {
    ptr = strdup(str);
    Tau_track_memory_allocation((void*)ptr, size, filename, lineno);
  }
  Tau_global_decr_insideTAU();

  return ptr;
}

char *strfry(char *string);

size_t strlen(const char *s);

char *strncat(char *dest, const char *src, size_t n);

int strncmp(const char *s1, const char *s2, size_t n);

char *strncpy(char *dest, const char *src, size_t n);

char *strpbrk(const char *s, const char *accept);

char *strrchr(const char *s, int c);

char *strsep(char **stringp, const char *delim);

size_t strspn(const char *s, const char *accept);

char *strstr(const char *haystack, const char *needle);

char *strtok(char *s, const char *delim);

size_t strxfrm(char *dest, const char *src, size_t n);

#endif

/***************************************************************************
 * $RCSfile: TauMemory.cpp,v $   $Author: amorris $
 * $Revision: 1.33 $   $Date: 2010/01/27 00:47:51 $
 * TAU_VERSION_ID: $Id: TauMemory.cpp,v 1.33 2010/01/27 00:47:51 amorris Exp $
 ***************************************************************************/
