#ifndef TAU_WINDOWS
#include <Profile/Profiler.h>
#include <Profile/TauMmapMemMgr.h>
#include <Profile/TauSampling.h>

#include <stdio.h>

#include <sys/mman.h>
#include <sys/stat.h>

#include <vector>
#include <map>
#include <atomic>
#include <mutex>

#include <Profile/TauEnv.h>

#define TAU_MEMMGR_MAP_CREATION_FAILED -1
#define TAU_MEMMGR_MAX_MEMBLOCKS_REACHED -2

//#define USE_RECYCLER /* <-- This is causing memory corruption. Need to investigate! */
//#define DEBUG_ME  /* <-- use this to debug for memory leaks */

#ifdef TAU_DISABLE_MEM_MANAGER
#warning "WARNING! Disabling memory management will break sampling and signal handling."
#endif

struct TauMemMgrSummary
{
  int numBlocks=0;
  unsigned long totalAllocatedMemory=0;
};

struct TauMemMgrInfo
{
  unsigned long start;
  size_t size;
  unsigned long low;
  unsigned long high;
};

std::mutex& getMapMutex() {
    static std::mutex _mtx;
    return _mtx;
}

/* For "freeing" memory, we need to maintain a map of "queues"
 * for each thread.  The map will map from a "length" to a
 * queue of free blocks of that length. Each thread will have
 * its own map. The map and the queue require the custom allocator,
 * so this memory manager will eat its own dog food, so to speak.
 * We can't use a true "std::queue" class, because it doesn't
 * support custom allocators. But if we use a vector like a queue,
 * we can get custom allocator support. */

#ifdef USE_RECYCLER
typedef std::vector<void*, TauSignalSafeAllocator<void*> > __custom_vector_t;
typedef std::pair<const std::size_t, std::vector<void*> > __custom_pair_t;
typedef std::map<std::size_t, __custom_vector_t*, std::less<std::size_t>, TauSignalSafeAllocator<__custom_pair_t> > __custom_map_t;
#endif

struct TMMUnit
{
    TauMemMgrSummary memSummary;
    TauMemMgrInfo* memInfo;
#ifdef USE_RECYCLER
    __custom_map_t free_chunks;
#endif
};

struct TMMVector : public vector<TMMUnit*> {
    ~TMMVector() { Tau_destructor_trigger(); }
};

std::mutex TMMVectorMutex;
static TMMVector TMMList;

/* Per-thread TLS cache of the calling thread's TMMUnit*.
 * TMMUnit entries in TMMList are append-only and never moved or freed during
 * execution. Tau_MemMgr_malloc() is invoked from async EBS sampling signal
 * handlers (FunctionInfo::addPcSample), while normal threads may grow TMMList
 * via new/malloc under TMMVectorMutex. Caching the calling thread's own
 * TMMUnit* in TLS avoids TMMVectorMutex on every allocation and prevents
 * AB-BA deadlocks against glibc's malloc arena lock when SIGPROF interrupts
 * malloc/realloc/free. */
static thread_local TMMUnit *tlsTmmUnit = NULL;
static thread_local int tlsTmmTid = -1;

inline void checkTMMVector(int tid){
	while(TMMList.size()<=tid){
    //std::lock_guard<std::mutex> guard(TMMVectorMutex);
    TMMUnit* thread_TTM = new TMMUnit();
    thread_TTM->memInfo = (TauMemMgrInfo*) malloc(TauEnv_get_env_memmgr_max_memblocks()*sizeof(TauMemMgrInfo));
		TMMList.push_back(thread_TTM);
	}
}

static inline TMMUnit* getMemUnit(int tid, bool allow_alloc) {
  if (tid >= 0 && tlsTmmUnit != NULL && tlsTmmTid == tid) {
    return tlsTmmUnit;
  }
  const bool is_self = RtsLayer::isCurrentThread(tid);
  if (!allow_alloc) {
    TMMUnit *unit = NULL;
    {
      std::unique_lock<std::mutex> guard(TMMVectorMutex, std::try_to_lock);
      if (!guard.owns_lock() || tid < 0 || (size_t)tid >= TMMList.size()) {
        return NULL;
      }
      unit = TMMList[tid];
    }
    if (is_self && unit != NULL) {
      tlsTmmUnit = unit;
      tlsTmmTid = tid;
    }
    return unit;
  }
  TMMUnit *unit = NULL;
  {
    std::lock_guard<std::mutex> guard(TMMVectorMutex);
    checkTMMVector(tid);
    unit = TMMList[tid];
  }
  if (is_self && unit != NULL) {
    tlsTmmUnit = unit;
    tlsTmmTid = tid;
  }
  return unit;
}

inline void freeTMMVector(){
  int tid;
  for( tid=0; tid<TMMList.size(); tid++ )
	while(TMMList.size()<=tid){
		free(TMMList[tid]->memInfo);
	}
}

inline TauMemMgrSummary& getMemSummary(int tid){
    return getMemUnit(tid, true)->memSummary;
}
inline TauMemMgrInfo& getMemInfo(int tid,int block){
    return getMemUnit(tid, true)->memInfo[block];
}
inline int getMemSumSize(){
  std::lock_guard<std::mutex> guard(TMMVectorMutex);
	return TMMList.size();
}
#ifdef USE_RECYCLER
inline __custom_map_t& getFreeChunks(int tid){
    std::lock_guard<std::mutex> guard(TMMVectorMutex);
    checkTMMVector(tid);
    return TMMList[tid]->free_chunks;
}
#endif

bool finalized = false;

bool Tau_MemMgr_initIfNecessary(void)
{
  static bool initialized = false;
  // The double-check is to allow the race-condition on initialized
  //   without compromising performance and correctness.
  // This works for thread-safety. However, if signal-safety is
  //   desired, the memory manager *must* be initialized before
  //   any interrupt-based code attempts to use mmap or malloc
  //   for the first time! Right now, the correct place for this
  //   is sampling init.
  if (!initialized) {
    std::lock_guard<std::mutex> lck (getMapMutex());
    // check again, someone else might already have initialized by now.
    if (!initialized) {
      int maxThreads=getMemSumSize();
      for (int i = 0; i < maxThreads; i++) { //TODO: DYNATHREAD. This may be unnecessary since these are allocated on demand now.
        getMemSummary(i).numBlocks = 0;
        getMemSummary(i).totalAllocatedMemory = 0;
      }
      initialized = true;
    }
  }
  return true;
}

extern "C" void Tau_MemMgr_initThread(int tid)
{
#ifndef TAU_DISABLE_MEM_MANAGER
  Tau_MemMgr_initIfNecessary();
  (void)getMemUnit(tid, true);
#else
  (void)tid;
#endif
}

extern "C" void Tau_MemMgr_finalizeIfNecessary(void) {
  if (!finalized) {
    Tau_global_incr_insideTAU();
    std::lock_guard<std::mutex> lck (getMapMutex());
    // check again, someone else might already have initialized by now.
    if (!finalized) {
      freeTMMVector();
      finalized = true;
    }
    Tau_global_decr_insideTAU();
  }
}

static void *Tau_MemMgr_mmap_unit(TMMUnit *unit, size_t size)
{
  int prot, flags, fd;
  void *addr;

  // Always ensure the system is ready for the mmap call
  static bool initialized = Tau_MemMgr_initIfNecessary();
  TAU_UNUSED(initialized);

  prot = PROT_READ | PROT_WRITE;
  fd = -1;

#if defined(MAP_ANON)
  flags = MAP_PRIVATE | MAP_ANON;
#elif defined(MAP_ANONYMOUS)
  flags = MAP_PRIVATE | MAP_ANONYMOUS;
#else
  flags = MAP_PRIVATE;
  fd = open("/dev/zero", O_RDWR);
  if (fd < 0) {
    fprintf(stderr, "Tau_MemMgr_mmap: open /dev/null failed\n");
    return NULL;
  }
#endif

  addr = mmap(NULL, size, prot, flags, fd, 0);
  if (addr == MAP_FAILED) {
    if (!Tau_sampling_in_handler()) {
      fprintf(stderr, "Tau_MemMgr_mmap: mmap failed\n");
    }
    addr = NULL;
  } else {
    int numBlocks = unit->memSummary.numBlocks;
    unit->memInfo[numBlocks].start = (unsigned long)addr;
    unit->memInfo[numBlocks].size = size;
    unit->memInfo[numBlocks].low = (unsigned long)addr;
    unit->memInfo[numBlocks].high = (unsigned long)addr + size;
    unit->memSummary.numBlocks++;
    unit->memSummary.totalAllocatedMemory += size;
  }

  return addr;
}

void *Tau_MemMgr_mmap(int tid, size_t size)
{
  TMMUnit *unit = getMemUnit(tid, Tau_sampling_in_handler() == 0);
  if (unit == NULL) {
    return NULL;
  }
  return Tau_MemMgr_mmap_unit(unit, size);
}

static int Tau_MemMgr_findFit_unit(TMMUnit *unit, size_t size)
{
  int numBlocks = unit->memSummary.numBlocks;
  size_t blockSize = TAU_MEMMGR_DEFAULT_BLOCKSIZE;
  // If the request bigger than the default size.
  if (size > TAU_MEMMGR_DEFAULT_BLOCKSIZE) {
    blockSize = size;
  }

  // Hunt for an existing block with sufficient memory.
  for (int i = 0; i < numBlocks; i++) {
    if (unit->memInfo[i].high - unit->memInfo[i].low > size) {
      return i;
    }
  }

  // Didn't find any suitable block. Attempt to acquire a new one.
  if (numBlocks < TauEnv_get_env_memmgr_max_memblocks()) {
    if (!Tau_MemMgr_mmap_unit(unit, blockSize)) {
      return TAU_MEMMGR_MAP_CREATION_FAILED;
    }
    // return index to new block
    return unit->memSummary.numBlocks - 1;
  } else {
    return TAU_MEMMGR_MAX_MEMBLOCKS_REACHED;
  }
}

int Tau_MemMgr_findFit(int tid, size_t size)
{
  TMMUnit *unit = getMemUnit(tid, Tau_sampling_in_handler() == 0);
  if (unit == NULL) {
    return TAU_MEMMGR_MAP_CREATION_FAILED;
  }
  return Tau_MemMgr_findFit_unit(unit, size);
}

#ifdef USE_RECYCLER
void * Tau_MemMgr_recycle(int tid, size_t size)
{
    // does the map for this thread exist?
    // get the vector for this size
    __custom_vector_t * queue;
    std::lock_guard<std::mutex> lck (getMapMutex());
    __custom_map_t::const_iterator it = getFreeChunks(tid).find(size);

    // is this a new size that we haven't freed yet?
    if (it == getFreeChunks(tid).end()) {
        return NULL;
    } else {
        queue = (*it).second;
    }
    // Does this vector have a chunk for us to use?
    if (queue->empty()) {
        return NULL;
    }
    // there is a chunk! Recycle it!
    void * tmp = queue->back();
    queue->pop_back();
    return tmp;
}
#endif

void * Tau_MemMgr_malloc(int tid, size_t size)
{
/* In some cases, when not using sampling or signal handling, we
   want to disable the memory management altogether. */
#ifdef TAU_DISABLE_MEM_MANAGER
    void * ptr = malloc(size);
    memset(ptr, 0, size);
    return ptr;
#endif

  //printf("%d Allocating %d\n", tid, size); fflush(stdout);
  // Always ensure the system is ready for a malloc
  static bool initialized = Tau_MemMgr_initIfNecessary();
  TAU_UNUSED(initialized);

#ifdef USE_RECYCLER
  // can we recycle an old block?
  void * recycled = Tau_MemMgr_recycle(tid, size);
  if (recycled != NULL) {
    //printf("Recycling block of size %d at address %p\n", size, recycled);
    memset(recycled, 0, size);
    return recycled;
  }
#endif

  const bool in_signal_handler = (Tau_sampling_in_handler() != 0);
  TMMUnit *unit = getMemUnit(tid, !in_signal_handler);
  if (unit == NULL) {
    return NULL;
  }

  // Find (and attempt to create) a suitably sized memory block
  size_t myRequest = (size + (TAU_MEMMGR_ALIGN-1)) & ~(TAU_MEMMGR_ALIGN-1);
  int myBlock = Tau_MemMgr_findFit_unit(unit, myRequest);
  if (myBlock < 0) {
    // failure. Avoid stdio in async signal handler context; print once in
    // normal context to avoid flooding the console on pool exhaustion.
    if (!in_signal_handler) {
      static std::atomic<bool> warnedMmapFailed(false);
      static std::atomic<bool> warnedMaxBlocks(false);
      static std::atomic<bool> warnedUnknown(false);
      switch (myBlock) {
      case TAU_MEMMGR_MAP_CREATION_FAILED:
        if (!warnedMmapFailed.exchange(true, std::memory_order_relaxed)) {
          fprintf(stderr, "Tau_MemMgr_malloc: MMAP FAILED! (further occurrences omitted)\n");
        } else {
          TAU_VERBOSE("Tau_MemMgr_malloc: MMAP FAILED!\n");
        }
        break;
      case TAU_MEMMGR_MAX_MEMBLOCKS_REACHED:
        if (!warnedMaxBlocks.exchange(true, std::memory_order_relaxed)) {
          fprintf(stderr,
                  "Tau_MemMgr_malloc: MMAP MAX MEMBLOCKS REACHED! Current is %d, "
                  "increase environment variable TAU_MEMMGR_MAX_BLOCKS "
                  "(further occurrences omitted)\n",
                  TauEnv_get_env_memmgr_max_memblocks());
        } else {
          TAU_VERBOSE("Tau_MemMgr_malloc: MMAP MAX MEMBLOCKS REACHED! (current=%d)\n",
                      TauEnv_get_env_memmgr_max_memblocks());
        }
        break;
      default:
        if (!warnedUnknown.exchange(true, std::memory_order_relaxed)) {
          fprintf(stderr, "Tau_MemMgr_malloc: UNKNOWN ERROR! (further occurrences omitted)\n");
        } else {
          TAU_VERBOSE("Tau_MemMgr_malloc: UNKNOWN ERROR!\n");
        }
        break;
      }
    }
    return NULL;
  }

  // Use an atomic fetch-add to bump `low` so that a concurrent call from the
  // EBS SIGPROF signal handler (on the same thread) gets a distinct address
  // range.  Without this, both callers would read the same `low` and
  // memset() each other's live allocations, which is the root cause of the
  // NULL-key corruption seen in contextMap.  On x86-64 this compiles to a
  // single `lock xadd` instruction; overhead is negligible.
  TauMemMgrInfo& block = unit->memInfo[myBlock];
  unsigned long oldLow = __atomic_fetch_add(&block.low, myRequest, __ATOMIC_RELAXED);
  void * addr = (void *)((oldLow + (TAU_MEMMGR_ALIGN-1)) & ~(TAU_MEMMGR_ALIGN-1));

  TAU_ASSERT(addr != NULL, "Tau_MemMgr_malloc unexpectedly returning NULL!");

  //printf("Using new block of size %d at address %p\n", size, addr);
  memset(addr, 0, size);
  return addr;
}

void Tau_MemMgr_free(int tid, void *addr, size_t size)
{
/* In some cases, when not using sampling or signal handling, we
   want to disable the memory management altogether. */
#ifdef TAU_DISABLE_MEM_MANAGER
    free(addr);
    return;
#endif

    //printf("%d Freeing %p, size %d\n", tid, addr, size); fflush(stdout);
    // If we are shutting down, don't bother recycling - we are going
    // to have to free all this memory anyway, so keeping track of the
    // freed memory just allocates more memory...
    if (finalized || size == 0) return;
#ifdef USE_RECYCLER
    std::lock_guard<std::mutex> lck (getMapMutex());
    // get the vector for this size
    __custom_map_t::const_iterator it = getFreeChunks(tid).find(size);
    __custom_vector_t * queue;

    // is this a new size that we haven't freed yet?
    if (it == getFreeChunks(tid).end()) {
        // eat our own dog food.  Have to. Create the new vector...
        queue = (__custom_vector_t*)Tau_MemMgr_malloc(tid, sizeof(__custom_vector_t));
        // ...call its constructor...
        new(queue) __custom_vector_t();
        // ...and add the new vector into the map
        getFreeChunks(tid)[size] = queue;
    } else {
        queue = (*it).second;
    }
    // Add this address to the end of the vector
    queue->push_back(addr);
#endif
    return;
}

#else /* TAU_WINDOWS */
#include <stdlib.h>
extern "C" bool Tau_MemMgr_initIfNecessary(void) {
	return true;
}
extern "C" void Tau_MemMgr_initThread(int tid) {
	(void)tid;
}
extern "C" void Tau_MemMgr_finalizeIfNecessary(void) {
}
extern "C" void * Tau_MemMgr_malloc(int tid, size_t size) {
  return malloc(size);
}
extern "C" void Tau_MemMgr_free(int tid, void *addr, size_t size) {
  free(addr);
}
#endif
