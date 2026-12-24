/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 1997-2006                                                  **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/****************************************************************************
**	File 		: PapiLayer.h                                      **
**	Description 	: TAU Profiling Package			           **
**	Contact		: tau-team@cs.uoregon.edu 		 	   **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
****************************************************************************/
#include <vector>
#ifndef _PAPI_LAYER_H_
#define _PAPI_LAYER_H_

#ifdef TAU_PAPI
#include <atomic>
#include <mutex>
#include <stdint.h>
#include <string.h>
// TODO Make this dynamically sized 
#ifndef TAU_PAPI_MAX_COMPONENTS
#define TAU_PAPI_MAX_COMPONENTS 16
#endif

#define MAX_PAPI_COUNTERS TAU_MAX_COUNTERS
/* 128-byte padding prevents false sharing on 64-byte x86_64/ARM64 lines
 * (including adjacent-line prefetchers) as well as 128-byte POWER and
 * Apple Silicon lines, without relying on alignas() on heap or static objects. */
#define TAU_PAPI_CACHELINE_PAD 128
using namespace std;
struct PapiThreadValue {
  /* Leading and trailing padding isolates readerActive and
   * CounterValuesStorage from adjacent heap allocations even under C++11 new
   * (which only guarantees 16-byte alignment). */
  char padBefore[TAU_PAPI_CACHELINE_PAD];
  /* Per-thread reader-active flag for the distributed PAPI reader-writer lock.
   * Written exclusively by the owning thread on getAllCounters() entry/exit so
   * concurrent readers never bounce a shared cache line; read by writers in
   * initializeThread() while draining active readers. */
  std::atomic<uint32_t> readerActive;
  char padAfterReader[TAU_PAPI_CACHELINE_PAD];
  int ThreadID;
  int EventSet[TAU_PAPI_MAX_COMPONENTS]; 
  int NumEvents[TAU_PAPI_MAX_COMPONENTS];
  long long *CounterValues;
  int Comp2Metric[TAU_PAPI_MAX_COMPONENTS][MAX_PAPI_COUNTERS];
  long long CounterValuesStorage[MAX_PAPI_COUNTERS];
  char padAfter[TAU_PAPI_CACHELINE_PAD];

  PapiThreadValue()
      : readerActive(0), ThreadID(0), CounterValues(CounterValuesStorage) {
    memset(EventSet, 0, sizeof(EventSet));
    memset(NumEvents, 0, sizeof(NumEvents));
    memset(Comp2Metric, 0, sizeof(Comp2Metric));
    memset(CounterValuesStorage, 0, sizeof(CounterValuesStorage));
  }
};


class PapiLayer {
public:
  static int initializePapiLayer(bool lock = true);
  static long long getSingleCounter(int tid);
  static long long *getAllCounters(int tid, int *numValues);
  static long long getWallClockTime(void);
  static long long getVirtualTime(void);
  static int reinitializePAPI(void);
  static int addCounter(char *name);
  static void setPapiInitialized(bool value); 
  static void triggerRAPLPowerEvents(bool in_signal_handler);
  static int numCounters;
  static int counterList[TAU_MAX_COUNTERS];
  static bool destroyed;
  inline static void setThreadValue(int tid, PapiThreadValue* tv){
    if (tid < 0) return;
    std::lock_guard<std::mutex> guard(papiVectorMutex);
    PapiThreadList &list = ThePapiThreadList();
    size_t tidSiz = (size_t)tid;
    if (list.size() <= tidSiz) {
      list.resize(tidSiz + 1, NULL);
    }
    list[tidSiz] = tv;
  }

  inline static PapiThreadValue* getThreadValue(int tid){
    if (destroyed || tid < 0) return NULL;
    std::lock_guard<std::mutex> guard(papiVectorMutex);
    PapiThreadList &list = ThePapiThreadList();
    size_t tidSiz = (size_t)tid;
    if (tidSiz >= list.size()) return NULL;
    return list[tidSiz];
  }

  static PapiThreadValue* getCachedThreadValue(int tid);
  static void setCachedThreadValue(int tid, PapiThreadValue* tv);
  static void invalidateThreadCaches(void);
  static void resetLockAfterFork(void);

private:
  static int initializeSingleCounter();
  static int initializeThread(int tid);
  static int initializePAPI(void);
  static int initializeAndCheckRAPL(int tid);
  static int initializeRAPL(int tid);
  static int initializePerfRAPL(int tid);
  static void checkDomain(int domain, char* domainstr);
  static void acquireWriteLock(void);
  static void releaseWriteLock(void);
  static std::atomic<bool> papiInitialized;
  static double scalingFactor;
  //static ThreadValue *ThreadList[TAU_MAX_THREADS];
  struct PapiThreadList : vector<PapiThreadValue*>{
     PapiThreadList(){
        //printf("Creating PapiThreadList at %p\n", this);
     }
    virtual ~PapiThreadList(){
        //printf("Destroying PapiThreadList at %p, with size %ld\n", this, this->size());
	destroyed=true;
        Tau_destructor_trigger();
    }
  };
  
  static PapiThreadList & ThePapiThreadList();
  static std::mutex papiVectorMutex;
};

#endif /* TAU_PAPI */
#endif /* _PAPI_LAYER_H_ */
