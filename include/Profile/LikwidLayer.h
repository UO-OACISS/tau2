/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 1997-2006                                                  **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/****************************************************************************
**	File 		: LikwidLayer.h                                      **
**	Description 	: TAU Profiling Package			           **
**	Contact		: tau-team@cs.uoregon.edu 		 	   **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
****************************************************************************/

#ifndef _LIKWID_LAYER_H_
#define _LIKWID_LAYER_H_

#ifdef TAU_LIKWID
#include <mutex>
#include <vector>

struct LikwidThreadValue {
  int ThreadID=0;
  long long *CounterValues=0;
};


class LikwidLayer {
public:
  static int initializeLikwidLayer();//bool lock = true);
  static long long getSingleCounter(int tid);
  static long long *getAllCounters(int tid, int *numValues);
  static int addEvents(const char *name); 
  static int numCounters;
  static int counterList[TAU_MAX_COUNTERS];
  static int* cpus;
  static int* cpu_to_likwid_tid;  /* reverse map: Linux CPU# -> LIKWID thread index */
  static int gid;
  static int err;
  static bool likwidInitialized;
  static inline void SetThreadList(int tid, LikwidThreadValue* tv){
    if (tid < 0) return;
    std::lock_guard<std::mutex> guard(likwidVectorMutex);
    vector<LikwidThreadValue *> &list = TheThreadList();
    size_t utid = (size_t)tid;
    if (list.size() <= utid) {
      list.resize(utid + 1, NULL);
    }
    list[utid] = tv;
  }
  static inline LikwidThreadValue* GetThreadList(int tid){
    if (tid < 0) return NULL;
    std::lock_guard<std::mutex> guard(likwidVectorMutex);
    vector<LikwidThreadValue *> &list = TheThreadList();
    size_t utid = (size_t)tid;
    if (utid >= list.size()) return NULL;
    return list[utid];
  }
private:
  static int initializeSingleCounter();
  static int initializeThread(int tid);
  static double scalingFactor;
  static vector<LikwidThreadValue *> & TheThreadList();
  static std::mutex likwidVectorMutex;

};

#endif /* TAU_LIKWID */
#endif /* _LIKWID_LAYER_H_ */
