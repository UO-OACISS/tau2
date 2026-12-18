/****************************************************************************
**			TAU Portable Profiling Package			   **
**			http://www.cs.uoregon.edu/research/tau	           **
*****************************************************************************
**    Copyright 2010  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
****************************************************************************/
/****************************************************************************
**	File 		: TauSnapshot.cpp  				   **
**	Description 	: TAU Profiling Package				   **
**	Author		: Alan Morris					   **
**	Contact		: tau-bugs@cs.uoregon.edu               	   **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
**                                                                         **
**      Description     : This file contains all the Snapshot routines     **
**                                                                         **
****************************************************************************/

#include <Profiler.h>
#include <TauUtil.h>
#include <TauSnapshot.h>
#include <TauMetaData.h>
#include <TauMetrics.h>
#include <TauXML.h>
#include <TauUnify.h>
#include <cstring>
#include <mutex>
#include <vector>

using namespace std;
using namespace tau;

static int Tau_snapshot_writeSnapshot(const char *name, int to_buffer, int tid, bool close_file);
static int startNewSnapshotFile(char *threadid, int tid, int to_buffer);

// Leaf mutex serializing all reads, writes, and growth of the per-thread
// snapshot file and event-count vectors. Never acquires RtsLayer::LockDB(),
// so callers holding LockDB() can safely access snapshot state without
// self-deadlocking on non-recursive DB mutexes.
static std::mutex snapshotStateMutex;
struct SnapshotFileList : vector<Tau_util_outputDevice *>{
    SnapshotFileList (const SnapshotFileList&) = delete;
    SnapshotFileList& operator= (const SnapshotFileList&) = delete;
    SnapshotFileList(){
         //printf("Creating SnapshotFileList at %p\n", this);
      }
     virtual ~SnapshotFileList(){
         //printf("Destroying SnapshotFileList at %p, with size %ld\n", this, this->size());
         Tau_destructor_trigger();
     }
   };

// Static holder for snapshot file handles
static SnapshotFileList & Tau_snapshot_getFiles() {
  static SnapshotFileList snapshotFiles;
  return snapshotFiles;
}

static inline Tau_util_outputDevice * Tau_snapshot_GetFile(int tid){
  if (tid < 0) {
    return NULL;
  }
  SnapshotFileList & files = Tau_snapshot_getFiles();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (files.size() <= (size_t)tid) {
    files.resize((size_t)tid + 1, NULL);
  }
  return files[tid];
}
static inline void Tau_snapshot_SetFile(int tid, Tau_util_outputDevice * value){
  if (tid < 0) {
    return;
  }
  SnapshotFileList & files = Tau_snapshot_getFiles();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (files.size() <= (size_t)tid) {
    files.resize((size_t)tid + 1, NULL);
  }
  files[tid] = value;
}


static void writeEventXML(Tau_util_outputDevice *out, int id, FunctionInfo *fi) {
  Tau_util_output (out, "<event id=\"%d\"><name>", id);
  Tau_XML_writeString(out, fi->GetName());
  Tau_XML_writeString(out, " ");
  Tau_XML_writeString(out, fi->GetType());
  Tau_util_output (out, "</name><group>");
  Tau_XML_writeString(out, fi->GetAllGroups());
  Tau_util_output (out, "</group></event>\n");
  return;
}

static void writeUserEventXML(Tau_util_outputDevice *out, int id, TauUserEvent *ue) {
  Tau_util_output (out, "<userevent id=\"%d\"><name>", id);
  Tau_XML_writeString(out, ue->GetName().c_str());
  Tau_util_output (out, "</name></userevent>\n");
  return;
}





extern "C" int Tau_snapshot_initialization() {
  return 0;
}

extern "C" void Tau_snapshot_getBuffer(char *buf) {
  char *dst = buf;
  int totalThreads = RtsLayer::getTotalThreads();
  for (int tid = 0; tid < totalThreads; tid++) {
    Tau_util_outputDevice *out = Tau_snapshot_GetFile(tid);
    if (out != NULL && out->type == TAU_UTIL_OUTPUT_BUFFER && out->buffer != NULL && out->bufidx > 0) {
      memcpy(dst, out->buffer, (size_t)out->bufidx);
      dst += out->bufidx;
    }
  }
  *dst = '\0';
}

extern "C" int Tau_snapshot_getBufferLength() {
  int length = 0;
  int totalThreads = RtsLayer::getTotalThreads();
  for (int tid = 0; tid < totalThreads; tid++) {
    Tau_util_outputDevice *out = Tau_snapshot_GetFile(tid);
    if (out != NULL && out->type == TAU_UTIL_OUTPUT_BUFFER && out->bufidx > 0) {
      length += out->bufidx;
    }
  }
  return length;
}

// Static holder for snapshot event counts
struct snapshotEventCountList: vector<int>{
    snapshotEventCountList(){
        //printf("Creating snapshotEventCountList at %p\n", this);
    }
    virtual ~snapshotEventCountList(){
        //printf("Destroying snapshotEventCountList at %p, with size %ld\n", this, this->size());
        Tau_destructor_trigger();
    }
};
static snapshotEventCountList & Tau_snapshot_getEventCounts() {
  static snapshotEventCountList eventCounts;
  return eventCounts;
}

static inline int Tau_snapshot_getEventCount(int tid){
  if (tid < 0) {
    return 0;
  }
  snapshotEventCountList & counts = Tau_snapshot_getEventCounts();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (counts.size() <= (size_t)tid) {
    counts.resize((size_t)tid + 1, 0);
  }
  return counts[tid];
}
static inline void Tau_snapshot_setEventCount(int tid, int value){
  if (tid < 0) {
    return;
  }
  snapshotEventCountList & counts = Tau_snapshot_getEventCounts();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (counts.size() <= (size_t)tid) {
    counts.resize((size_t)tid + 1, 0);
  }
  counts[tid] = value;
}

// Static holder for snapshot user event counts
struct snapshotUserEventCountList: vector<int>{
    snapshotUserEventCountList(){
        //printf("Creating snapshotUserEventCountList at %p\n", this);
    }
    virtual ~snapshotUserEventCountList(){
        //printf("Destroying snapshotUserEventCountList at %p, with size %ld\n", this, this->size());
        Tau_destructor_trigger();
    }
};
static snapshotUserEventCountList & Tau_snapshot_getUserEventCounts() {
  static snapshotUserEventCountList userEventCounts;
  return userEventCounts;
}
static inline int Tau_snapshot_getUserEventCount(int tid){
  if (tid < 0) {
    return 0;
  }
  snapshotUserEventCountList & counts = Tau_snapshot_getUserEventCounts();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (counts.size() <= (size_t)tid) {
    counts.resize((size_t)tid + 1, 0);
  }
  return counts[tid];
}
static inline void Tau_snapshot_setUserEventCount(int tid, int value){
  if (tid < 0) {
    return;
  }
  snapshotUserEventCountList & counts = Tau_snapshot_getUserEventCounts();
  std::lock_guard<std::mutex> guard(snapshotStateMutex);
  if (counts.size() <= (size_t)tid) {
    counts.resize((size_t)tid + 1, 0);
  }
  counts[tid] = value;
}

extern "C" int Tau_snapshot_writeToBuffer(const char *name) {
  return Tau_snapshot_writeSnapshot(name, 1, RtsLayer::myThread(), false);
}


extern "C" int Tau_snapshot_writeIntermediate(const char *name) {
  TAU_PROFILE_TIMER(timer, "TAU_PROFILE_SNAPSHOT()", " ", TAU_IO);
  TAU_PROFILE_START(timer);
  
  Tau_snapshot_writeSnapshot(name, 0, RtsLayer::myThread(), false);
  
  TAU_PROFILE_STOP(timer);
  return 0;
}


extern "C" int Tau_snapshot_writeMetaDataBlock() {
  int tid = RtsLayer::myThread();
  int totalThreads = RtsLayer::getTotalThreads();
  //Tau_util_outputDevice *out = Tau_snapshot_getFiles()[tid];
  Tau_util_outputDevice *out = Tau_snapshot_GetFile(0);
  if (out == NULL) {
    return -1;
  }
  char threadid[4096];
  snprintf(threadid, sizeof(threadid),  "%d.%d.%d.%d", RtsLayer::myNode(), RtsLayer::myContext(), tid, RtsLayer::getPid());

  TAU_VERBOSE("tid=%d, totalThreads=%d\n", tid, totalThreads);

  // start of a profile block
  Tau_util_output (out, "<profile_xml>\n");
  
  // thread identifier
  Tau_util_output (out, "\n<thread id=\"%s\" node=\"%d\" context=\"%d\" thread=\"%d\">\n", 
	   threadid, RtsLayer::myNode(), RtsLayer::myContext(), tid);
  Tau_metadata_writeMetaData(out, tid);
  Tau_util_output (out, "</thread>\n");

  // end of profile block
  Tau_util_output (out, "</profile_xml>\n");
  return 0;
}



static int Tau_snapshot_writeSnapshot(const char *name, int to_buffer, int tid, bool close_file) {
  TauInternalFunctionGuard tau_internal_guard;
  int i, c;
  
  char threadid[4096];
  snprintf(threadid, sizeof(threadid),  "%d.%d.%d.%d", RtsLayer::myNode(), RtsLayer::myContext(), tid, RtsLayer::getPid());

  // Resolve lazy-init singletons before acquiring LockDB() so first-call
  // constructors never run while holding the non-recursive DB mutex.
  vector<FunctionInfo*> &funcDB = TheFunctionDB();
  AtomicEventDB &eventDB = TheEventDB();
  (void)Tau_snapshot_getFiles();
  (void)Tau_snapshot_getEventCounts();
  (void)Tau_snapshot_getUserEventCounts();
  
  struct DBLockGuard {
    DBLockGuard() { RtsLayer::LockDB(); }
    ~DBLockGuard() { RtsLayer::UnLockDB(); }
  } dbLock;
  int numFunc = funcDB.size();
  int numEvents = eventDB.size();

  Tau_util_outputDevice *out = Tau_snapshot_GetFile(tid);
  if (!out) {
    if (startNewSnapshotFile(threadid, tid, to_buffer) != 0) {
      return -1;
    }
    out = Tau_snapshot_GetFile(tid);
    if (!out) {
      return -1;
    }
  } else {
    Tau_util_output (out, "<profile_xml>\n");
  }
	 
  if (!TauEnv_get_summary_only()) {
    // write out new events since the last snapshot
    if (Tau_snapshot_getEventCount(tid) != numFunc) {
      Tau_util_output (out, "\n<definitions thread=\"%s\">\n", threadid);
      for (i=Tau_snapshot_getEventCount(tid); i < numFunc; i++) {
        FunctionInfo *fi = funcDB[i];
        writeEventXML(out, i, fi);
      }
      Tau_util_output (out, "</definitions>\n");
      Tau_snapshot_setEventCount(tid, numFunc);
    }

    // write out new user events since the last snapshot
    if ( Tau_snapshot_getUserEventCount(tid) != numEvents) {
      Tau_util_output (out, "\n<definitions thread=\"%s\">\n", threadid);
      for (i= Tau_snapshot_getUserEventCount(tid); i < numEvents; i++) {
        TauUserEvent *ue = eventDB[i];
        writeUserEventXML(out, i, ue);
      }
      Tau_util_output (out, "</definitions>\n");
      Tau_snapshot_setUserEventCount(tid, numEvents);
    }

    // now write the actual profile data for this snapshot
    Tau_util_output (out, "\n<profile thread=\"%s\">\n", threadid);
    Tau_util_output (out, "<name>");
    Tau_XML_writeString(out, name);
    Tau_util_output (out, "</name>\n");

#ifdef TAU_WINDOWS
    Tau_util_output (out, "<timestamp>%I64d</timestamp>\n", TauMetrics_getTimeOfDay());
#else
    Tau_util_output (out, "<timestamp>%lld</timestamp>\n", TauMetrics_getTimeOfDay());
#endif

    char metricList[4096];
    char *loc = metricList;
    for (c=0; c<Tau_Global_numCounters; c++) {
        loc += sprintf (loc,"%d ", c);
    }
    Tau_util_output (out, "<interval_data metrics=\"%s\">\n", metricList);

    TauProfiler_updateIntermediateStatistics(tid);

    for (i=0; i < numFunc; i++) {
      FunctionInfo *fi = funcDB[i];

      if (fi->GetCalls(tid) > 0) {
        // get currently stored values
        double *incltime = fi->getDumpInclusiveValues(tid);
        double *excltime = fi->getDumpExclusiveValues(tid);
        Tau_util_output (out, "%d %ld %ld ", i, fi->GetCalls(tid), fi->GetSubrs(tid));
        for (c=0; c<Tau_Global_numCounters; c++) {
          Tau_util_output (out, "%.16G %.16G ", excltime[c], incltime[c]);
        }
        Tau_util_output (out, "\n");
      }
    }
    Tau_util_output (out, "</interval_data>\n");


    // now write the user events
    Tau_util_output (out, "<atomic_data>\n");
    for (i=0; i < numEvents; i++) {
      TauUserEvent *ue = eventDB[i];
      if (ue->GetNumEvents(tid) > 0) {
        Tau_util_output (out, "%d %ld %.16G %.16G %.16G %.16G\n", 
          i, ue->GetNumEvents(tid), ue->GetMax(tid),
          ue->GetMin(tid), ue->GetMean(tid), ue->GetSumSqr(tid));
      }
    }
    Tau_util_output (out, "</atomic_data>\n");

    Tau_util_output (out, "</profile>\n");
    Tau_util_output (out, "\n</profile_xml>\n");
  }

  // Close and clear the file device under LockDB() so repeated final dumps or
  // concurrent thread teardown cannot double-close FILE* or write after close.
  if (close_file && out->type == TAU_UTIL_OUTPUT_FILE) {
    if (out->fp != NULL) {
      fclose(out->fp);
      out->fp = NULL;
    }
    Tau_snapshot_SetFile(tid, NULL);
    Tau_snapshot_setEventCount(tid, 0);
    Tau_snapshot_setUserEventCount(tid, 0);
    free(out);
  }

  return 0;
}

#ifdef TAU_UNIFY
int Tau_snapshot_writeUnifiedBuffer(int tid) {
  TauInternalFunctionGuard tau_internal_guard;
  int c;
  
  char threadid[4096];
  snprintf(threadid, sizeof(threadid),  "%d.%d.%d.%d", RtsLayer::myNode(), RtsLayer::myContext(), tid, RtsLayer::getPid());

  // Resolve lazy-init singletons before acquiring LockDB().
  vector<FunctionInfo*> &funcDB = TheFunctionDB();
  AtomicEventDB &eventDB = TheEventDB();
  (void)Tau_snapshot_getFiles();
  (void)Tau_snapshot_getEventCounts();
  (void)Tau_snapshot_getUserEventCounts();
  
  struct DBLockGuard {
    DBLockGuard() { RtsLayer::LockDB(); }
    ~DBLockGuard() { RtsLayer::UnLockDB(); }
  } dbLock;

  Tau_util_outputDevice *out = Tau_snapshot_GetFile(tid);
  if (!out) {
    int to_buffer=1;
    if (startNewSnapshotFile(threadid, tid, to_buffer) != 0) {
      return -1;
    }
    out = Tau_snapshot_GetFile(tid);
    if (!out) {
      return -1;
    }
  } else {
    Tau_util_output (out, "<profile_xml>\n");
  }
   
   Tau_unify_object_t *functionUnifier, *atomicUnifier;
   functionUnifier = Tau_unify_getFunctionUnifier();
   atomicUnifier = Tau_unify_getAtomicUnifier();

   // create a reverse mapping, not strictly necessary, but it makes things easier
   int *globalmap = (int*)TAU_UTIL_MALLOC(functionUnifier->globalNumItems * sizeof(int));
   for (int i=0; i<functionUnifier->globalNumItems; i++) { // initialize all to -1
     globalmap[i] = -1; // -1 indicates that the event did not occur for this rank
   }
   for (int i=0; i<functionUnifier->localNumItems; i++) {
     globalmap[functionUnifier->mapping[i]] = i; // set reverse mapping
   }

   TauProfiler_updateIntermediateStatistics(tid);

   if (TauEnv_get_summary_only()) { /* skip event unification. */
     free(globalmap);
     return 0;
   }

   // now write the actual profile data for this snapshot
   Tau_util_output (out, "\n<profile thread=\"%s\">\n", threadid);

#ifdef TAU_WINDOWS
   Tau_util_output (out, "<timestamp>%I64d</timestamp>\n", TauMetrics_getTimeOfDay());
#else
   Tau_util_output (out, "<timestamp>%lld</timestamp>\n", TauMetrics_getTimeOfDay());
#endif

   char metricList[4096];
   char *loc = metricList;
   for (c=0; c<Tau_Global_numCounters; c++) {
       loc += sprintf (loc,"%d ", c);
   }
   Tau_util_output (out, "<interval_data metrics=\"%s\">\n", metricList);

  // the global number of events
  int numItems = functionUnifier->globalNumItems;

  for (int e=0; e<numItems; e++) { // for each event
    if (globalmap[e] != -1) { // if it occurred in our rank
      
      int local_index = functionUnifier->sortMap[globalmap[e]];
      FunctionInfo *fi = funcDB[local_index];
      if (fi->GetCalls(tid) > 0) {
      
      // get currently stored values
			double *incltime, *excltime;
			if (tid == 0)
			{
				incltime = fi->getDumpInclusiveValues(tid);
				excltime = fi->getDumpExclusiveValues(tid);
     	}
			else
			{
				incltime = fi->GetInclTime(tid);
				excltime = fi->GetExclTime(tid);
			}
      Tau_util_output (out, "%d %ld %ld ", e, fi->GetCalls(tid), fi->GetSubrs(tid));
      for (c=0; c<Tau_Global_numCounters; c++) {
	Tau_util_output (out, "%.16G %.16G ", excltime[c], incltime[c]);
      }
      Tau_util_output (out, "\n");
	  }
    }
  }
  
  Tau_util_output (out, "</interval_data>\n");

  free (globalmap);
  // create a reverse mapping, not strictly necessary, but it makes things easier
  globalmap = (int*)TAU_UTIL_MALLOC(atomicUnifier->globalNumItems * sizeof(int));
  for (int i=0; i<atomicUnifier->globalNumItems; i++) { // initialize all to -1
    globalmap[i] = -1; // -1 indicates that the event did not occur for this rank
  }
  for (int i=0; i<atomicUnifier->localNumItems; i++) {
    globalmap[atomicUnifier->mapping[i]] = i; // set reverse mapping
  }
  numItems = atomicUnifier->globalNumItems;


   // now write the user events
   Tau_util_output (out, "<atomic_data>\n");
   for (int e=0; e<numItems; e++) { // for each event
     if (globalmap[e] != -1) { // if it occurred in our rank
       int local_index = atomicUnifier->sortMap[globalmap[e]];
       TauUserEvent *ue = eventDB[local_index];
           Tau_util_output (out, "%d %ld %.16G %.16G %.16G %.16G\n", 
			    e, ue->GetNumEvents(tid), ue->GetMax(tid),
			    ue->GetMin(tid), ue->GetMean(tid), ue->GetSumSqr(tid));
     }
   }
   free(globalmap);
   Tau_util_output (out, "</atomic_data>\n");

   Tau_util_output (out, "</profile>\n");
   Tau_util_output (out, "\n</profile_xml>\n");

   return 0;
}
#endif /* TAU_UNIFY */


static int startNewSnapshotFile(char *threadid, int tid, int to_buffer) {
  const char *profiledir = TauEnv_get_profiledir();
  
  Tau_util_outputDevice *out = (Tau_util_outputDevice*) calloc (1, sizeof(Tau_util_outputDevice));
  if (out == NULL) {
    return -1;
  }

  if (to_buffer == 1) {
    out->type = TAU_UTIL_OUTPUT_BUFFER;
    out->bufidx = 0;
    out->buflen = TAU_UTIL_INITIAL_BUFFER;
    out->buffer = (char *) malloc (out->buflen);
    if (out->buffer == NULL) {
      free(out);
      return -1;
    }
    out->buffer[0] = '\0';
  } else {

    char filename[4096];
    snprintf (filename, sizeof(filename), "%s/snapshot.%d.%d.%d", profiledir, 
	     RtsLayer::myNode(), RtsLayer::myContext(), tid);
    FILE *fp;

    char cwd[1024];
    char *tst = getcwd(cwd, 1024);
	if (tst == NULL) {
      char errormsg[4096];
      snprintf(errormsg, sizeof(errormsg), "Error: Could not get current working directory");
      perror(errormsg);
      free(out);
      return -1;
	}
    TAU_VERBOSE("TAU: Opening Snapshot File %s, cwd = %s\n", filename, cwd);

    if ((fp = fopen (filename, "w+")) == NULL) {
      char errormsg[4196];
      snprintf(errormsg, sizeof(errormsg), "Error: Could not create %s",filename);
      perror(errormsg);
      free(out);
      return -1;
    }
    out->type = TAU_UTIL_OUTPUT_FILE;
    out->fp = fp;
  }
    
  // assign it back to the global structure for this thread
  Tau_snapshot_SetFile(tid, out);
	
  if (TauEnv_get_summary_only()) { /* skip thread id for summary */
		return 0;
	}

  // start of a profile block
  Tau_util_output (out, "<profile_xml>\n");
  
  // thread identifier
  Tau_util_output (out, "\n<thread id=\"%s\" node=\"%d\" context=\"%d\" thread=\"%d\">\n", 
	   threadid, RtsLayer::myNode(), RtsLayer::myContext(), tid);
  Tau_metadata_writeMetaData(out, tid);
  Tau_util_output (out, "</thread>\n");
  
  // definition block
  Tau_util_output (out, "\n<definitions thread=\"%s\">\n", threadid);
  
  for (int i=0; i<Tau_Global_numCounters; i++) {
      const char *tmpChar = RtsLayer::getCounterName(i);
      Tau_util_output (out, "<metric id=\"%d\">", i);
      Tau_XML_writeTag(out, "name", tmpChar, true);
      Tau_XML_writeTag(out, "units", "unknown", true);
      Tau_util_output (out, "</metric>\n");
  }

  // set the counts to zero
  Tau_snapshot_setEventCount(tid, 0);
  Tau_snapshot_setUserEventCount(tid, 0);

  Tau_util_output (out, "</definitions>\n");
  return 0;
}



extern "C" int Tau_snapshot_writeFinal_thread(const char *name, int tid) {
  TauInternalFunctionGuard tau_internal_guard;
  Tau_util_outputDevice *out = Tau_snapshot_GetFile(tid);
  int haveWrittenSnapshot = (out != NULL);

  if (haveWrittenSnapshot || (TauEnv_get_profile_format() == TAU_FORMAT_SNAPSHOT)) {
    return Tau_snapshot_writeSnapshot(name, 0, tid, true);
  }
  return 0;
}

extern "C" int Tau_snapshot_writeFinal(const char *name) {
  return Tau_snapshot_writeFinal_thread(name, RtsLayer::myThread());
}
