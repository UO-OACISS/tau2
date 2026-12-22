/****************************************************************************
**			TAU Portable Profiling Package                     **
**			http://www.cs.uoregon.edu/research/tau             **
*****************************************************************************
**    Copyright 2009-2017  						   	   **
**    Department of Computer and Information Science, University of Oregon **
**    Advanced Computing Laboratory, Los Alamos National Laboratory        **
**    Forschungszentrum Juelich                                            **
****************************************************************************/
/****************************************************************************
**	File 		: TracerOTF2.cpp 			        	   **
**	Description 	: TAU Tracing for native OTF2 generation			   **
**  Author      : Nicholas Chaimov
**	Contact		: tau-bugs@cs.uoregon.edu               	   **
**	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
**                                                                         **
**      Description     : TAU Tracing                                      **
**                                                                         **
****************************************************************************/

//#define TAU_OTF2_DEBUG

#define __STDC_FORMAT_MACROS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <fcntl.h>
#include <signal.h>
#include <time.h>
#include <inttypes.h>
#include <sys/stat.h>
#include <dirent.h>

#include <tau_internal.h>
#include <Profile/Profiler.h>
#include <Profile/TauEnv.h>
#include <Profile/TauTrace.h>
#include <Profile/TauTraceOTF2.h>
#include <Profile/TauMetrics.h>
#include <Profile/TauCollectives.h>
#include <Profile/UserEvent.h>
#include <Profile/TauMetaData.h>

#include <iostream>
#include <sstream>
#include <map>
#include <set>
#include <vector>
#include <utility>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>

#include <otf2/otf2.h>
#if defined(TAU_OPENMP) || defined(PTHREADS)
#include <otf2/OTF2_Pthread_Locks.h>
#endif

#ifdef TAU_INCLUDE_MPI_H_HEADER
#ifdef TAU_MPI
#include <mpi.h>
#endif
#endif /* TAU_INCLUDE_MPI_H_HEADER */

#ifdef TAU_CUPTI
#include <Profile/CuptiLayer.h>
#endif //TAU_CUPTI

#define OTF2_EC(call) { \
    OTF2_ErrorCode ec = call; \
    if (ec != OTF2_SUCCESS) { \
        printf("TAU: OTF2 Error (%s:%d): %s, %s\n", __FILE__, __LINE__, OTF2_Error_GetName(ec), OTF2_Error_GetDescription (ec)); \
        abort(); \
    } \
}

#define OTF2_EC2(call) { \
    OTF2_ErrorCode ec = call; \
    if (ec != OTF2_SUCCESS) { \
        printf("TAU: OTF2 Error (%s:%d): %s, %s\n", __FILE__, __LINE__, OTF2_Error_GetName(ec), OTF2_Error_GetDescription (ec)); \
		printf("Prevous: %d, %lu tid = %d\n", getPreviousType(tid), getPreviousTS(tid), tid); \
        abort(); \
    } \
}

using namespace std;
using namespace tau;

static const uint64_t TAU_OTF2_CLOCK_RES = 1000000;

// ID numbers for global OTF2 definition records
static const int TAU_OTF2_COMM_WORLD = 0;
static const int TAU_OTF2_COMM_FIRST_AVAILABLE = 1;

static const int TAU_OTF2_GROUP_LOCS = 0;
static const int TAU_OTF2_GROUP_WORLD = 1;
static const int TAU_OTF2_GROUP_FIRST_AVAILABLE = 2;

static const int TAU_OTF2_COMM_WIN = 0;
static const int TAU_OTF2_WIN_FIRST_AVAILABLE=1;

// 128-byte padding prevents false sharing on 64-byte x86_64/ARM64 cache lines
// (including adjacent-line prefetchers) as well as 128-byte POWER and Apple
// Silicon cache lines without relying on alignas() on heap or static objects.
#define TAU_OTF2_CACHELINE_PAD 128

// Lifecycle flags are written on thread 0 during init/shutdown/close and read
// concurrently by worker threads in event-recording paths.
static std::atomic<bool> otf2_initialized(false);
static std::atomic<bool> otf2_comms_shutdown(false);
static std::atomic<bool> otf2_flushing_at_exit(false);
static std::atomic<bool> otf2_finished(false);
static std::atomic<bool> otf2_disable(false);
// Monotonically incremented when an archive is opened, uninitialized, or closed
// so per-thread cached OTF2_EvtWriter pointers invalidate without cross-thread
// writes to otf2_thread_data.
static std::atomic<uint64_t> otf2_archive_gen(0);
static std::mutex otf2_init_mutex;
static bool otf2_win_created = false;
static bool otf2_shmem_init = false;
static OTF2_Archive * otf2_archive = NULL;

// Time of first event recorded
static std::atomic<uint64_t> start_time(0);
// Time of last event recorded
static uint64_t end_time = 0;
// Type, Time of previous event
//static int previous_type[TAU_MAX_THREADS] = {0};

static uint64_t global_start_time = 0;

struct temp_buffer_entry {
    long int ev;   // Function ID
    x_uint64 ts;   // Timestamp
    x_int64 par;  // Parameter value (1=Enter, -1=Leave)
    int kind;

    temp_buffer_entry(x_uint64 ev, x_uint64 ts, x_uint64 par, int kind)
        : ev(ev), ts(ts), par(par), kind(kind) {};
};

// Temporary buffer for events prior to initialization
// pair.first = FunctionId
// pair.second = timestamp
//static vector<temp_buffer_entry> * temp_buffers[TAU_MAX_THREADS] = {0};
//static bool buffers_written[TAU_MAX_THREADS] = {0};

typedef pair<pair<int,int>,int> rma_win_triple_t;
typedef map<rma_win_triple_t,uint64_t> rma_win_map_t;

//static rma_win_map_t * local_rma_win_maps[TAU_MAX_THREADS];
//static uint64_t next_rma_win[TAU_MAX_THREADS];

struct otf2_thread_data {
    // Leading and trailing padding isolates each thread's hot event-recording
    // state (cached OTF2_EvtWriter, previous_ts, previous_type) from adjacent
    // heap allocations even under C++11 new (16-byte alignment).
    char padBefore[TAU_OTF2_CACHELINE_PAD];
    OTF2_EvtWriter * evt_writer;
    OTF2_LocationRef evt_writer_loc;
    uint64_t evt_writer_gen;
    uint64_t previous_ts;
    int previous_type;
    bool buffers_written;
    vector<temp_buffer_entry> * temp_buffers;
    uint64_t next_rma_win;
    rma_win_map_t * local_rma_win_maps;
    char padAfter[TAU_OTF2_CACHELINE_PAD];

    otf2_thread_data()
        : evt_writer(NULL),
          evt_writer_loc(OTF2_UNDEFINED_LOCATION),
          evt_writer_gen(0),
          previous_ts(0),
          previous_type(0),
          buffers_written(false),
          temp_buffers(NULL),
          next_rma_win(0),
          local_rma_win_maps(NULL) {}
};

struct OTF2ThreadList : vector<otf2_thread_data *>{
    OTF2ThreadList (const OTF2ThreadList&) = delete;
    OTF2ThreadList& operator= (const OTF2ThreadList&) = delete;
    OTF2ThreadList(){
         //printf("Creating OTF2ThreadList at %p\n", this);
         reserve(64); // performance hint; correctness is via TLS cache below
      }
     virtual ~OTF2ThreadList(){
         //printf("Destroying OTF2ThreadList at %p, with size %ld\n", this, this->size());
         Tau_destructor_trigger();
     }
   };

// Static holder for snapshot file handles
static OTF2ThreadList & Tau_otf2_getThreadData() {
  static OTF2ThreadList otf2ThreadList;
  //TAU_VERBOSE("Tau_otf2_getThreadData() end: out=%p\n", &Tau_otf2_getThreadData);
  return otf2ThreadList;
}

// Single-entry thread-local cache of the most recently accessed
// otf2_thread_data*.  Entries in OTF2ThreadList are heap-allocated and never
// freed or moved, so cached pointers stay valid for process lifetime.
// Zero-initialized (.tbss) with no dynamic TLS guard, and updated when tid
// changes (e.g., after thread registration or when flushing GPU fake threads).
struct Otf2ThreadCache {
    int tid;
    otf2_thread_data* data;
};
static thread_local Otf2ThreadCache tls_otf2_cache = { 0, NULL };

static otf2_thread_data* getOtf2ThreadData(int tid) {
    if (tid < 0) {
        tid = 0;
    }
    Otf2ThreadCache& cache = tls_otf2_cache;
    if (cache.data != NULL && cache.tid == tid) {
        return cache.data;
    }
    // Resolve lazy-init singleton before LockDB() (non-recursive).
    OTF2ThreadList& v = Tau_otf2_getThreadData();
    // Slow path: lock, grow the vector if needed, then return the entry.
    // The shared vector is never read without the lock held, so no
    // reallocation race is possible regardless of vector capacity.
    RtsLayer::LockDB();
    if ((int)v.size() <= tid) {
        v.reserve((tid + 1) * 2);
        while ((int)v.size() <= tid) {
            v.push_back(new otf2_thread_data());
        }
    }
    otf2_thread_data* data = v[tid];
    RtsLayer::UnLockDB();
    cache.data = NULL;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    cache.tid = tid;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    cache.data = data;
    return data;
}

// Return the OTF2_EvtWriter for (td, loc), caching it in td for the active
// archive generation so steady-state event recording avoids
// OTF2_Archive_GetEvtWriter()'s global archive mutex and linked-list scan.
// Callers must have observed otf2_initialized == true with acquire semantics
// before calling, which synchronizes with otf2_archive_gen increments in
// TauTraceOTF2InitTS().
static inline OTF2_EvtWriter* getCachedEvtWriter(otf2_thread_data* td, OTF2_LocationRef loc) {
    const uint64_t gen = otf2_archive_gen.load(std::memory_order_relaxed);
    if (td->evt_writer != NULL && td->evt_writer_loc == loc && td->evt_writer_gen == gen) {
        return td->evt_writer;
    }
    OTF2_EvtWriter* writer = OTF2_Archive_GetEvtWriter(otf2_archive, loc);
    if (writer != NULL) {
        td->evt_writer = writer;
        td->evt_writer_loc = loc;
        td->evt_writer_gen = gen;
    }
    return writer;
}

static inline int getPreviousType(int tid){
	return getOtf2ThreadData(tid)->previous_type;
}
static inline void setPreviousType(int tid, int value){
	getOtf2ThreadData(tid)->previous_type = value;
}
static inline uint64_t getPreviousTS(int tid){
	return getOtf2ThreadData(tid)->previous_ts;
}
static inline void setPreviousTS(int tid, uint64_t value){
	getOtf2ThreadData(tid)->previous_ts = value;
}

static inline bool getBuffersWritten(int tid){
	return getOtf2ThreadData(tid)->buffers_written;
}
static inline void setBuffersWritten(int tid, bool value){
	getOtf2ThreadData(tid)->buffers_written = value;
}

static inline vector<temp_buffer_entry>*& getTempBuffer(int tid){
    return getOtf2ThreadData(tid)->temp_buffers;
}

static inline rma_win_map_t * getLocalRMAWinMaps(int tid){
	return getOtf2ThreadData(tid)->local_rma_win_maps;
}
static inline void setLocalRMAWinMaps(int tid, rma_win_map_t * value){
	getOtf2ThreadData(tid)->local_rma_win_maps = value;
}
static inline uint64_t getNextRMAWin(int tid){
	return getOtf2ThreadData(tid)->next_rma_win;
}
static inline void setNextRMAWin(int tid, uint64_t value){
	getOtf2ThreadData(tid)->next_rma_win = value;
}

// For unification data
static int * num_locations = NULL;
static uint64_t * num_events_written = NULL;
static int * num_regions = NULL;
static int * region_db_sizes = NULL;
static char * region_names = NULL;
static int * group_db_sizes = NULL;
static char * global_group_names = NULL;
static int * num_metrics = NULL;
static int * metric_db_sizes = NULL;
static char * metric_names = NULL;
static uint64_t * num_rma_wins = NULL;
static int * rma_win_data = NULL;
static int * master_rma_win_data = NULL;
static uint64_t master_rma_win_data_size;

// Unification sets the global_region_map on every rank
typedef map<string,uint64_t> region_map_t;
static region_map_t global_region_map;

typedef map<string,set<string> > group_map_t;
static group_map_t global_group_map;

typedef map<string,uint64_t> otf_metric_map_t;
static otf_metric_map_t global_metric_map;

typedef map<string,uint32_t> metric_param_map_t;
static metric_param_map_t global_metric_param_map;

typedef set<uint64_t> metrics_seen_t;
static metrics_seen_t metrics_seen;

static rma_win_map_t rma_win_map;
static uint64_t total_rma_wins;

static rma_win_triple_t make_triple(const int x, const int y, const int z) {
    return pair<pair<int,int>,int>(pair<int,int>(x, y), z);
}

extern "C" x_uint64 TauTraceGetTimeStamp(int tid);
extern "C" int tau_totalnodes(int set_or_get, int value);
extern "C" void finalizeCallSites_if_necessary();
extern "C" void Tau_ompt_resolve_callsite(FunctionInfo &fi, char * resolved_address);

// Helper functions
/*
static inline OTF2_LocationRef my_location_offset() {
    const int64_t myNode = RtsLayer::myNode();
    const int64_t myThread = RtsLayer::myThread();
    int totNodes=tau_totalnodes(0,0);
    //printf("Max Nodes: %d\n",totNodes);
    return myNode == -1 ? 0 : (myThread * tau_totalnodes(0,0));//(myNode * TAU_MAX_THREADS);//TODO: DYNATHREAD
}
*/
static inline OTF2_LocationRef my_real_location( int64_t myNode, int64_t myThread ) {
     //const int64_t myNode = RtsLayer::myNode();
     //const int64_t myThread = RtsLayer::myThread();
     //printf("OTF2 Location: myNode: %ld, myThread: %ld, global: %ld\n",myNode,myThread, myNode==-1 ? myThread : (myThread * tau_totalnodes(0,0)) + myNode);
     //return myNode == -1 ? myThread : (myThread * tau_totalnodes(0,0)) + myNode; //(myNode * TAU_MAX_THREADS) + myThread;
     //return myNode == -1 ? myThread : ((myNode+myThread-2)*(myNode+myThread-1)/2)+myNode;
     //Generate unique location id using Szudzik's pairing function
     if(myNode == -1) return myThread;
     if(myNode>=myThread)
       return myNode*myNode+myNode+myThread;
     else
       return myNode+myThread*myThread;

 }


static inline OTF2_LocationRef my_location() {
    const int64_t myNode = RtsLayer::myNode();
    const int64_t myThread = RtsLayer::myThread();
    return my_real_location(myNode,myThread);//myNode == -1 ? myThread : (myThread * tau_totalnodes(0,0)) + myNode; //(myNode * TAU_MAX_THREADS) + myThread;
}

static inline uint32_t my_node() {
    const int myRtsNode = RtsLayer::myNode();
    const uint32_t my_node = myRtsNode == -1 ? 0 : myRtsNode;
    return my_node;
}

template<class TContainer>
static bool begins_with(const TContainer& input, const TContainer& match)
{
    return input.size() >= match.size()
        && equal(match.begin(), match.end(), input.begin());
}

// Needed in case we get an event before metrics are initialized
void metric_read_gettimeofday(int tid, int idx, double values[]);

static inline x_uint64 fix_zero_timestamp(x_uint64 my_ts, int tid) {
  // Validate that the timestamp is non-zero.  Can happen during startup, before
  // the metrics are ready.
  if (my_ts == 0ULL) {
    double tmpTime[1];
    metric_read_gettimeofday(tid, 0, tmpTime);
    my_ts = (x_uint64)(tmpTime[0]);
    // if so, the start time is possibly wrong, too.
    if (start_time.load(std::memory_order_relaxed) == 0) {
      uint64_t expected = 0;
      if (start_time.compare_exchange_strong(expected, my_ts, std::memory_order_relaxed)) {
        printf("Fixing Start! %" PRIu64 " = %llu\n", expected, my_ts);
      }
    }
  }
  return my_ts;
}


// Collective Callbacks -- GetSize and GetRank are mandatory
// others are only needed when using SION substrate

static OTF2_CallbackCode tau_collectives_get_size(void*                   userData,
                                                  OTF2_CollectiveContext* commContext,
                                                  uint32_t*               size )
{
  if(TauEnv_get_set_node()>-1){
    *size = 1;
    return OTF2_CALLBACK_SUCCESS;
  }

  *size = TauCollectives_get_size((TauCollectives_Group*) commContext);
  return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode tau_collectives_get_rank(void*                   userData,
                                                  OTF2_CollectiveContext* commContext,
                                                  uint32_t*               rank )
{
  *rank = my_node();
  return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_barrier( void*                   userData,
                              OTF2_CollectiveContext* commContext )
{

    if(TauEnv_get_set_node()==-1){
    TauCollectives_Barrier((TauCollectives_Group*) commContext );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_bcast( void*                   userData,
                            OTF2_CollectiveContext* commContext,
                            void*                   data,
                            uint32_t                numberElements,
                            OTF2_Type               type,
                            uint32_t                root )
{
    if(TauEnv_get_set_node()==-1){
    TauCollectives_Bcast( ( TauCollectives_Group* )commContext,
                           data,
                           numberElements,
                           TauCollectives_get_type( type ),
                           root );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_gather( void*                   userData,
                             OTF2_CollectiveContext* commContext,
                             const void*             inData,
                             void*                   outData,
                             uint32_t                numberElements,
                             OTF2_Type               type,
                             uint32_t                root )
{
    if(TauEnv_get_set_node()==-1){
    TauCollectives_Gather( ( TauCollectives_Group* )commContext,
                            inData,
                            outData,
                            numberElements,
                            TauCollectives_get_type( type ),
                            root );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_gatherv( void*                   userData,
                              OTF2_CollectiveContext* commContext,
                              const void*             inData,
                              uint32_t                inElements,
                              void*                   outData,
                              const uint32_t*         outElements,
                              OTF2_Type               type,
                                         uint32_t                root )
{
    if(TauEnv_get_set_node()==-1){
    TauCollectives_Gatherv( ( TauCollectives_Group* )commContext,
                             inData,
                             inElements,
                             outData,
                             ( const int* )outElements,
                             TauCollectives_get_type( type ),
                             root );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_scatter( void*                   userData,
                              OTF2_CollectiveContext* commContext,
                              const void*             inData,
                              void*                   outData,
                              uint32_t                numberElements,
                              OTF2_Type               type,
                              uint32_t                root )
{
    if(TauEnv_get_set_node()==-1){
    TauCollectives_Scatter( ( TauCollectives_Group* )commContext,
                             inData,
                             outData,
                             numberElements,
                             TauCollectives_get_type( type ),
                             root );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CallbackCode
tau_collectives_scatterv( void*                   userData,
                               OTF2_CollectiveContext* commContext,
                               const void*             inData,
                               const uint32_t*         inElements,
                               void*                   outData,
                               uint32_t                outElements,
                               OTF2_Type               type,
                               uint32_t                root )
{

    if(TauEnv_get_set_node()==-1){
    TauCollectives_Scatterv( ( TauCollectives_Group* )commContext,
                              inData,
                              ( const int* )inElements,
                              outData,
                              outElements,
                              TauCollectives_get_type( type ),
                              root );
    }
    return OTF2_CALLBACK_SUCCESS;
}

static OTF2_CollectiveCallbacks * get_tau_collective_callbacks() {
    static OTF2_CollectiveCallbacks cb;
    cb.otf2_release           = NULL;
    cb.otf2_get_size          = tau_collectives_get_size;
    cb.otf2_get_rank          = tau_collectives_get_rank;
    cb.otf2_create_local_comm = NULL;
    cb.otf2_free_local_comm   = NULL;
    cb.otf2_barrier           = tau_collectives_barrier;
    cb.otf2_bcast             = tau_collectives_bcast;
    cb.otf2_gather            = tau_collectives_gather;
    cb.otf2_gatherv           = tau_collectives_gatherv;
    cb.otf2_scatter           = tau_collectives_scatter;
    cb.otf2_scatterv          = tau_collectives_scatterv;
    return &cb;
}

// Flush Callbacks -- both mandatory

static OTF2_FlushType tau_OTF2PreFlush( void* userData, OTF2_FileType fileType,
        OTF2_LocationRef location, void* callerData, bool final ) {
    return OTF2_FLUSH;
}

static OTF2_TimeStamp tau_OTF2PostFlush(void* userData, OTF2_FileType fileType,
        OTF2_LocationRef location ) {
    return TauTraceGetTimeStamp(0);
}

static OTF2_FlushCallbacks * get_tau_flush_callbacks() {
   static OTF2_FlushCallbacks cb;
   cb.otf2_pre_flush = tau_OTF2PreFlush;
   cb.otf2_post_flush = tau_OTF2PostFlush;
   return &cb;
}



// Tau Tracing API calls for OTF2

/* Flush the trace buffer */
void TauTraceOTF2FlushBuffer(int tid)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
}

void TauTraceOTF2InitShmem() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2InitShmem())\n", my_node());
#endif
  otf2_shmem_init = true;
}

/* Initialize tracing. */
int TauTraceOTF2Init(int tid) {
  return TauTraceOTF2InitTS(tid, TauTraceGetTimeStamp(tid));
}

void remove_path(const char *pathname) {
    struct dirent *entry = NULL;
    DIR *dir = NULL;
	struct stat sb;
	if (stat(pathname, &sb) == 0 && S_ISDIR(sb.st_mode)) {
    	dir = opendir(pathname);
    	while((entry = readdir(dir)) != NULL) {
        	DIR *sub_dir = NULL;
        	FILE *file = NULL;
        	char abs_path[4096] = {0};
        	if(*(entry->d_name) != '.') {
            	snprintf(abs_path, sizeof(abs_path),  "%s/%s", pathname, entry->d_name);
            	sub_dir = opendir(abs_path);
            	if(sub_dir != NULL) {
                	closedir(sub_dir);
                	remove_path(abs_path);
            	} else {
                	file = fopen(abs_path, "r");
                	if(file != NULL) {
                    	fclose(file);
                    	remove(abs_path);
                	}
            	}
        	}
    	}
    	remove(pathname);
	}
}

int TauTraceOTF2InitTS(int tid, x_uint64 ts)
{
  TauInternalFunctionGuard protects_this_function;
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2InitTS(%d, %llu)\n", my_node(), tid, ts);
#endif
  if(otf2_initialized.load(std::memory_order_acquire) || otf2_finished.load(std::memory_order_acquire)) {
      return 0;
  }
  std::lock_guard<std::mutex> init_lock(otf2_init_mutex);
  if(otf2_initialized.load(std::memory_order_acquire) || otf2_finished.load(std::memory_order_acquire)) {
      return 0;
  }

#if defined(TAU_MPI)
  // taupreload sets node to 0 when loaded, which results in attempted
  // initialization of the tracing infrastructure.
  // If MPI_Init hasn't been called, delay OTF2 initialization until it has
  // (at which point we'll be called again)
  int mpi_initialized;
  MPI_Initialized(&mpi_initialized);
  if(!mpi_initialized&&TauEnv_get_set_node()<=-1) {
    return 1;
  }
#endif

#if defined(TAU_SHMEM) && !defined(TAU_MPI)
  if(!otf2_shmem_init) {
    return 1;
  }
#endif
  if(my_node() == 0) {
    const string trace_dir = TauEnv_get_tracedir();
    const string trace_locs_dir = trace_dir + "/traces";
    const string trace_defs = trace_dir + "/traces.def";
    const string trace_anchor = trace_dir + "/traces.otf2";
    remove_path(trace_locs_dir.c_str());
    remove(trace_defs.c_str());
    remove(trace_anchor.c_str());
  }
  otf2_archive = OTF2_Archive_Open(TauEnv_get_tracedir() /* path */,
                             "traces" /* filename */,
                             OTF2_FILEMODE_WRITE,
                             OTF2_CHUNK_SIZE_EVENTS_DEFAULT,
                             OTF2_CHUNK_SIZE_DEFINITIONS_DEFAULT,
                             OTF2_SUBSTRATE_POSIX,
                             OTF2_COMPRESSION_NONE);
  TAU_ASSERT(otf2_archive != NULL, "Unable to create new OTF2 archive");
  OTF2_EC(OTF2_Archive_SetFlushCallbacks(otf2_archive, get_tau_flush_callbacks(), NULL));

  //If set_node has been changed from -1 we aren't really using MPI
  if(TauEnv_get_set_node()==-1){
    TauCollectives_Init();
  }

  OTF2_EC(OTF2_Archive_SetCollectiveCallbacks(otf2_archive, get_tau_collective_callbacks(), NULL, ( OTF2_CollectiveContext* )TauCollectives_Get_World(), NULL));
  OTF2_EC(OTF2_Archive_SetCreator(otf2_archive, "TAU"));

#if defined(TAU_OPENMP) || defined(PTHREADS)
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: Using Pthread Locking Callbacks\n", my_node());
#endif
  /* Use pthread locking even when OpenMP is available: the OpenMP runtime
   * may finalize and destroy its lock state before TAU flushes the last
   * OTF2 trace events during program exit, causing a crash in omp_set_lock.
   * Pthread mutexes remain valid until explicitly destroyed, which is safe. */
  OTF2_EC(OTF2_Pthread_Archive_SetLockingCallbacks(otf2_archive, NULL));
#endif

  // If going to use a threading model other than OpenMP or Pthreads,
  // a set of custom locking callbacks will need to be defined.

  OTF2_EC(OTF2_Archive_OpenEvtFiles(otf2_archive));
  OTF2_EC(OTF2_Archive_OpenDefFiles(otf2_archive));

  // Advance the archive generation before publishing otf2_initialized so
  // threads observing true with acquire semantics see both otf2_archive and
  // its matching generation.
  otf2_archive_gen.fetch_add(1, std::memory_order_relaxed);
  otf2_initialized.store(true, std::memory_order_release);
  return 0;
}

/* This routine is typically invoked when multiple SET_NODE calls are
   encountered for a multi-threaded program */
void TauTraceOTF2Reinitialize(int oldid, int newid, int tid) {
  // TODO find tid's location and call OTF2_EvtWriter_SetLocationID
  return ;
}

/* Reset the trace */
void TauTraceOTF2UnInitialize(int tid) {
  /* to set the trace as uninitialized and clear the current buffers (for forked
     child process, trying to clear its parent records) */
  otf2_archive_gen.fetch_add(1, std::memory_order_release);
}


/* Write event to buffer */
void TauTraceOTF2EventSimple(long int ev, x_int64 par, int tid, int kind) {
  TauTraceOTF2Event(ev, par, tid, 0, 0, kind);
}

void TauTraceOTF2WriteTempBuffer(int tid, int node_id) {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2WriteTempBuffer(%d, %d)\n", my_node(), tid, node_id);
#endif
    TauInternalFunctionGuard protects_this_function;
    otf2_thread_data* td = getOtf2ThreadData(tid);
    td->buffers_written = true;
    if(td->temp_buffers == NULL) {
        return; // Nothing was saved for this thread
    }
    x_uint64 last_ts = 0;
    for(vector<temp_buffer_entry>::const_iterator it = td->temp_buffers->begin(); it != td->temp_buffers->end(); ++it) {
      int kind = it->kind == TAU_TRACE_EVENT_KIND_USEREVENT ? TAU_TRACE_EVENT_KIND_TEMP_USEREVENT : TAU_TRACE_EVENT_KIND_TEMP_FUNC;
      TauTraceOTF2EventWithNodeId(it->ev, it->par, tid, it->ts, true, node_id, kind);
      last_ts = it->ts;
    }
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, my_real_location(node_id, tid));
#if defined(TAU_SHMEM)
    OTF2_EvtWriter_RmaWinCreate(evt_writer, NULL, last_ts+1, TAU_OTF2_COMM_WIN);
#else
    (void)evt_writer;
#endif
    delete td->temp_buffers;
    td->temp_buffers = NULL;
}

extern "C" int Tau_is_thread_fake(int t);

/* Write event to buffer */
void TauTraceOTF2EventWithNodeId(long int ev, x_int64 par, int tid, x_uint64 ts, int use_ts, int node_id, int kind)
{
  if(otf2_disable.load(std::memory_order_acquire)) {
    return;
  }
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "node=%u, tid=%d, loc=%lu: TauTraceEventWithNodeId(ev=%ld, par=%lld, tid=%d, ts=%llu, use_ts=%d, node_id=%d, kind=%d)\n", my_node(), tid, my_real_location(node_id, tid), ev, par, tid, ts, use_ts, node_id, kind);
#endif
#ifdef CUPTI_disabled
  /* OK, this looks bad, but hear me out... CUDA events are in-order on a
   * per-stream/context/device basis, but the one sided memory transfer
   * events come in with no timestamp.  For those events only, we want to
   * use the timestamp from the previous trace event for this thread. */
  //if (ev >= 70000) {
  /* Actually, any events on the virtual/fake thread that come in without
   * a timestamp should use the previous event timestamp just in case. */
  if (ts == 0 && Tau_is_thread_fake(tid)) {
    use_ts = 1;
    ts = getPreviousTS(tid);
  }
#endif
  TauInternalFunctionGuard protects_this_function;
  if(kind == TAU_TRACE_EVENT_KIND_TEMP_FUNC) {
    kind = TAU_TRACE_EVENT_KIND_FUNC;
  } else if(kind == TAU_TRACE_EVENT_KIND_TEMP_USEREVENT) {
    kind = TAU_TRACE_EVENT_KIND_USEREVENT;
  } else {
    //#ifndef TAU_ENABLE_ROCM
    //use_ts = false;
    //#endif
  }
  if(otf2_finished.load(std::memory_order_acquire)) {
    return;
  }

  //If we are using TAU_SET_NODE the first initialization call for otf2 is too early, so go back to do it again if the time was set to 0.
  if(!otf2_initialized.load(std::memory_order_acquire)||(TauEnv_get_set_node()>(-1)&&start_time.load(std::memory_order_relaxed)==0)) {
    if(start_time.load(std::memory_order_relaxed) == 0) {
      uint64_t expected = 0;
      uint64_t ts_init = TauTraceGetTimeStamp(tid);
      start_time.compare_exchange_strong(expected, ts_init > 1000 ? ts_init - 1000 : ts_init, std::memory_order_relaxed);
	  //printf("Setting Start! %lu\n", start_time);
    }
#if defined(TAU_MPI) || defined(TAU_SHMEM)
    // If we're using MPI, we can't initialize tracing until MPI_Init gets called,
    // which will in turn init tracing for us, so we can't do it here.
    // This is because when we call OTF2_Archive_Open and set the collective callbacks,
    // we must know our rank, because at that time rank 0 alone must create the trace
    // directory. Instead we save into a temporary buffer which we write out as events
    // once initialization happens.

    //We may be using even if TAU_MPI is defined, we have to use the non-mpi approach if TAU_SET_NODE is in use.
   if(TauEnv_get_set_node()>(-1))
   {

      if(use_ts) {
        TauTraceOTF2InitTS(tid, ts);
      } else {
        TauTraceOTF2Init(tid);
      }
   }
   else
   {
    otf2_thread_data* td_temp = getOtf2ThreadData(tid);
    if(td_temp->temp_buffers == NULL) {
        td_temp->temp_buffers = new vector<temp_buffer_entry>();
    }
    x_uint64 my_ts = fix_zero_timestamp(use_ts ? ts : TauTraceGetTimeStamp(tid), tid);
    td_temp->temp_buffers->push_back(temp_buffer_entry(ev, my_ts, par, kind));
    return;
   }
#else
    if(use_ts) {
        TauTraceOTF2InitTS(tid, ts);
    } else {
        TauTraceOTF2Init(tid);
    }
#endif
  }
  otf2_thread_data* td = getOtf2ThreadData(tid);
#if defined(TAU_MPI) || defined(TAU_SHMEM)
  // The event file for a thread needs to be written by that thread, so we write
  // the temporary buffers the first time we get an event from that thread after
  // intialization has completed.


  if(TauEnv_get_set_node()==-1){
    if(!td->buffers_written && !otf2_comms_shutdown.load(std::memory_order_acquire)) {
      TauTraceOTF2WriteTempBuffer(tid, node_id);
    }
  }
#endif
  const OTF2_LocationRef loc = my_real_location(node_id, tid);
  x_uint64 my_ts = use_ts ? ts : TauTraceGetTimeStamp(tid);
  // Validate that the timestamp is non-zero.  Can happen during startup, before
  // the metrics are ready.
  my_ts = fix_zero_timestamp(my_ts, tid);
  if (start_time.load(std::memory_order_relaxed) == 0) {
    uint64_t expected = 0;
    start_time.compare_exchange_strong(expected, my_ts, std::memory_order_relaxed);
  }
    // OK...we get some counter values during a CUPTI callback that are
    // in between the start and the stop, but the counter will get a timestamp
    // that could (will?) be after the timer stop.  So, to prevent out-of-order
    // events, make the counter timestamp the previous timer timestamp + 1.
#if defined(TAU_CUPTI) || defined(TAU_ENABLE_ROCTRACER) || defined(TAU_USE_OMPT_5_0)
    if (my_ts < td->previous_ts) {
      TAU_VERBOSE("ERROR! Timestamps out of sequence. %" PRIu64 " < %" PRIu64 " on thread %d\nevent: node=%u, tid=%d, loc=%" PRIu64 ": TauTraceEventWithNodeId(ev=%ld, par=%" PRId64 ", tid=%d, ts=%" PRIu64 ", use_ts=%d, node_id=%d, kind=%d)\n", my_ts, td->previous_ts, tid, my_node(), tid, loc, ev, par, tid, ts, use_ts, node_id, kind);
      my_ts = td->previous_ts;
    }
#endif
  if(kind == TAU_TRACE_EVENT_KIND_FUNC || kind == TAU_TRACE_EVENT_KIND_CALLSITE) {
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    if(par == 1) { // Enter
#ifdef TAU_OTF2_DEBUG
      fprintf(stderr, "%u: writing Enter event=%ld on loc %" PRIu64 "\n", my_node(), ev, loc);
#endif
      OTF2_EC2(OTF2_EvtWriter_Enter(evt_writer, NULL, my_ts, ev));
      td->previous_type = 0;
    } else if(par == -1) { // Exit
#ifdef TAU_OTF2_DEBUG
      fprintf(stderr, "%u: writing Exit event=%ld on loc %" PRIu64 "\n", my_node(), ev, loc);
#endif
      OTF2_EC2(OTF2_EvtWriter_Leave(evt_writer, NULL, my_ts, ev));
      td->previous_type = 1;
    }
  } else if(kind == TAU_TRACE_EVENT_KIND_USEREVENT) {
    if(otf2_comms_shutdown.load(std::memory_order_acquire) && metrics_seen.find(ev) == metrics_seen.end()) {
        // If we've shutdown comms, skip any UserEvents we didn't see before unification
        // (e.g., the fake UserEvents representing metadata)
        return;
    }
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    OTF2_Type types[1] = {OTF2_TYPE_UINT64};
    OTF2_MetricValue values[1];
    values[0].unsigned_int = par;
    //printf ("%d %lu Counter: %d, my_ts %lu, start %lu\n", tid, my_ts - start_time, ev, my_ts, start_time);
    OTF2_EC2(OTF2_EvtWriter_Metric(evt_writer, NULL, my_ts, ev, 1, types, values))
  }
  td->previous_ts = my_ts;
  // fix the last timestamp, if necessary - might happen if the program has ended
  // but we are still flushing asynchronous GPU activity.
  if (otf2_flushing_at_exit.load(std::memory_order_relaxed) && end_time > 0 && my_ts > end_time) {
    end_time = my_ts;
	//printf("Setting End 3! %lu\n", end_time);
  }
}


extern "C" void TauTraceOTF2Msg(int send_or_recv, int type, int other_id, int length, x_uint64 ts, int use_ts, int node_id) {
    if(otf2_disable.load(std::memory_order_acquire)) {
        return;
    }

#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "my_node=%d: TauTraceOTF2Msg(send_or_recv=%d, type=%d, other_id=%d, length=%d, ts=%llu, use_ts=%d, node_id=%d)\n", my_node(), send_or_recv, type, other_id, length, ts, use_ts, node_id);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(!otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
    x_uint64 time = use_ts ? ts : TauTraceGetTimeStamp(0);
    const int tid = RtsLayer::myThread();
    const OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), tid);
    otf2_thread_data* td = getOtf2ThreadData(tid);
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
#if defined(TAU_SHMEM) && !defined(TAU_MPI)
    const bool remote = (my_node() != node_id);
    if(remote) {
        if(send_or_recv == TAU_MESSAGE_SEND) {
            // A remote send represents the entry to a Get
            OTF2_EC(OTF2_EvtWriter_RmaGet(evt_writer, NULL, time, TAU_OTF2_COMM_WIN, other_id, length, type));
        } else if(send_or_recv == TAU_MESSAGE_RECV) {
            // A remote recv represents the local completion of a Put
            OTF2_EC(OTF2_EvtWriter_RmaOpCompleteBlocking(evt_writer, NULL, time, TAU_OTF2_COMM_WIN, type));
        }
    } else {
        if(send_or_recv == TAU_MESSAGE_SEND) {
            // A local send represents the entry to a Put
            OTF2_EC(OTF2_EvtWriter_RmaPut(evt_writer, NULL, time, TAU_OTF2_COMM_WIN, other_id, length, type));
        } else if(send_or_recv == TAU_MESSAGE_RECV) {
            // A local recv represents the local completion of a Get
            OTF2_EC(OTF2_EvtWriter_RmaOpCompleteBlocking(evt_writer, NULL, time, TAU_OTF2_COMM_WIN, type));
        }
    }
#else
    if(send_or_recv == TAU_MESSAGE_SEND) {
		//fprintf(stderr, "my_node=%d: OTF2 Writing MpiSend. Dest: %d\n", my_real_location(node_id,0),my_real_location(other_id,0));
        OTF2_EC(OTF2_EvtWriter_MpiSend(evt_writer, NULL, time,other_id, TAU_OTF2_COMM_WORLD, type, length));//my_real_location(other_id,0)
    } else if(send_or_recv == TAU_MESSAGE_RECV) {
		//fprintf(stderr, "my_node=%d: OTF2 Writing MpiRecv. Source: %d\n", my_real_location(node_id,0),my_real_location(other_id,0));
        OTF2_EC(OTF2_EvtWriter_MpiRecv(evt_writer, NULL, time, other_id, TAU_OTF2_COMM_WORLD, type, length));// my_real_location(other_id,0)
    }
#endif
}

/* Write event to buffer */
void TauTraceOTF2Event(long int ev, x_int64 par, int tid, x_uint64 ts, int use_ts, int kind) {
  TauTraceOTF2EventWithNodeId(ev, par, tid, ts, use_ts, my_node(), kind);
}


void TauTraceOTF2BarrierAllStart(int tag) {
    if(otf2_disable.load(std::memory_order_acquire)) {
        return;
    }
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%d: TauTraceOTF2BarrierAllStart(%d)\n", my_node(), tag);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(!otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
    x_uint64 time = TauTraceGetTimeStamp(0);
    const int tid = RtsLayer::myThread();
    const OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), tid);
    otf2_thread_data* td = getOtf2ThreadData(tid);
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    OTF2_EC(OTF2_EvtWriter_RmaCollectiveBegin(evt_writer, NULL, time));
}

void TauTraceOTF2BarrierAllEnd(int tag) {
    if(otf2_disable.load(std::memory_order_acquire)) {
        return;
    }
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%d: TauTraceOTF2BarrierAllEnd(%d)\n", my_node(), tag);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(!otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
    x_uint64 time = TauTraceGetTimeStamp(0);
    const int tid = RtsLayer::myThread();
    const OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), tid);
    otf2_thread_data* td = getOtf2ThreadData(tid);
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    OTF2_EC(OTF2_EvtWriter_RmaCollectiveEnd(evt_writer, NULL, time, OTF2_COLLECTIVE_OP_BARRIER,
                OTF2_RMA_SYNC_LEVEL_PROCESS, TAU_OTF2_COMM_WIN, OTF2_UNDEFINED_UINT32, 0, 0));
}

static inline OTF2_CollectiveOp get_op_for_type(int type) {
    switch(type) {
        case TAU_TRACE_COLLECTIVE_TYPE_BARRIER:
            return OTF2_COLLECTIVE_OP_BARRIER;
        case TAU_TRACE_COLLECTIVE_TYPE_BROADCAST:
            return OTF2_COLLECTIVE_OP_BCAST;
        case TAU_TRACE_COLLECTIVE_TYPE_ALLGATHER:
            return OTF2_COLLECTIVE_OP_ALLGATHER;
        case TAU_TRACE_COLLECTIVE_TYPE_ALLGATHERV:
            return OTF2_COLLECTIVE_OP_ALLGATHERV;
        case TAU_TRACE_COLLECTIVE_TYPE_ALLREDUCE:
            return OTF2_COLLECTIVE_OP_ALLREDUCE;
        case TAU_TRACE_COLLECTIVE_TYPE_ALLTOALL:
            return OTF2_COLLECTIVE_OP_ALLTOALL;
        default:
            fprintf(stderr, "TAU: Unrecognized collective type %d\n", type);
            abort();
    }
}

void TauTraceOTF2RMACollectiveBegin(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root) {
    if(otf2_disable.load(std::memory_order_acquire)) {
        return;
    }
#ifdef TAU_OTF2_DEBUG
   fprintf(stderr, "%d: TauTraceOTF2RMACollectiveBegin(%d, %d, %d, %d, %d, %d, %d)\n", my_node(), tag, type, start, stride, size, data_in, data_out);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(!otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
    x_uint64 time = TauTraceGetTimeStamp(0);
    const int tid = RtsLayer::myThread();
    const OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), tid);
    otf2_thread_data* td = getOtf2ThreadData(tid);
    if(td->local_rma_win_maps == NULL) {
        td->local_rma_win_maps = new rma_win_map_t;
        td->next_rma_win = TAU_OTF2_WIN_FIRST_AVAILABLE;
    }
    rma_win_map_t * local_map = td->local_rma_win_maps;
    rma_win_triple_t triple = make_triple(start, stride, size);
    rma_win_map_t::const_iterator it = local_map->find(triple);
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    if(it == local_map->end()) {
        // We haven't seen this active set before
        int active_set_id = td->next_rma_win + 1;
        td->next_rma_win = active_set_id;
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: loc %" PRIu64 ", new active set (%d, %d, %d) has num %d\n", my_node(), loc, start, stride, size, active_set_id);
#endif
        local_map->insert(pair<rma_win_triple_t, int>(triple, active_set_id));
        OTF2_EC(OTF2_EvtWriter_RmaWinCreate(evt_writer, NULL, time, active_set_id));
    }
    OTF2_EC(OTF2_EvtWriter_RmaCollectiveBegin(evt_writer, NULL, time));
}


void TauTraceOTF2RMACollectiveEnd(int tag, int type, int start, int stride, int size, int data_in, int data_out, int root) {
    if(otf2_disable.load(std::memory_order_acquire)) {
        return;
    }
#ifdef TAU_OTF2_DEBUG
   fprintf(stderr, "%d: TauTraceOTF2RMACollectiveEnd(%d, %d, %d, %d, %d, %d, %d, %d)\n", my_node(), tag, type, start, stride, size, data_in, data_out, root);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(!otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
    x_uint64 time = TauTraceGetTimeStamp(0);
    const int tid = RtsLayer::myThread();
    const OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), tid);
    otf2_thread_data* td = getOtf2ThreadData(tid);
    OTF2_EvtWriter* evt_writer = getCachedEvtWriter(td, loc);
    TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
    rma_win_map_t * local_map = td->local_rma_win_maps;
    if(local_map == NULL) {
        fprintf(stderr, "TAU: Error: Got a collective end but have never encountered a start\n");
        abort();
    }
    rma_win_triple_t triple = make_triple(start, stride, size);
    rma_win_map_t::const_iterator it = local_map->find(triple);
    if(it == local_map->end()) {
        fprintf(stderr, "TAU: Error: Got a collective end for active set (%d, %d, %d), but have never seen that active set in a collective begin.\n", start, stride, size);
        abort();
    }
    const OTF2_RmaWinRef win_ref = it->second;
    uint32_t otf2_root = root < 0 ? OTF2_UNDEFINED_UINT32 : root;
    if(type == TAU_TRACE_COLLECTIVE_TYPE_BROADCAST) {
        if(my_node() == otf2_root) {
            data_in = 0;
        }
        if(my_node() != otf2_root) {
            data_out = 0;
        }
    }
    OTF2_EC(OTF2_EvtWriter_RmaCollectiveEnd(evt_writer, NULL, time, get_op_for_type(type),
                OTF2_RMA_SYNC_LEVEL_PROCESS, win_ref, otf2_root, data_in, data_out));
}

inline void convert_upper(const std::string& str, std::string& converted)
{
    for(size_t i = 0; i < str.size(); ++i) {
        converted += toupper(str[i]);
    }
}

static void TauTraceOTF2WriteGlobalDefinitions() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2WriteGlobalDefinitions()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;
    OTF2_GlobalDefWriter * global_def_writer = OTF2_Archive_GetGlobalDefWriter(otf2_archive);
    TAU_ASSERT(global_def_writer != NULL, "Failed to get global def writer");

    x_uint64 trace_len = end_time - global_start_time;
    //global_start_time -= trace_len * 0.02;
    //trace_len = end_time - global_start_time;
    //trace_len *= 1.02;
    OTF2_GlobalDefWriter_WriteClockProperties(global_def_writer, TAU_OTF2_CLOCK_RES, global_start_time, trace_len
		    #if OTF2_VERSION_MAJOR > 2
		    , global_start_time*1000
		    #endif
		    );
    // Write a Location for each thread within each Node (which has a LocationGroup and SystemTreeNode)

    int nextString = 1;
    const int emptyString = 0;
    OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, 0, "" ));

    const int nodes = tau_totalnodes(0, 0);
    int max_threads=*max_element(num_locations,num_locations+nodes);
    #ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "Global max threads: %d\n", max_threads);
    #endif
    size_t loc_idx = 0;
    for(int node = 0; node < nodes; ++node) {
        // System Tree Node
        char namebuf[256];
        // TODO hostname
        snprintf(namebuf, 256, "node %d", node);
        int nodeName = nextString++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, nodeName, namebuf));
        int nodeString = nextString++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, nodeString, "node"));
        OTF2_EC(OTF2_GlobalDefWriter_WriteSystemTreeNode(global_def_writer, node, nodeName, nodeString, OTF2_UNDEFINED_SYSTEM_TREE_NODE));

        // Location Group
        snprintf(namebuf, 256, "group %d", node);
        int groupName = nextString++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, groupName, namebuf));
        OTF2_EC(OTF2_GlobalDefWriter_WriteLocationGroup(global_def_writer, node, groupName, OTF2_LOCATION_GROUP_TYPE_PROCESS, node
				#if OTF2_VERSION_MAJOR > 2
				, OTF2_UNDEFINED_LOCATION_GROUP
				#endif
				));

        //const int start_loc = my_real_location(node,0);//node + num_locations[node];//max_threads;//TAU_MAX_THREADS; //TODO: DYNATHREAD
        //const int end_loc = start_loc + num_locations[node];
        int thread_num = 0;
	int cputhreads = 0;
        for(int it_thread = 0; it_thread < num_locations[node]; ++it_thread) {
            int loc=my_real_location(node,it_thread);
		    OTF2_LocationType_enum thread_type = OTF2_LOCATION_TYPE_CPU_THREAD;
            //if(nodes < 2 && thread_num == 0) {
              //  snprintf(namebuf, 256, "Master thread 0");
            //} else 
			//if(thread_num == 0) {
            //    snprintf(namebuf, 256, "Rank %d", node);
            //} else 
			if(Tau_is_thread_fake(thread_num)) {
                /* Check for CUPTI */
                char * test = Tau_metadata_get("CUDA Device", thread_num);
                if (test != NULL && strcmp(test, "") != 0) {
                    if (strcmp(Tau_metadata_get("CUDA Stream", thread_num), "0") == 0) {
                        snprintf(namebuf, 256, "CUDA [%s:%s:0]",
                            Tau_metadata_get("CUDA Device", thread_num),
                            Tau_metadata_get("CUDA Context", thread_num));
                    } else {
                        snprintf(namebuf, 256, "CUDA [%s:%s:%d]",
                            Tau_metadata_get("CUDA Device", thread_num),
                            Tau_metadata_get("CUDA Context", thread_num),
                            atoi(Tau_metadata_get("CUDA Stream", thread_num)));
                    }
                } else {
                    test = Tau_metadata_get("OpenCL Device", thread_num);
                    if (test != NULL && strcmp(test, "") != 0) {
                        snprintf(namebuf, 256, "GPU dev%s:que%s", test,
                                 Tau_metadata_get("OpenCL Command Queue", thread_num));
                    } else {
                        static int gputhreads = 0;
                        snprintf(namebuf, 256, "GPU thread %02d", gputhreads++);
                    }
                }
				thread_type = 
					#if OTF2_VERSION_MAJOR > 2
					OTF2_LOCATION_TYPE_ACCELERATOR_STREAM;
					#else
					OTF2_LOCATION_TYPE_GPU;
				        #endif
            } 
			else {
                //static int cputhreads = 1;
                int nodeThread=cputhreads; //%((nodes > 0) ? nodes : 1);
                snprintf(namebuf, 256, "Rank %d, CPU Thread %02d", node, nodeThread);
                #ifdef TAU_OTF2_DEBUG
                printf("nodes: %d, cputhreads: %d, thread_num (used): %d, nodeThread: %d\n", nodes, cputhreads, thread_num, nodeThread);
                #endif
                cputhreads++;
            }

            const char *name;
            Tau_metadata_value_t * value;
            char nccl_rankid[256] = "";
            char nccl_stream[256] = "";
            // We need to capture the thread name as "NCCL rank %s stream %s".
            for (MetaDataRepo::iterator it = Tau_metadata_getMetaData(thread_num).begin(); it != Tau_metadata_getMetaData(thread_num).end(); it++) {
                name = it->first.name;
                value = it->second;
                if (strcmp(name, "NCCL_RANK_ID") == 0) {
                            snprintf(nccl_rankid, sizeof(nccl_rankid),  "%s", value->data.cval);
                }
                if (strcmp(name, "NCCL_STREAM_ID") == 0) {
                    snprintf(nccl_stream, sizeof(nccl_stream),  "%s", value->data.cval);
                }
            }

            if (strlen(nccl_rankid) > 0) {
                snprintf(namebuf, sizeof(namebuf),  "NCCL rank %s stream %s", nccl_rankid, nccl_stream);
                TAU_VERBOSE("name = %s\n", namebuf);
            }

#ifdef TAU_ENABLE_ROCM
            
            const char *name_rocm;
            Tau_metadata_value_t * value_rocm;
            char stream_id_rocm[256] = "";
            char gpu_id_rocm[256] = "";
            char cu_id_rocm[256] = "";
            char tau_task_id_rocm[256] = "";
            // We need to capture the thread name as "stream<2>/device<1> [31]".
            for (MetaDataRepo::iterator it = Tau_metadata_getMetaData(thread_num).begin(); it != Tau_metadata_getMetaData(thread_num).end(); it++) {
                name_rocm = it->first.name;
                value_rocm = it->second;
                if (strcmp(name_rocm, "ROCM_GPU_ID") == 0) {
                            snprintf(gpu_id_rocm, sizeof(gpu_id_rocm),  "%s", value_rocm->data.cval);
                }
                if (strcmp(name_rocm, "ROCM_STREAM_ID") == 0) {
                    snprintf(stream_id_rocm, sizeof(stream_id_rocm),  "%s", value_rocm->data.cval);
                }
                /*
                if (strcmp(name_rocm, "TAU_TASK_ID") == 0) {
                    snprintf(tau_task_id_rocm, sizeof(tau_task_id_rocm),  "%s", value_rocm->data.cval);
                }
                */
                if (strcmp(name_rocm, "ROCM_CU_ID") == 0) {
                    snprintf(cu_id_rocm, sizeof(cu_id_rocm),  "%s", value_rocm->data.cval);
                }
            }

            if (strlen(gpu_id_rocm) > 0) {
                snprintf(namebuf, sizeof(namebuf),  "GPU%s Stream%s", gpu_id_rocm, stream_id_rocm);
                TAU_VERBOSE("name = %s\n", namebuf);
            }
            if (strlen(cu_id_rocm) > 0) {
                snprintf(namebuf, sizeof(namebuf),  "GPU%s CU%s", gpu_id_rocm, cu_id_rocm);
                TAU_VERBOSE("name = %s\n", namebuf);
            }

#endif /* TAU_ROCM */

#ifdef TAU_ENABLE_LEVEL_ZERO
            const char *name_l0;
            Tau_metadata_value_t * value_l0;
            char queue_id_l0[256] = "";
            char vqueue_id_l0[256] = "";
            char gpu_id_l0[256] = "";
            char tau_task_id_l0[256] = "";
            // We need to capture the thread name as "queue<2>/device<1> [31]".
            for (MetaDataRepo::iterator it = Tau_metadata_getMetaData(thread_num).begin(); it != Tau_metadata_getMetaData(thread_num).end(); it++) {
                name_l0 = it->first.name;
                value_l0 = it->second;
                if (strcmp(name_l0, "L0_GPU_ID") == 0) {
                            snprintf(gpu_id_l0, sizeof(gpu_id_l0),  "%s", value_l0->data.cval);
                }
                if (strcmp(name_l0, "L0_QUEUE_ID") == 0) {
                    snprintf(queue_id_l0, sizeof(queue_id_l0),  "%s", value_l0->data.cval);
                }
                if (strcmp(name_l0, "L0_VQUEUE_ID") == 0) {
                    snprintf(vqueue_id_l0, sizeof(vqueue_id_l0),  "%s", value_l0->data.cval);
                }
                if (strcmp(name_l0, "TAU_TASK_ID") == 0) {
                    snprintf(tau_task_id_l0, sizeof(tau_task_id_l0),  "%s", value_l0->data.cval);
                }
            }

            if (strlen(gpu_id_l0) > 0) {
                snprintf(namebuf, sizeof(namebuf),  "GPU%s Queue%s:%s", gpu_id_l0, queue_id_l0, vqueue_id_l0);
                TAU_VERBOSE("name = %s\n", namebuf);
            }

#endif
            ++thread_num;
            int locName = nextString++;
            OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, locName, namebuf));
            // num_events_written is gathered flat across (node, thread) in location order.
            const uint64_t loc_num_events = num_events_written[loc_idx++];
            OTF2_EC(OTF2_GlobalDefWriter_WriteLocation(global_def_writer, loc, locName, thread_type, loc_num_events, node));
#ifdef TAU_OTF2_DEBUG
            fprintf(stderr, "%u (loop node %d): wrote loc %d \"%s\" num events=%" PRIu64 "\n", my_node(), node, loc, namebuf, loc_num_events);
#endif
        }

    }

    // Write all the functions out as Regions
    for (region_map_t::const_iterator it = global_region_map.begin(); it != global_region_map.end(); it++) {
        int thisFuncName = nextString++;
        const std::string & region_name = it->first;
        /* OK, we need to set the paradigm, so that Vampir will auto-color for
         * us correctly.  There is probably a better way to do this, but this
         * will work for now.  The better solution would be to look up the
         * function info object with this name, and get its group.  But not
         * all of the groups below are suppored with equivalent groups in
         * TAU.  So we'll do this for now. */
        OTF2_Paradigm paradigm = OTF2_PARADIGM_USER;
        string uppercase;
        convert_upper(region_name, uppercase);
        size_t found = uppercase.find(string("MPI"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_MPI; }
        found = uppercase.find(string("PTHREAD"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_PTHREAD; }
        found = uppercase.find(string("OPENMP"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_OPENMP; }
        // no paradigm for IO? That's odd.
        found = uppercase.find(string("ADIOS"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_USER; }
        found = uppercase.find(string("HDF5"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_USER; }
        found = uppercase.find(string("NETCDF"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_USER; }
        found = uppercase.find(string("CUDA"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_CUDA; }
        found = uppercase.find(string("OPENACC"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_OPENACC; }
        found = uppercase.find(string("OPENCL"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_OPENCL; }
        found = uppercase.find(string("TAU APPLICATION"));
        if (found != std::string::npos) { paradigm = OTF2_PARADIGM_COMPILER; }
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, thisFuncName, region_name.c_str()));
        OTF2_EC(OTF2_GlobalDefWriter_WriteRegion(global_def_writer, it->second, thisFuncName, thisFuncName, emptyString, OTF2_REGION_ROLE_FUNCTION, paradigm, OTF2_REGION_FLAG_NONE, 0, 0, 0));
    }

    // Write all the user events out as Metrics
    for (otf_metric_map_t::const_iterator it = global_metric_map.begin(); it != global_metric_map.end(); it++) {
        int thisMetricName = nextString++;
        std::string metric_name = it->first;
        const bool monotonic = metric_name[metric_name.length()-1] == 'M';
        metric_name.erase(metric_name.length()-1);
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, thisMetricName, metric_name.c_str()));
        const OTF2_MetricMode mode = monotonic ? OTF2_METRIC_ACCUMULATED_START : OTF2_METRIC_ABSOLUTE_POINT;
        const bool papi = metric_name.find("PAPI") != std::string::npos;
        const OTF2_MetricType type = papi ? OTF2_METRIC_TYPE_PAPI : OTF2_METRIC_TYPE_OTHER;
        OTF2_EC(OTF2_GlobalDefWriter_WriteMetricMember(global_def_writer, it->second, thisMetricName, emptyString, type, mode, OTF2_TYPE_UINT64, OTF2_BASE_DECIMAL, 0, emptyString));
        OTF2_MetricMemberRef members[1] = {(OTF2_MetricMemberRef)it->second};
        OTF2_EC(OTF2_GlobalDefWriter_WriteMetricClass(global_def_writer, it->second, 1, members, OTF2_METRIC_SYNCHRONOUS, OTF2_RECORDER_KIND_CPU));
    }

    // Write global communicator
    const int locsGroupName = nextString++;
    OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, locsGroupName, "GROUP_MPI_COMM_LOCS"));
    const int worldGroupName = nextString++;
    OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, worldGroupName, "GROUP_MPI_COMM_WORLD"));
    const int commName = nextString++;
    OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, commName, "MPI_COMM_WORLD"));
    std::vector<uint64_t> nodes_list(nodes);
    std::vector<uint64_t> ranks_list(nodes);
    for(int i = 0; i < nodes; ++i) {
        //int nodelocs = num_locations[nodes];
        nodes_list[i] = my_real_location(i,0); //i * nodelocs;//max_threads;//TAU_MAX_THREADS;//TODO: DYNATHREAD
        ranks_list[i] = i;
    }
    OTF2_EC(OTF2_GlobalDefWriter_WriteGroup(global_def_writer, TAU_OTF2_GROUP_LOCS, locsGroupName, OTF2_GROUP_TYPE_COMM_LOCATIONS, OTF2_PARADIGM_MPI, OTF2_GROUP_FLAG_NONE, nodes, nodes_list.empty() ? NULL : nodes_list.data()));
    OTF2_EC(OTF2_GlobalDefWriter_WriteGroup(global_def_writer, TAU_OTF2_GROUP_WORLD, worldGroupName, OTF2_GROUP_TYPE_COMM_GROUP, OTF2_PARADIGM_MPI, OTF2_GROUP_FLAG_NONE, nodes, ranks_list.empty() ? NULL : ranks_list.data()));
    OTF2_EC(OTF2_GlobalDefWriter_WriteComm(global_def_writer, TAU_OTF2_COMM_WORLD, commName, TAU_OTF2_GROUP_WORLD, OTF2_UNDEFINED_COMM
			    #if OTF2_VERSION_MAJOR > 2
			    , OTF2_COMM_FLAG_NONE
			    #endif
			    ));

#if defined(TAU_SHMEM)
    // Write global RMA window
    const int commWinName = nextString++;
    OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, commWinName, "RMA_WIN_WORLD"));
    OTF2_EC(OTF2_GlobalDefWriter_WriteRmaWin(global_def_writer, TAU_OTF2_COMM_WIN, commWinName, TAU_OTF2_COMM_WORLD
			    #if OTF2_VERSION_MAJOR > 2
			    , OTF2_RMA_WIN_FLAG_NONE
			    #endif
                ));

    OTF2_GroupRef next_group = TAU_OTF2_GROUP_FIRST_AVAILABLE;
    OTF2_CommRef next_comm = TAU_OTF2_COMM_FIRST_AVAILABLE;
    // Now write the RMA windows created during runtime, plus associated groups and communicators
    for(rma_win_map_t::const_iterator it = rma_win_map.begin(); it != rma_win_map.end(); it++) {
        const rma_win_triple_t triple = it->first;
        const int pe_start              = triple.first.first;
        const int pe_logstride          = triple.first.second;
        const int pe_size               = triple.second;
        const OTF2_RmaWinRef rma_win_id = it->second;
        std::vector<uint64_t> rma_win_list(pe_size);
        if (pe_size > 0) {
            rma_win_list[0] = pe_start;
            for(int i = 1; i < pe_size; ++i) {
                rma_win_list[i] = pe_start + (i * (1 << pe_logstride));
            }
        }
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "Tuple (%d, %d, %d) corresponds to ", pe_start, pe_logstride, pe_size);
        for(int i = 0; i < pe_size; ++i) {
            fprintf(stderr, "%" PRIu64 " ", rma_win_list[i]);
        }
        fprintf(stderr, "\n");
#endif
        const int rmaGroupName = nextString++;
        char activeSetName[256];
        snprintf(activeSetName, 256, "Active Set %d:%d:%d", pe_start, pe_logstride, pe_size);
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, rmaGroupName, activeSetName));
        const OTF2_GroupRef rmaGroupID = next_group++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteGroup(global_def_writer, rmaGroupID, rmaGroupName, OTF2_GROUP_TYPE_COMM_GROUP, OTF2_PARADIGM_MPI, OTF2_GROUP_FLAG_NONE, pe_size, rma_win_list.empty() ? NULL : rma_win_list.data()));
        const OTF2_CommRef rmaCommID = next_comm++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteComm(global_def_writer, rmaCommID, rmaGroupName, rmaGroupID, OTF2_UNDEFINED_COMM
			    #if OTF2_VERSION_MAJOR > 2
			    , OTF2_COMM_FLAG_NONE
			    #endif
			    ));
        OTF2_EC(OTF2_GlobalDefWriter_WriteRmaWin(global_def_writer, rma_win_id, rmaGroupName, rmaCommID
			    #if OTF2_VERSION_MAJOR > 2
			    , OTF2_RMA_WIN_FLAG_NONE
			    #endif
                ));
    }
#else
    OTF2_GroupRef next_group = TAU_OTF2_GROUP_FIRST_AVAILABLE;
    OTF2_CommRef next_comm = TAU_OTF2_COMM_FIRST_AVAILABLE;
#endif

    // Write function groups
    int thisGroup = next_group - 1;
    for (group_map_t::const_iterator it = global_group_map.begin(); it != global_group_map.end(); it++) {
        ++thisGroup;
        int thisGroupName = nextString++;
        OTF2_EC(OTF2_GlobalDefWriter_WriteString(global_def_writer, thisGroupName, it->first.c_str()));
        uint32_t num_members = it->second.size();
        vector<uint64_t> members;
        members.reserve(num_members);
        for(set<string>::const_iterator vit = it->second.begin(); vit != it->second.end(); vit++) {
            members.push_back(global_region_map[*vit]);
        }
        OTF2_EC(OTF2_GlobalDefWriter_WriteGroup(global_def_writer, thisGroup, thisGroupName, OTF2_GROUP_TYPE_REGIONS, OTF2_PARADIGM_UNKNOWN, OTF2_GROUP_FLAG_NONE, num_members, members.empty() ? NULL : members.data()));
    }

    OTF2_EC(OTF2_Archive_CloseGlobalDefWriter(otf2_archive, global_def_writer));
}

static void TauTraceOTF2WriteLocalDefinitions() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2WriteLocalDefinitions()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;

    // Resolve lazy-init DB singletons before acquiring LockDB() so first-call
    // TAU initialization cannot run while holding the DB lock.
    vector<FunctionInfo*> &funcDB = TheFunctionDB();
    AtomicEventDB &eventDB = TheEventDB();

    // Snapshot DB pointers under LockDB() into plain vectors (not AtomicEventDB,
    // whose destructor invokes Tau_destructor_trigger()) and release before
    // invoking OTF2 writers so concurrent registrations cannot reallocate the
    // DB vectors and LockDB() is never held across OTF2's internal locks or I/O.
    vector<FunctionInfo*> funcs;
    vector<TauUserEvent*> events;
    {
        struct DBLockGuard {
            DBLockGuard() { RtsLayer::LockDB(); }
            ~DBLockGuard() { RtsLayer::UnLockDB(); }
        } dbLock;
        funcs.assign(funcDB.begin(), funcDB.end());
        events.assign(eventDB.begin(), eventDB.end());
    }

    // Write Region mapping table
    if (!funcs.empty()) {
        OTF2_IdMap * loc_region_map = OTF2_IdMap_Create(OTF2_ID_MAP_SPARSE, funcs.size());
        if (loc_region_map == NULL) {
            fprintf(stderr, "Unable to create OTF2_IdMap for regions of size %zu\n", funcs.size());
            abort();
        }
        const region_map_t & global_region_map_ref = global_region_map;
        for (vector<FunctionInfo*>::iterator it = funcs.begin(); it != funcs.end(); ++it) {
            FunctionInfo * fi = *it;
            if (!fi) {
                continue;
            }
            const uint64_t local_id  = fi->GetFunctionId();
            region_map_t::const_iterator global_id_iter = global_region_map_ref.find(string(fi->GetName()));
            if (global_id_iter == global_region_map_ref.end()) {
                // Skip regions registered after comms shutdown that are absent
                // from the unified global region map.
                continue;
            }
            const uint64_t global_id = global_id_iter->second;
            OTF2_EC(OTF2_IdMap_AddIdPair(loc_region_map, local_id, global_id));
        }
        const int start_loc = 0;//my_location();
        const int end_loc = start_loc + RtsLayer::getTotalThreads();
        for (int loc = start_loc; loc < end_loc; ++loc) {
            int gloc = my_real_location(my_node(),loc);
            OTF2_DefWriter* def_writer = OTF2_Archive_GetDefWriter(otf2_archive, gloc);
            OTF2_EC(OTF2_DefWriter_WriteMappingTable(def_writer, OTF2_MAPPING_REGION, loc_region_map));
        }
        OTF2_IdMap_Free(loc_region_map);
    }

    // Write Metric mapping table
    if (!events.empty()) {
        OTF2_IdMap * loc_metric_map = OTF2_IdMap_Create(OTF2_ID_MAP_SPARSE, events.size());
        if (loc_metric_map == NULL) {
            fprintf(stderr, "Unable to create OTF2_IdMap for metrics of size %zu\n", events.size());
            abort();
        }
        const otf_metric_map_t & global_metric_map_ref = global_metric_map;
        for (vector<TauUserEvent*>::iterator it = events.begin(); it != events.end(); ++it) {
            TauUserEvent * ue = *it;
            if (!ue) {
                continue;
            }
            const uint64_t local_id  = ue->GetId();
            bool monotonic = ue->IsMonotonicallyIncreasing();
            std::string name = string((ue->GetName() + (monotonic ? "M" : "N")).c_str());
            otf_metric_map_t::const_iterator global_id_iter = global_metric_map_ref.find(name);
            if (global_id_iter == global_metric_map_ref.end()) {
                // If this node has metrics that came into existence after comms shutdown,
                // we have nothing to map them to.
                continue;
            }
            const uint64_t global_id = global_id_iter->second;
            OTF2_EC(OTF2_IdMap_AddIdPair(loc_metric_map, local_id, global_id));
        }
        const int start_loc = 0;//my_location();
        const int end_loc = start_loc + RtsLayer::getTotalThreads();
        for (int loc = start_loc; loc < end_loc; ++loc) {
            int gloc = my_real_location(my_node(),loc);
            OTF2_DefWriter* def_writer = OTF2_Archive_GetDefWriter(otf2_archive, gloc);
            OTF2_EC(OTF2_DefWriter_WriteMappingTable(def_writer, OTF2_MAPPING_METRIC, loc_metric_map));
        }
        OTF2_IdMap_Free(loc_metric_map);
    }

    // Write RMA window mapping table
    if(rma_win_map.size() > 0) {
        const int start_loc = 0;//my_location();
        const int end_loc = start_loc + RtsLayer::getTotalThreads();
        int loc_tid = 0;
        for(int loc = start_loc; loc < end_loc; ++loc) {
            int gloc = my_real_location(my_node(),loc);
            rma_win_map_t * local_map = getLocalRMAWinMaps(loc_tid++);
            if(local_map == NULL) {
                continue;
            }
            OTF2_IdMap * loc_rma_map = OTF2_IdMap_Create(OTF2_ID_MAP_SPARSE, local_map->size());
            if(loc_rma_map == NULL) {
                fprintf(stderr, "Unable to create OTF2_IdMap for RMA windows of size %zu\n", local_map->size());
                abort();
            }
            OTF2_EC(OTF2_IdMap_AddIdPair(loc_rma_map, 0, 0)); // Map the COMM_WORLD to itself
            for(rma_win_map_t::const_iterator it = local_map->begin(); it != local_map->end(); ++it) {
                rma_win_triple_t local_tuple = it->first;
                const uint64_t local_id = it->second;
                rma_win_map_t::const_iterator global_it = rma_win_map.find(local_tuple);
                if(global_it == rma_win_map.end()) {
                    fprintf(stderr, "TAU: Error: local RMA win map contains active set not found in global map\n");
                    abort();
                }
                const uint64_t global_id = global_it->second;
                OTF2_EC(OTF2_IdMap_AddIdPair(loc_rma_map, local_id, global_id));
            }
            OTF2_DefWriter* def_writer = OTF2_Archive_GetDefWriter(otf2_archive, gloc);
            OTF2_EC(OTF2_DefWriter_WriteMappingTable(def_writer, OTF2_MAPPING_RMA_WIN, loc_rma_map));
            OTF2_IdMap_Free(loc_rma_map);
        }
    }

    // Close local definition writers
    const int start_loc = 0;//my_location();
    const int end_loc = start_loc + RtsLayer::getTotalThreads();
    for(int loc = start_loc; loc < end_loc; ++loc) {
        int gloc = my_real_location(my_node(),loc);
        OTF2_DefWriter* def_writer = OTF2_Archive_GetDefWriter(otf2_archive, gloc);
        OTF2_EC(OTF2_Archive_CloseDefWriter(otf2_archive, def_writer));
    }


}

static void TauTraceOTF2ExchangeStartTime() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2ExchangeStartTime()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;
    uint64_t local_start_time = start_time.load(std::memory_order_relaxed);
    if(tau_totalnodes(0, 0) == 1) {
        global_start_time = local_start_time;
    } else {
        TauCollectives_Reduce(TauCollectives_Get_World(), &local_start_time, &global_start_time, 1, TAUCOLLECTIVES_UINT64_T, TAUCOLLECTIVES_MIN, 0);
    }
#ifdef TAU_OTF2_DEBUG
    if(my_node() == 0) {
        fprintf(stderr, "Global start time is: %" PRIu64 "\n", global_start_time);
    }
#endif
}

static void TauTraceOTF2ExchangeLocations() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2ExchangeLocations()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;
    if(my_node() == 0) {
        num_locations = new int[tau_totalnodes(0,0)];
    }
    const uint32_t my_num_threads = RtsLayer::getTotalThreads();
    if(tau_totalnodes(0,0) == 1) {
        num_locations[0] = my_num_threads;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_num_threads, num_locations, 1, TAUCOLLECTIVES_UINT32_T, 0);
    }
}

static void TauTraceOTF2ExchangeEventsWritten() {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2ExchangeEventsWritten()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;
    const int nodes = tau_totalnodes(0, 0);
    int total_locs = 0;
    if(my_node() == 0) {
        for(int i = 0; i < nodes; ++i) {
            total_locs += num_locations[i];
        }
        num_events_written = new uint64_t[total_locs];
    }
    const uint32_t my_num_threads = RtsLayer::getTotalThreads();
    vector<uint64_t> my_num_events(my_num_threads, 0);
    //const int offset = my_location_offset();
    for(OTF2_LocationRef i = 0; i < my_num_threads; ++i) {
        OTF2_EvtWriter * evt_writer = OTF2_Archive_GetEvtWriter(otf2_archive, my_real_location(my_node(),i));
        TAU_ASSERT(evt_writer != NULL, "Failed to get event writer");
        OTF2_EC(OTF2_EvtWriter_GetNumberOfEvents(evt_writer, &my_num_events[i]));
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: loc %ld has written %lu events.\n", my_node(), i, my_num_events[i]);
#endif
    }

    if(nodes == 1) {
        const size_t copy_threads = std::min<size_t>(my_num_threads, total_locs);
        memcpy(num_events_written, my_num_events.data(), copy_threads * sizeof(uint64_t));
    } else {
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: Calling TauCollectives_Gatherv\n", my_node());
#endif
        TauCollectives_Gatherv(TauCollectives_Get_World(), my_num_events.data(), my_num_threads, num_events_written, num_locations, TAUCOLLECTIVES_UINT64_T, 0);
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: Back from TauCollectives_Gatherv\n", my_node());
#endif
    }

}


static void TauTraceOTF2ExchangeMetrics() {
#ifdef TAU_OTF2_DEBUG
    fprintf(stderr, "%u: TauTraceOTF2ExchangeMetrics()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;

    // Resolve the lazy-init singleton before acquiring LockDB() so first-call
    // TAU initialization cannot run while holding the DB lock.
    AtomicEventDB &eventDB = TheEventDB();

    // Snapshot TheEventDB() under LockDB() and release before serialization
    // and MPI/SHMEM collectives so concurrent registrations cannot reallocate
    // the vector and LockDB() is never held across blocking collectives.
    vector<TauUserEvent*> events;
    {
        struct DBLockGuard {
            DBLockGuard() { RtsLayer::LockDB(); }
            ~DBLockGuard() { RtsLayer::UnLockDB(); }
        } dbLock;
        events.assign(eventDB.begin(), eventDB.end());
    }

    // Collect local metric IDs and names
    const int nodes = tau_totalnodes(0, 0);
    vector<uint64_t> metric_ids;
    metric_ids.reserve(events.size());
    stringstream metrics_ss;
    for (vector<TauUserEvent*>::iterator uit = events.begin(); uit != events.end(); ++uit) {
        TauUserEvent * ue = *uit;
        if (!ue) {
            continue;
        }
        metric_ids.push_back(ue->GetId());
        metrics_seen.insert(ue->GetId());
        metrics_ss << ue->GetName();
        if (ue->IsMonotonicallyIncreasing()) {
            metrics_ss.put('M');
        } else {
            metrics_ss.put('N');
        }
        metrics_ss.put('\0');
    }
    string metric_names_str = metrics_ss.str();
    const char * my_metric_names = metric_names_str.c_str();

    // Gather the number of metrics for each rank on master
    int my_num_metrics = metric_ids.size();
    if(my_node() == 0) {
        num_metrics = new int[nodes];
    }
    if(nodes == 1) {
        num_metrics[0] = my_num_metrics;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_num_metrics, num_metrics, 1, TAUCOLLECTIVES_INT, 0);
    }

    // Gather the sizes of the metric name databases on master
    int my_metric_db_size = metric_names_str.size();
    if(my_node() == 0) {
        metric_db_sizes = new int[nodes];
    }
    if(nodes == 1) {
        metric_db_sizes[0] = my_metric_db_size;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_metric_db_size, metric_db_sizes, 1, TAUCOLLECTIVES_INT, 0);
    }

    // Exchange metric names
    int total_name_chars = 0;
    if(my_node() == 0) {
        for(int i = 0; i < nodes; ++i) {
            total_name_chars += metric_db_sizes[i];
        }
        metric_names = new char[total_name_chars];

    }
    if(nodes == 1) {
        memcpy(metric_names, my_metric_names, my_metric_db_size);
    } else {
        TauCollectives_Gatherv(TauCollectives_Get_World(), my_metric_names, my_metric_db_size, metric_names, metric_db_sizes, TAUCOLLECTIVES_CHAR, 0);
    }

    // Create and distribute a map of all metric names to global id
    char * global_metrics = NULL;
    int global_metrics_size = 0;
    if(my_node() == 0) {
        int name_offset = 0;
        set<string> unique_names;
        for(int node = 0; node < nodes; ++node) {
            const int node_num_metrics = num_metrics[node];
#ifdef TAU_OTF2_DEBUG
            fprintf(stderr, "Node %d had %d metric types\n", node, node_num_metrics);
#endif
            for(int metric = 0; metric < node_num_metrics; ++metric) {
                string name = string(metric_names+name_offset);
                name_offset += name.length() + 1;
                unique_names.insert(name);
            }
        }

        int next_id = 0;
        for(set<string>::const_iterator it = unique_names.begin(); it != unique_names.end(); it++) {
            global_metric_map[*it] = next_id++;
        }
        stringstream ss;
        for(otf_metric_map_t::const_iterator it = global_metric_map.begin(); it != global_metric_map.end(); it++) {
            ss << it->first;
            ss.put('\0');
        }
        string global_metrics_str = ss.str();
        global_metrics_size = global_metrics_str.length();
        global_metrics = (char *) malloc(global_metrics_size * sizeof(char));
        global_metrics = (char *) memcpy(global_metrics, global_metrics_str.c_str(), global_metrics_size);

    }

    if(nodes > 1) {
        TauCollectives_Bcast(TauCollectives_Get_World(), &global_metrics_size, 1, TAUCOLLECTIVES_INT, 0);
    }
    if(my_node() != 0) {
        global_metrics = (char *)malloc(global_metrics_size * sizeof(char));
    }

    if(nodes > 1 && global_metrics_size > 0) {
        TauCollectives_Bcast(TauCollectives_Get_World(), global_metrics, global_metrics_size, TAUCOLLECTIVES_CHAR, 0);
    }

    if(my_node() != 0) {
        int metric_offset = 0;
        int next_id = 0;
        while(metric_offset < global_metrics_size) {
            string name = string(global_metrics+metric_offset);
            metric_offset += name.length() + 1;
            global_metric_map[name] = next_id++;
        }
    }

    free(global_metrics);

}

static void TauTraceOTF2ExchangeRegions() {
#ifdef TAU_OTF2_DEBUG
    fprintf(stderr, "%u: TauTraceOTF2ExchangeRegions()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;

    // Resolve the lazy-init singleton before acquiring LockDB() so first-call
    // TAU initialization cannot run while holding the DB lock.
    vector<FunctionInfo*> &funcDB = TheFunctionDB();

    // Snapshot TheFunctionDB() under LockDB() and release before callsite
    // resolution and MPI/SHMEM collectives so concurrent registrations cannot
    // reallocate the vector and LockDB() is never held across BFD or collectives.
    vector<FunctionInfo*> funcs;
    {
        struct DBLockGuard {
            DBLockGuard() { RtsLayer::LockDB(); }
            ~DBLockGuard() { RtsLayer::UnLockDB(); }
        } dbLock;
        funcs.assign(funcDB.begin(), funcDB.end());
    }

    // Collect local function IDs and names
    const int nodes = tau_totalnodes(0, 0);
    vector<uint64_t> function_ids;
    function_ids.reserve(funcs.size());
    stringstream names_ss;
    stringstream groups_ss;
    char resolved_address[10240];
    for (vector<FunctionInfo*>::iterator it = funcs.begin(); it != funcs.end(); ++it) {
        FunctionInfo *fi = *it;
        if (!fi) {
            continue;
        }
        function_ids.push_back(fi->GetFunctionId());

        if (strcmp(fi->GetPrimaryGroup(), "TAU_OPENMP") == 0 && !TauEnv_get_ompt_resolve_address_eagerly()) {
          resolved_address[0] = '\0';
          Tau_ompt_resolve_callsite(*fi, resolved_address);
          string temp_ss(resolved_address);
          fi->SetName(temp_ss);
          names_ss << fi->GetName();
        } else {
         names_ss << fi->GetName();
        }
        names_ss.put('\0');

        groups_ss << fi->GetPrimaryGroup();
        groups_ss.put('\0');
    }

    string function_names_str = names_ss.str();
    const char * function_names = function_names_str.c_str();
    string group_names_str = groups_ss.str();
    const char * group_names = group_names_str.c_str();

    // Gather the number of regions for each rank on master
    int my_num_regions = function_ids.size();
    if(my_node() == 0) {
        num_regions = new int[nodes];
    }
    if(nodes == 1) {
        num_regions[0] = my_num_regions;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_num_regions, num_regions, 1, TAUCOLLECTIVES_INT, 0);
    }

    // Gather the sizes of the function name databases on master
    int my_region_db_size = function_names_str.size();
    if(my_node() == 0) {
        region_db_sizes = new int[nodes];
    }
    if(nodes == 1) {
        region_db_sizes[0] = my_region_db_size;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_region_db_size, region_db_sizes, 1, TAUCOLLECTIVES_INT, 0);
    }

    // Exchange names
    int total_name_chars = 0;
    if(my_node() == 0) {
        for(int i = 0; i < nodes; ++i) {
            total_name_chars += region_db_sizes[i];
        }
        region_names = new char[total_name_chars];

    }
    if(nodes == 1) {
        memcpy(region_names, function_names, my_region_db_size);
    } else {
        TauCollectives_Gatherv(TauCollectives_Get_World(), function_names, my_region_db_size, region_names, region_db_sizes, TAUCOLLECTIVES_CHAR, 0);
    }

    // Gather sizes of group names
    int my_group_db_size = group_names_str.size();
    if(my_node() == 0) {
        group_db_sizes = new int[nodes];
    }
    if(nodes == 1) {
        group_db_sizes[0] = my_group_db_size;
    } else {
        TauCollectives_Gather(TauCollectives_Get_World(), &my_group_db_size, group_db_sizes, 1, TAUCOLLECTIVES_INT, 0);
    }

    // Exchange group names
    int total_group_chars = 0;
    if(my_node() == 0) {
        for(int i = 0; i < nodes; ++i) {
            total_group_chars += group_db_sizes[i];
        }
        global_group_names = new char[total_group_chars];

    }
    if(nodes == 1) {
        memcpy(global_group_names, group_names, my_group_db_size);
    } else {
        TauCollectives_Gatherv(TauCollectives_Get_World(), group_names, my_group_db_size, global_group_names, group_db_sizes, TAUCOLLECTIVES_CHAR, 0);
    }

    // Create and distribute a map of all region names to global id
    char * global_regions = NULL;
    int global_regions_size = 0;
    if(my_node() == 0) {
        int name_offset = 0;
        int group_offset = 0;
        set<string> unique_names;
        for(int node = 0; node < nodes; ++node) {
            const int node_num_regions = num_regions[node];
            for(int region = 0; region < node_num_regions; ++region) {
                string name = string(region_names+name_offset);
                name_offset += name.length() + 1;
                unique_names.insert(name);
                // Node 0 also constructs for itself a map from func name -> group
                string group = string(global_group_names+group_offset);
                group_offset += group.length() + 1;
                global_group_map[group].insert(name);
            }
        }

        int next_id = 0;
        for(set<string>::const_iterator it = unique_names.begin(); it != unique_names.end(); it++) {
            global_region_map[*it] = next_id++;
        }
        stringstream ss;
        for(region_map_t::const_iterator it = global_region_map.begin(); it != global_region_map.end(); it++) {
            ss << it->first;
            ss.put('\0');
        }
        string global_regions_str = ss.str();
        global_regions_size = global_regions_str.length();
        global_regions = (char *) malloc(global_regions_size * sizeof(char));
        global_regions = (char *) memcpy(global_regions, global_regions_str.c_str(), global_regions_size);
    }

    if(nodes > 1) {
        TauCollectives_Bcast(TauCollectives_Get_World(), &global_regions_size, 1, TAUCOLLECTIVES_INT, 0);
    }
    if(my_node() != 0) {
        global_regions = (char *)malloc(global_regions_size * sizeof(char));
    }

    if(nodes > 1) {
        TauCollectives_Bcast(TauCollectives_Get_World(), global_regions, global_regions_size, TAUCOLLECTIVES_CHAR, 0);
    }

    if(my_node() != 0) {
        int region_offset = 0;
        int next_id = 0;
        while(region_offset < global_regions_size) {
            string name = string(global_regions+region_offset);
            region_offset += name.length() + 1;
            global_region_map[name] = next_id++;
        }
    }

    free(global_regions);

}

static void TauTraceOTF2ExchangeRmaWins() {
#ifdef TAU_OTF2_DEBUG
    fprintf(stderr, "%u: TauTraceOTF2ExchangeRmaWins()\n", my_node());
#endif
    TauInternalFunctionGuard protects_this_function;
    const int nodes = tau_totalnodes(0, 0);
    int total_locs = 0;
    if(my_node() == 0) {
        for(int i = 0; i < nodes; ++i) {
            total_locs += num_locations[i];
        }
        num_rma_wins = new uint64_t[total_locs];
    }

    const uint32_t my_num_threads = RtsLayer::getTotalThreads();
    vector<uint64_t> my_num_rma_wins(my_num_threads, 0);
    uint64_t my_total_rma_wins = 0;
    for(OTF2_LocationRef i = 0; i < my_num_threads; ++i) {
        if(getLocalRMAWinMaps(i) == NULL) {
            my_num_rma_wins[i] = 0;
        } else {
            my_num_rma_wins[i] = getLocalRMAWinMaps(i)->size();
        }
        my_total_rma_wins += my_num_rma_wins[i];
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: thread %lu has %" PRIu64 " RMA windows.\n", my_node(), i, my_num_rma_wins[i]);
#endif
    }

    if(nodes == 1) {
        const size_t copy_threads = std::min<size_t>(my_num_threads, total_locs);
        memcpy(num_rma_wins, my_num_rma_wins.data(), copy_threads * sizeof(uint64_t));
    } else {
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: Calling TauCollectives_Gatherv\n", my_node());
#endif
        TauCollectives_Gatherv(TauCollectives_Get_World(), my_num_rma_wins.data(), my_num_threads, num_rma_wins, num_locations, TAUCOLLECTIVES_UINT64_T, 0);
#ifdef TAU_OTF2_DEBUG
        fprintf(stderr, "%u: Back from TauCollectives_Gatherv\n", my_node());
#endif
    }

    // Now rank 0 has the number of RMA windows on each location

    total_rma_wins = 0;
    if(my_node() == 0) {
        for(int i = 0; i < total_locs; ++i) {
#ifdef TAU_OTF2_DEBUG
            fprintf(stderr, "After unification, loc %d has %" PRIu64 " RMA windows.\n", i, num_rma_wins[i]);
#endif
            total_rma_wins += num_rma_wins[i];
        }
#ifdef TAU_OTF2_DEBUG
            fprintf(stderr, "Total RMA wins: %" PRIu64 ".\n", total_rma_wins);
#endif
    }
    if(nodes > 1) {
        TauCollectives_Bcast(TauCollectives_Get_World(), &total_rma_wins, 1, TAUCOLLECTIVES_UINT64_T, 0);
    }

    if(total_rma_wins == 0) {
        return;
    }

    // Pack the RMA win tuples and IDs into array for communications
    int * my_rma_win_data = new int[my_total_rma_wins * 4];
    size_t data_offset = 0;
    for(OTF2_LocationRef i = 0; i < my_num_threads; ++i) {
        rma_win_map_t * local_map = getLocalRMAWinMaps(i);
        if(local_map == NULL) {
            continue;
        }
        for(rma_win_map_t::const_iterator it = local_map->begin(); it != local_map->end(); it++) {
            my_rma_win_data[data_offset++] = it->first.first.first;
            my_rma_win_data[data_offset++] = it->first.first.second;
            my_rma_win_data[data_offset++] = it->first.second;
            my_rma_win_data[data_offset++] = it->second;
        }
    }

    // Gather tuples and IDs on rank 0
    rma_win_data = new int[total_rma_wins * 4];
    if(nodes == 1) {
        memcpy(rma_win_data, my_rma_win_data, total_rma_wins * 4 * sizeof(int));
    } else {
        vector<int> rma_win_data_sizes(nodes, 0);
        if(my_node() == 0) {
            for(int i = 0; i < nodes; ++i) {
                rma_win_data_sizes[i] = num_rma_wins[i] * 4;
            }
        }
        TauCollectives_Gatherv(TauCollectives_Get_World(), my_rma_win_data, my_total_rma_wins*4, rma_win_data, rma_win_data_sizes.data(), TAUCOLLECTIVES_INT, 0);
    }
    delete[] my_rma_win_data;

    // Create master RMA map
    if(my_node() == 0) {
#ifdef TAU_OTF2_DEBUG
        for(int i = 0; i < total_rma_wins; ++i) {
            fprintf(stderr, "%u: RMA mapping (%d, %d, %d) -> %d\n", my_node(), rma_win_data[4*i], rma_win_data[(4*i)+1], rma_win_data[(4*i)+2], rma_win_data[(4*i)+3]);
        }
#endif
        int next_win_id = TAU_OTF2_WIN_FIRST_AVAILABLE;
        for(int i = 0; i < total_rma_wins; ++i) {
            const rma_win_triple_t triple = make_triple(rma_win_data[4*i], rma_win_data[(4*i)+1], rma_win_data[(4*i)+2]);
            rma_win_map_t::const_iterator it = rma_win_map.find(triple);
            if(it == rma_win_map.end()) {
                // First time encountering this tuple
                rma_win_map.insert(std::pair<rma_win_triple_t, uint64_t>(triple, next_win_id++));
            }
        }
    }

    // Distribute master RMA map to all ranks
    if(nodes > 0) {
        if(my_node() == 0) {
            master_rma_win_data_size = rma_win_map.size();
            master_rma_win_data = new int[master_rma_win_data_size * 4];
            size_t data_offset = 0;
#ifdef TAU_OTF2_DEBUG
            fprintf(stderr, "The master RMA window table: \n");
#endif
            for(rma_win_map_t::const_iterator it = rma_win_map.begin(); it != rma_win_map.end(); ++it) {
#ifdef TAU_OTF2_DEBUG
                //fprintf(stderr, "(%d, %d, %d) -> %" PRIu64 "\n", std::get<0>(it->first), std::get<1>(it->first), std::get<2>(it->first), it->second);
#endif
                master_rma_win_data[data_offset++] = it->first.first.first;
                master_rma_win_data[data_offset++] = it->first.first.second;
                master_rma_win_data[data_offset++] = it->first.second;
                master_rma_win_data[data_offset++] = it->second;
            }
        }
        TauCollectives_Bcast(TauCollectives_Get_World(), &master_rma_win_data_size, 1, TAUCOLLECTIVES_UINT64_T, 0);
        if(my_node() > 0) {
            master_rma_win_data = new int[master_rma_win_data_size * 4];
        }
        TauCollectives_Bcast(TauCollectives_Get_World(), master_rma_win_data, master_rma_win_data_size*4, TAUCOLLECTIVES_INT, 0);
        if(my_node() > 0) {
            for(int i = 0; i < master_rma_win_data_size; ++i) {
                const rma_win_triple_t triple = make_triple(master_rma_win_data[4*i], master_rma_win_data[(4*i)+1], master_rma_win_data[(4*i)+2]);
                rma_win_map.insert(std::pair<rma_win_triple_t, uint64_t>(triple, master_rma_win_data[(4*i)+3]));
            }
        }
    }

    // Now all the ranks have the same master table

#ifdef TAU_OTF2_DEBUG
    for(rma_win_map_t::const_iterator it = rma_win_map.begin(); it != rma_win_map.end(); ++it) {
        //fprintf(stderr, " %u: (%d, %d, %d) -> %" PRIu64 "\n", my_node(), std::get<0>(it->first), std::get<1>(it->first), std::get<2>(it->first), it->second);
    }
#endif

}

static void TauTraceOTF2DestroyRmaWins() {
    const uint32_t my_num_threads = RtsLayer::getTotalThreads();
    for(uint32_t i = 0; i < my_num_threads; ++i) {
        int loc = my_real_location(RtsLayer::myNode(), i);
        OTF2_EvtWriter* evt_writer = OTF2_Archive_GetEvtWriter(otf2_archive, loc);
        rma_win_map_t * local_map = getLocalRMAWinMaps(i);
        if(local_map != NULL) {
            for(rma_win_map_t::const_iterator it = local_map->begin(); it != local_map->end(); ++it) {
                OTF2_EC(OTF2_EvtWriter_RmaWinDestroy(evt_writer, NULL, TauTraceGetTimeStamp(0), it->second));
            }
        }
        OTF2_EC(OTF2_EvtWriter_RmaWinDestroy(evt_writer, NULL, TauTraceGetTimeStamp(0), TAU_OTF2_COMM_WIN));
    }

}

void TauTraceOTF2ShutdownComms(int tid) {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2ShutdownComms(%d)\n", my_node(), tid);
#endif
    TauInternalFunctionGuard protects_this_function;

#ifdef TAU_OTF2_DEBUG
    fprintf(stderr, "% d %d %d\n", (int)otf2_initialized.load(std::memory_order_relaxed),
            (int)otf2_finished.load(std::memory_order_relaxed),
            (int)otf2_comms_shutdown.load(std::memory_order_relaxed));
#endif

    if(!otf2_initialized.load(std::memory_order_acquire) ||
       otf2_finished.load(std::memory_order_acquire) ||
       otf2_comms_shutdown.load(std::memory_order_acquire)) {
        return;
    }

#if defined(TAU_MPI) || defined(TAU_SHMEM)
  // The event file for a thread needs to be written by that thread, so we write
  // the temporary buffers the first time we get an event from that thread after
  // intialization has completed.
  // We need to do this check here, because some threads may start before MPI/OTF2
  // initialization, and end after MPI/OTF2 finalization.  We want to capture them.
  // The progress threads in Open MPI 4 are such threads.
  if(TauEnv_get_set_node()==-1){
    // Read thread count under LockDB() to match getOtf2ThreadData()'s
    // locking invariant, then release before writing OTF2 buffers.
    OTF2ThreadList& threadData = Tau_otf2_getThreadData();
    int threadCount = 0;
    {
      struct DBLockGuard {
        DBLockGuard() { RtsLayer::LockDB(); }
        ~DBLockGuard() { RtsLayer::UnLockDB(); }
      } dbLock;
      threadCount = (int)threadData.size();
    }
    for (int tid = 0; tid < threadCount; tid++) {//TODO: DYNATHREAD
      if(!getBuffersWritten(tid)) {
        TauTraceOTF2WriteTempBuffer(tid, my_node());
      }
    }
  }
#endif
    const int nodes = tau_totalnodes(0, 0);
    if(TauEnv_get_set_node()==-1){
      TauCollectives_Barrier(TauCollectives_Get_World());
    }
    otf2_disable.store(true, std::memory_order_release);
    // Now everyone is at the beginning of MPI_Finalize()
    finalizeCallSites_if_necessary();
//#if defined(TAU_MPI) || defined(TAU_SHMEM)
#if defined(TAU_SHMEM)
    TauTraceOTF2DestroyRmaWins();
#endif
    TauTraceOTF2ExchangeStartTime();
    TauTraceOTF2ExchangeLocations();
    TauTraceOTF2ExchangeEventsWritten();
    TauTraceOTF2ExchangeRegions();
    TauTraceOTF2ExchangeMetrics();
#if defined(TAU_SHMEM)
    TauTraceOTF2ExchangeRmaWins();
#endif
    if(TauEnv_get_set_node()==-1){
      TauCollectives_Finalize();
    }
    // Publish comms shutdown with release semantics after metrics_seen is
    // populated so worker threads observing true see the complete set.
    otf2_comms_shutdown.store(true, std::memory_order_release);
    otf2_disable.store(false, std::memory_order_release);
    if (end_time == 0) {
      end_time = TauTraceGetTimeStamp(0) ;
	  //printf("Setting End 1! %lu\n", end_time);
    }

    // Don't close the trace here -- events can still come in after comms shutdown
    // (in particular, exit from main and exit from .TAU application)
    //TauTraceOTF2Close(tid);
}

void TauTraceOTF2ToggleFlushAtExit(bool value) {
    otf2_flushing_at_exit.store(value, std::memory_order_relaxed);
}

/* Close the trace */
void TauTraceOTF2Close(int tid) {
#ifdef TAU_OTF2_DEBUG
  fprintf(stderr, "%u: TauTraceOTF2Close(%d)\n", my_node(), tid);
#endif
    TauInternalFunctionGuard protects_this_function;
    if(tid != 0 || otf2_finished.load(std::memory_order_acquire) || !otf2_initialized.load(std::memory_order_acquire)) {
        return;
    }
#if defined(TAU_CUPTI) || defined(TAU_ENABLE_ROCTRACER)
    TauTraceOTF2ToggleFlushAtExit(true);
    Tau_flush_gpu_activity();
    TauTraceOTF2ToggleFlushAtExit(false);
    //printf("TAU: OTF2 Trace closing!\n");
#endif

    if(!otf2_comms_shutdown.load(std::memory_order_acquire)) {
        TauTraceOTF2ShutdownComms(tid);
    }

    otf2_finished.store(true, std::memory_order_release);
    otf2_initialized.store(false, std::memory_order_release);
    // Invalidate all per-thread cached OTF2_EvtWriter pointers before closing
    // the archive without performing cross-thread writes to otf2_thread_data.
    otf2_archive_gen.fetch_add(1, std::memory_order_release);
    if (end_time == 0) {
        end_time = TauTraceGetTimeStamp(0);
	    //printf("Setting End2! %lu\n", end_time);
    }

    // Write definitions file
    if(my_node() < 1) {
        TauTraceOTF2WriteGlobalDefinitions();
    }
    TauTraceOTF2WriteLocalDefinitions();

#ifdef TAU_OTF2_DEBUG
    const uint32_t my_num_threads = RtsLayer::getTotalThreads();
    for(uint32_t i = 0; i < my_num_threads; ++i) {
        OTF2_LocationRef loc = my_real_location(RtsLayer::myNode(), i);
        OTF2_EvtWriter* evt_writer = OTF2_Archive_GetEvtWriter(otf2_archive, loc);
        uint64_t num_events = 0;
        OTF2_EC(OTF2_EvtWriter_GetNumberOfEvents(evt_writer, &num_events));
        fprintf(stderr, "%u: When closing loc %" PRIu64 ", num events is %" PRIu64 "\n", my_node(), loc, num_events);
        OTF2_Archive_CloseEvtWriter(otf2_archive, evt_writer);
    }
#endif

    OTF2_EC(OTF2_Archive_CloseEvtFiles(otf2_archive));
    OTF2_EC(OTF2_Archive_Close(otf2_archive));
    otf2_archive = NULL;

    delete[] num_locations;
    delete[] num_events_written;
    delete[] num_regions;
    delete[] region_db_sizes;
    delete[] region_names;
    delete[] group_db_sizes;
    delete[] global_group_names;
    delete[] num_metrics;
    delete[] metric_db_sizes;
    delete[] metric_names;

}


