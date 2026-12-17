/****************************************************************************
 **			TAU Portable Profiling Package			   **
 **			http://www.cs.uoregon.edu/research/tau	           **
 *****************************************************************************
 **    Copyright 2010  						   	   **
 **    Department of Computer and Information Science, University of Oregon **
 **    Advanced Computing Laboratory, Los Alamos National Laboratory        **
 ****************************************************************************/
/****************************************************************************
 **	File 		: TauIoWrap.cpp  				   **
 **	Description 	: TAU Profiling Package				   **
 **	Contact		: tau-bugs@cs.uoregon.edu               	   **
 **	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
 **                                                                         **
 **      Description     : io wrapper                                       **
 **                                                                         **
 ****************************************************************************/
#include <TAU.h>
#include <Profile/TauInit.h>
#include <Profile/TauIoWrap.h>
#include <Profile/TauPin.h>
#include <stdio.h>
#include <atomic>
#include <mutex>
#include <vector>
#include <deque>
#include <utility>
#include <string>
#ifndef TAU_WINDOWS
#include <sys/time.h>
#endif


using namespace std;
using namespace tau;

/* Leaf lock protecting TheIoWrapEvents() and TheFidMap(). Must never be held
 * across TAU API calls that acquire other locks (e.g. Tau_get_context_userevent
 * or RtsLayer::LockDB) to prevent lock-order inversions. Initialized before
 * TheIoWrapEvents() and TheFidMap() so it outlives them during teardown. */
static std::mutex & TheIoWrapMutex() {
    static std::mutex mtx;
    return mtx;
}

struct TauFidMap : public std::map<int, const char *> {
    TauFidMap() {
        (void)TheIoWrapMutex();
    }
    ~TauFidMap() {
        Tau_destructor_trigger();
    }
};

TauFidMap & TheFidMap() {
    static TauFidMap fidMap;
    return fidMap;
}

static std::atomic<int> lightsOut{0};

const char * Tau_get_pathname_from_fid(int fid) {
    static const char * empty = "";
    if (fid == 0 || lightsOut.load(std::memory_order_acquire)) {
        return empty;
    }
    std::lock_guard<std::mutex> lock(TheIoWrapMutex());
    TauFidMap const & fidMap = TheFidMap();
    TauFidMap::const_iterator it = fidMap.find(fid);
    if (it == fidMap.end()) {
        return empty;
    }
    return it->second;
}


#define dprintf TAU_VERBOSE

const char * iowrap_event_names[NUM_EVENTS] = {
    "Write Bandwidth (MB/s)",
    "Bytes Written",
    "Read Bandwidth (MB/s)",
    "Bytes Read"
};

void * global_write_bandwidth = 0;
void * global_read_bandwidth = 0;
void * global_bytes_written = 0;
void * global_bytes_read = 0;

/*********************************************************************
 * IOvector subclasses vector to provide custom constructor/destructor
 * to enable/disable wrapping
 ********************************************************************/
struct IOvector : public vector<AtomicEventDB>
{
  IOvector(int farg) : vector<AtomicEventDB>(farg) {
    (void)TheIoWrapMutex();
    lightsOut.store(0, std::memory_order_release);
  }
  ~IOvector() {
    lightsOut.store(1, std::memory_order_release);
  }
};

/*********************************************************************
 * Return the set of events, must be done as a static returned because
 * the wrapped routines may be called during the initializers of other
 * shared libraries and may be before our global_ctors_aux() call
 ********************************************************************/
static IOvector & TheIoWrapEvents()
{
  static IOvector iowrap_events(4);
  return iowrap_events;
}

/*Constructor ensures main thread identification before main() call
  Used by checkPassThrough */
static thread_local bool iowrap_is_main_thread=false;
struct TagMainThread {
    TagMainThread() {
        iowrap_is_main_thread = true;
    }
};
static TagMainThread tag_main_thread_instance;
/*********************************************************************
 * return whether we should pass through and not track the IO
 ********************************************************************/
extern "C"
int Tau_iowrap_checkPassThrough()
{

    /* Volitile checks. These must be evaluatd every time*/
    if (lightsOut.load(std::memory_order_relaxed) || (Tau_global_get_insideTAU() > 0)) {
        return 1;
    }

    /* Latch for initialization checks. Once the thread is ready, we don't need to check again */
    static thread_local bool iowrap_thread_ready = false;

    if (!iowrap_thread_ready) {
        //Global initialization checks
        if (Tau_init_initializingTAU() || !Tau_init_check_initialized()) {
            return 1;
        }
        
        // MPI initialzied?
        if (Tau_get_node() == -1) {
            return 1;
        }
        
        // Thread ready?
        if (Tau_get_thread() == 0 && !iowrap_is_main_thread) {
            return 1;
        }
        
        // Valid thread confirmed
        iowrap_thread_ready = true;
    }

    return 0;
}

/*********************************************************************
 * register the different events (read/write/etc) for a file descriptor
 ********************************************************************/
extern "C"
void Tau_iowrap_registerEvents(int fid, const char *pathname)
{
  if (lightsOut.load(std::memory_order_acquire)) {
    return;
  }

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  /* Resolve context user events and duplicate the pathname BEFORE taking
   * TheIoWrapMutex(). Tau_get_context_userevent() acquires its own mutex
   * and then RtsLayer::LockDB(); holding RtsLayer::LockDB() or another lock
   * across it causes an AB-BA deadlock with concurrent callers of
   * Tau_get_context_userevent(). */
  const char *path_copy = strdup(pathname);
  void *events[NUM_EVENTS];
  size_t path_len = strlen(pathname);
  for (int i = 0; i < NUM_EVENTS; i++) {
    events[i] = 0;
    std::string ename;
    ename.reserve(strlen(iowrap_event_names[i]) + 8 + path_len);
    ename.append(iowrap_event_names[i]);
    ename.append(" <file=");
    ename.append(pathname, path_len);
    ename.push_back('>');
    Tau_get_context_userevent(&events[i], ename.c_str());
  }

  {
    std::lock_guard<std::mutex> lock(TheIoWrapMutex());
    if (lightsOut.load(std::memory_order_relaxed)) {
      free(const_cast<char *>(path_copy));
      return;
    }
    // save the pathname so we can look it up later
    TheFidMap()[fid] = path_copy;

    IOvector & iowrap_events = TheIoWrapEvents();
    dprintf("Asked to register %d with %s (current size=%d)\n", fid, pathname, iowrap_events[0].size());
    int idx = fid + 1;    // skip the "unknown" descriptor

    for (int i = 0; i < NUM_EVENTS; i++) {
      TauUserEvent *unknown_ptr = 0;
      if (iowrap_events[i].size() > 0) {
        unknown_ptr = iowrap_events[i][0];
      }
      while ((int)(iowrap_events[i].size()) <= idx) {
        iowrap_events[i].push_back(unknown_ptr);
        if ((int)(iowrap_events[i].size() - 1) != idx) {
          dprintf("Registering %d with unknown\n", iowrap_events[i].size() - 2);
        }
      }
      iowrap_events[i][idx] = (TauUserEvent*)events[i];
    }
  }
  dprintf("Registering %d with %s\n", fid, pathname);
}

/*********************************************************************
 * unregister events for a file descriptor
 ********************************************************************/
extern "C" void Tau_iowrap_unregisterEvents(unsigned int fid)
{
  if (lightsOut.load(std::memory_order_acquire)) {
    return;
  }

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  std::lock_guard<std::mutex> lock(TheIoWrapMutex());
  if (lightsOut.load(std::memory_order_relaxed)) {
    return;
  }

  IOvector & iowrap_events = TheIoWrapEvents();
  dprintf("Un-registering %d\n", fid);
  fid++;    // skip the "unknown" descriptor

  for (int i = 0; i < NUM_EVENTS; i++) {
    TauUserEvent *unknown_ptr = 0;
    if (iowrap_events[i].size() >= 1) {
      unknown_ptr = iowrap_events[i][0];
    }
    while (iowrap_events[i].size() <= fid) {
      iowrap_events[i].push_back(unknown_ptr);
    }
    iowrap_events[i][fid] = unknown_ptr;
  }
}

/*********************************************************************
 * Tau_iowrap_dupEvents takes care of the associating the events with the
 * new file descriptor obtained by using dup/dup2 calls.
 ********************************************************************/
extern "C" void Tau_iowrap_dupEvents(unsigned int oldfid, unsigned int newfid)
{
  if (lightsOut.load(std::memory_order_acquire)) {
    return;
  }

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  std::lock_guard<std::mutex> lock(TheIoWrapMutex());
  if (lightsOut.load(std::memory_order_relaxed)) {
    return;
  }

  IOvector & iowrap_events = TheIoWrapEvents();
  dprintf("dup (old=%d, new=%d)\n", oldfid, newfid);
  oldfid++;    // skip the "unknown" descriptor
  newfid++;

  for (int i = 0; i < NUM_EVENTS; i++) {
    TauUserEvent *unknown_ptr = iowrap_events[i].empty() ? 0 : iowrap_events[i][0];
    while (iowrap_events[i].size() <= newfid) {
      iowrap_events[i].push_back(unknown_ptr);
    }
    iowrap_events[i][newfid] = (oldfid < iowrap_events[i].size()) ? iowrap_events[i][oldfid] : unknown_ptr;
  }
}

/*********************************************************************
 * initializer
 ********************************************************************/
extern "C" void Tau_iowrap_checkInit()
{
  static std::atomic<bool> init_done{false};
  static std::mutex init_mutex;
  static thread_local bool seen{false};

  if (seen) {
    return;
  }

  if (!init_done.load(std::memory_order_acquire)) {
    bool did_init = false;
    {
      /* Hold insideTAU > 0 before taking init_mutex so any nested I/O emitted
       * during Tau_init_initializeTAU() or event registration passes straight
       * through checkPassThrough() instead of re-entering init_mutex or reading
       * partially populated IOvector entries. */
      TauInternalFunctionGuard protects_this_function;
      std::lock_guard<std::mutex> lock(init_mutex);
      if (!init_done.load(std::memory_order_relaxed)) {
        global_write_bandwidth = 0;
        global_read_bandwidth = 0;
        global_bytes_written = 0;
        global_bytes_read = 0;

        Tau_init_initializeTAU();
        Tau_iowrap_registerEvents(-1, "unknown");
        Tau_iowrap_registerEvents(0, "stdin");
        Tau_iowrap_registerEvents(1, "stdout");
        Tau_iowrap_registerEvents(2, "stderr");
        Tau_get_context_userevent(&global_write_bandwidth, "Write Bandwidth (MB/s)");
        Tau_get_context_userevent(&global_read_bandwidth, "Read Bandwidth (MB/s)");
        Tau_get_context_userevent(&global_bytes_written, "Bytes Written");
        Tau_get_context_userevent(&global_bytes_read, "Bytes Read");

        init_done.store(true, std::memory_order_release);
        did_init = true;
      }
    }
    if (did_init) {
      seen = true;
      Tau_create_top_level_timer_if_necessary();
      return;
    }
  }

  // Never explicitly register the main thread: it is implicitly TAU thread 0,
  // and calling Tau_register_thread() on it here would hand it a different,
  // non-zero thread id partway through execution (e.g. after a pthread created
  // via the wrapped pthread_create() happened to perform I/O first and consumed
  // this one-time initialization). That would desync any timers already pushed
  // under the implicit id 0 from timers/stops looked up under the new id.
  seen = true;
  if (!iowrap_is_main_thread &&
      Tau_init_check_initialized() && !Tau_global_getLightsOut()) {
    /* Set seen=true before calling functions that may trigger IO.  Without
     * this guard, any IO intercepted during Tau_register_thread() (e.g.
     * from the TAU_VERBOSE call inside it) would re-enter this function
     * with seen=false, causing infinite recursion and a stack overflow.
     * Also increment insideTAU so that any such IO passes straight through
     * the wrapper without being tracked during thread registration. */
    Tau_global_incr_insideTAU();
    Tau_register_thread();
    Tau_global_decr_insideTAU();
    Tau_create_top_level_timer_if_necessary();
  }
}

/*********************************************************************
 * Get the user event for the given type of event and file descriptor
 ********************************************************************/
extern "C" void *Tau_iowrap_getEvent(event_type type, unsigned int fid)
{
  if (lightsOut.load(std::memory_order_acquire)) {
    return NULL;
  }

  void *event = NULL;
  bool unknown = false;
  {
    std::lock_guard<std::mutex> lock(TheIoWrapMutex());
    if (lightsOut.load(std::memory_order_relaxed)) {
      return NULL;
    }
    IOvector const & iowrap_events = TheIoWrapEvents();
    unsigned int idx = fid + 1;    // skip the "unknown" descriptor

    if (idx >= iowrap_events[(int)type].size()) {
      unknown = true;
      idx = 0;    // use the "unknown" descriptor
    }
    if (!iowrap_events[(int)type].empty()) {
      event = iowrap_events[(int)type][idx];
    }
  }
  if (unknown) {
    dprintf("************** unknown fid! %u\n", fid);
  }
  return event;
}

enum io_event_kind {
    TAU_IO_EVENT_KIND_READ,
    TAU_IO_EVENT_KIND_WRITE,
    TAU_IO_NUM_EVENT_KINDS
};

struct tau_io_wrapper_event {
    struct timeval t1;
    struct timeval t2;
};

#if defined(TAU_USE_TLS) && !defined(TAU_INTEL_COMPILER)
// thread local storage
static tau_io_wrapper_event * tau_get_io_event_record(void)
{
  static __thread tau_io_wrapper_event * io_wrapper_event_tls = NULL;
  if(io_wrapper_event_tls == NULL) {
    io_wrapper_event_tls = new tau_io_wrapper_event[TAU_IO_NUM_EVENT_KINDS];
  }
  return io_wrapper_event_tls;
}

typedef std::map<std::string, void*> tfio_write_bytes_map_t;

// thread local storage
static tfio_write_bytes_map_t * tau_tfio_write_bytes_map(void)
{
  static __thread tfio_write_bytes_map_t * tfio_write_bytes_map_tls = NULL;
  if(tfio_write_bytes_map_tls == NULL) {
    tfio_write_bytes_map_tls = new tfio_write_bytes_map_t();
  }
  return tfio_write_bytes_map_tls;
}


typedef std::map<std::string, void*> tfio_write_bw_map_t;

// thread local storage
static tfio_write_bw_map_t * tau_tfio_write_bw_map(void)
{
  static __thread tfio_write_bw_map_t * tfio_write_bw_map_tls = NULL;
  if(tfio_write_bw_map_tls == NULL) {
    tfio_write_bw_map_tls = new tfio_write_bw_map_t();
  }
  return tfio_write_bw_map_tls;
}

typedef std::map<std::string, void*> tfio_read_bytes_map_t;

// thread local storage
static tfio_read_bytes_map_t * tau_tfio_read_bytes_map(void)
{
  static __thread tfio_read_bytes_map_t * tfio_read_bytes_map_tls = NULL;
  if(tfio_read_bytes_map_tls == NULL) {
    tfio_read_bytes_map_tls = new tfio_read_bytes_map_t();
  }
  return tfio_read_bytes_map_tls;
}


typedef std::map<std::string, void*> tfio_read_bw_map_t;

// thread local storage
static tfio_read_bw_map_t * tau_tfio_read_bw_map(void)
{
  static __thread tfio_read_bw_map_t * tfio_read_bw_map_tls = NULL;
  if(tfio_read_bw_map_tls == NULL) {
    tfio_read_bw_map_tls = new tfio_read_bw_map_t();
  }
  return tfio_read_bw_map_tls;
}



extern "C" {

void Tau_app_report_file_read_start(const char * name, size_t size) {
    TAU_START("TensorFlow File Read");
    tau_io_wrapper_event * tau_io_event_record_arr = tau_get_io_event_record();
    gettimeofday(&(tau_io_event_record_arr[TAU_IO_EVENT_KIND_READ].t1), 0);
    tfio_read_bytes_map_t * tfio_read_bytes_map = tau_tfio_read_bytes_map();
    std::string nameStr = std::string(name);
    if(tfio_read_bytes_map->find(nameStr) == tfio_read_bytes_map->end()) {
        void *event = 0;
        char ename[4096];
        snprintf(ename, sizeof(ename), "TensorFlow File Read Bytes <file=%s>", name);
        Tau_get_context_userevent(&event, ename);
        tfio_read_bytes_map->insert(std::pair<std::string, void *>(nameStr, event));
    }
    tfio_read_bw_map_t * tfio_read_bw_map = tau_tfio_read_bw_map();
    if(tfio_read_bw_map->find(nameStr) == tfio_read_bw_map->end()) {
        void *event = 0;
        char ename[4096];
        snprintf(ename, sizeof(ename), "TensorFlow File Read Bandwidth <file=%s>", name);
        Tau_get_context_userevent(&event, ename);
        tfio_read_bw_map->insert(std::pair<std::string, void *>(nameStr, event));
    }
}

void Tau_app_report_file_read_stop(const char * name, size_t size) {
    TAU_STOP("TensorFlow File Read");
    tau_io_wrapper_event * tau_io_event_record_arr = tau_get_io_event_record();
    gettimeofday(&(tau_io_event_record_arr[TAU_IO_EVENT_KIND_READ].t2), 0);

    tfio_read_bytes_map_t * tfio_read_bytes_map = tau_tfio_read_bytes_map();
    std::string nameStr = std::string(name);
    tfio_read_bytes_map_t::const_iterator it = tfio_read_bytes_map->find(nameStr);
    if(it == tfio_read_bytes_map->end()) {
        fprintf(stderr, "TAU: ERROR: File read stop seen for %s without start!\n", name);
        return;
    }
    void * bytesEvent = it->second;

    tfio_read_bw_map_t * tfio_read_bw_map = tau_tfio_read_bw_map();
    tfio_read_bw_map_t::const_iterator it2 = tfio_read_bw_map->find(nameStr);
    if(it2 == tfio_read_bw_map->end()) {
        fprintf(stderr, "TAU: ERROR: File read stop seen for %s without start!\n", name);
        return;
    }
    void * bwEvent = it2->second;

    struct timeval t1 = tau_io_event_record_arr[TAU_IO_EVENT_KIND_READ].t1;
    struct timeval t2 = tau_io_event_record_arr[TAU_IO_EVENT_KIND_READ].t2;
    double readTime = (double) (t2.tv_sec - t1.tv_sec) * 1.0e6 + (t2.tv_usec - t1.tv_usec);
    double bw = size/readTime;

    TAU_CONTEXT_EVENT(bytesEvent, size);
    TAU_CONTEXT_EVENT(bwEvent, bw);

}

void Tau_app_report_file_write_start(const char * name, size_t size) {
    TAU_START("TensorFlow File Write");
    tau_io_wrapper_event * tau_io_event_record_arr = tau_get_io_event_record();
    gettimeofday(&(tau_io_event_record_arr[TAU_IO_EVENT_KIND_WRITE].t1), 0);
    tfio_write_bytes_map_t * tfio_write_bytes_map = tau_tfio_write_bytes_map();
    std::string nameStr = std::string(name);
    if(tfio_write_bytes_map->find(nameStr) == tfio_write_bytes_map->end()) {
        void *event = 0;
        char ename[4096];
        snprintf(ename, sizeof(ename), "TensorFlow File Write Bytes <file=%s>", name);
        Tau_get_context_userevent(&event, ename);
        tfio_write_bytes_map->insert(std::pair<std::string, void *>(nameStr, event));
    }
    tfio_write_bw_map_t * tfio_write_bw_map = tau_tfio_write_bw_map();
    if(tfio_write_bw_map->find(nameStr) == tfio_write_bw_map->end()) {
        void *event = 0;
        char ename[4096];
        snprintf(ename, sizeof(ename), "TensorFlow File Write Bandwidth <file=%s>", name);
        Tau_get_context_userevent(&event, ename);
        tfio_write_bw_map->insert(std::pair<std::string, void *>(nameStr, event));
    }
}

void Tau_app_report_file_write_stop(const char * name, size_t size) {
    TAU_STOP("TensorFlow File Write");
    tau_io_wrapper_event * tau_io_event_record_arr = tau_get_io_event_record();
    gettimeofday(&(tau_io_event_record_arr[TAU_IO_EVENT_KIND_WRITE].t2), 0);

    tfio_write_bytes_map_t * tfio_write_bytes_map = tau_tfio_write_bytes_map();
    std::string nameStr = std::string(name);
    tfio_write_bytes_map_t::const_iterator it = tfio_write_bytes_map->find(nameStr);
    if(it == tfio_write_bytes_map->end()) {
        fprintf(stderr, "TAU: ERROR: File write stop seen for %s without start!\n", name);
        return;
    }
    void * bytesEvent = it->second;

    tfio_write_bw_map_t * tfio_write_bw_map = tau_tfio_write_bw_map();
    tfio_write_bw_map_t::const_iterator it2 = tfio_write_bw_map->find(nameStr);
    if(it2 == tfio_write_bw_map->end()) {
        fprintf(stderr, "TAU: ERROR: File write stop seen for %s without start!\n", name);
        return;
    }
    void * bwEvent = it2->second;

    struct timeval t1 = tau_io_event_record_arr[TAU_IO_EVENT_KIND_WRITE].t1;
    struct timeval t2 = tau_io_event_record_arr[TAU_IO_EVENT_KIND_WRITE].t2;
    double writeTime = (double) (t2.tv_sec - t1.tv_sec) * 1.0e6 + (t2.tv_usec - t1.tv_usec);
    double bw = size/writeTime;

    TAU_CONTEXT_EVENT(bytesEvent, size);
    TAU_CONTEXT_EVENT(bwEvent, bw);
}

void Tau_app_report_file_open_start(const char * name) {
    TAU_START("TensorFlow File Open");
}

void Tau_app_report_file_open_stop(const char * name) {
    TAU_STOP("TensorFlow File Open");
}

void Tau_app_report_file_close_start(const char * name) {
    TAU_START("TensorFlow File Close");
}

void Tau_app_report_file_close_stop(const char * name) {
    TAU_STOP("TensorFlow File Close");
}

void Tau_app_report_file_flush_start(const char * name) {
    TAU_START("TensorFlow File Flush");
}

void Tau_app_report_file_flush_stop(const char * name) {
    TAU_STOP("TensorFlow File Flush");
}


}
#endif // TAU_USE_TLS
