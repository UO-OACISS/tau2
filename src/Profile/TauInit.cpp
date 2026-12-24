/****************************************************************************
 **			TAU Portable Profiling Package			   **
 **			http://www.cs.uoregon.edu/research/tau	           **
 *****************************************************************************
 **    Copyright 2008  						   	   **
 **    Department of Computer and Information Science, University of Oregon **
 **    Advanced Computing Laboratory, Los Alamos National Laboratory        **
 **    Forschungszentrum Juelich                                            **
 ****************************************************************************/
/****************************************************************************
 **	File 		: TauInit.cpp 			        	   **
 **	Description 	: TAU Profiling Package				   **
 **	Author		: Alan Morris					   **
 **	Contact		: tau-bugs@cs.uoregon.edu               	   **
 **	Documentation	: See http://www.cs.uoregon.edu/research/tau       **
 **                                                                         **
 **      Description     : TAU initialization                               **
 **                                                                         **
 ****************************************************************************/

#ifdef __APPLE__
#define _XOPEN_SOURCE 700 /* Single UNIX Specification, Version 3 */
#endif /* __APPLE__ */

#include <TAU.h>
#include <stdlib.h>
#include <stdio.h>
#include <signal.h>
#include <atomic>
//#if !defined(TAU_WINDOWS) && !defined(TAU_ANDROID)
//#include <ucontext.h>
//#endif //TAU_WINDOWS
#include <string.h>

#ifndef TAU_WINDOWS
#include <unistd.h>
#include <strings.h> /* For strcasecmp() on POSIX systems */
#else
/* For Windows, define strcasecmp as _stricmp */
#define strcasecmp _stricmp
#endif

#include <Profile/TauEnv.h>
#include <Profile/TauMetrics.h>
#include <Profile/TauSampling.h>
#include <Profile/TauSnapshot.h>
#include <Profile/TauMetaData.h>
#include <Profile/TauInit.h>
#include <Profile/TauMemory.h>
#include <Profile/TauBacktrace.h>
#include <Profile/TauUtil.h>

#ifdef TAU_VAMPIRTRACE
#include <Profile/TauVampirTrace.h>
#else /* TAU_VAMPIRTRACE */
#ifdef TAU_EPILOG
#include "elg_trc.h"
#endif /* TAU_EPILOG */
#endif /* TAU_VAMPIRTRACE */

#ifdef TAU_SCOREP
#include <Profile/TauSCOREP.h>
#endif

#ifdef TAU_CUPTI
#include <Profile/CuptiLayer.h>
#include <Profile/CuptiPCSampling.h>
#endif //TAU_CUPTI

#ifdef TAU_ANDROID

#include <errno.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <arpa/inet.h>

/* There are something underhood TAU_VERBOSE which we don't want in Alfred */
#include <android/log.h>
#define LOGV(...) //__android_log_print(ANDROID_LOG_VERBOSE, "TAU", __VA_ARGS__)

#endif

#include <Profile/TauPlugin.h>
#include <Profile/TauPluginInternals.h>

#include <vector>
/* Added for backtrace support */
// #include <execinfo.h>

using namespace std;

#ifndef TAU_WINDOWS
typedef void (*tau_sighandler_t)(int, siginfo_t*, void*);
#endif

#if defined(TAU_STRSIGNAL_OK)
#if defined(__PGI)
extern "C" char *strsignal(int sig) __THROW;
#else
extern "C" char *strsignal(int sig);
#endif /* __PGI */
#endif /* TAU_STRSIGNAL_OK */

extern "C" void Tau_stack_initialization();
extern "C" void Tau_userevent_initialize(void);
extern "C" int Tau_compensate_initialization();
extern "C" int Tau_profiler_initialization();
extern "C" void Tau_profile_exit_all_threads();
extern "C" int Tau_dump_callpaths();
//extern "C" int Tau_initialize_collector_api(void);

extern "C" int Tau_show_profiles();

/* This vector of function pointers is used so that some TAU functionality
 * that needs to be executed after TAU metrics are configured can be called
 * as a callback after the metric subsystem is ready. */
std::vector<void (*)(void)> Tau_post_init_functions;
void Tau_register_post_init_callback(void (*function)()) {
    Tau_post_init_functions.push_back(function);
}
void Tau_call_post_init_callbacks() {
    for (size_t i = 0 ; i < Tau_post_init_functions.size() ; i++ ) {
        Tau_post_init_functions[i]();
    }
}

// True if TAU is fully initialized
int& tau_initialized() {
  static int _tau_initialized = 0;
  return _tau_initialized;
}

// True if TAU is initializing
int& initializing() {
  static int _initializing = 0;
  return _initializing;
}

// True if currently inside Tau_init_initializeTAU()
// This is different from tau_initialized() which becomes true partway
// through Tau_init_initializeTAU(), at the point when timers can be
// created.
int& tau_inside_initialize() {
  static int _tau_inside_initialize = 0;
  return _tau_inside_initialize;
}

int Tau_get_inside_initialize() {
  return tau_inside_initialize();
}

// Rely on the dl auditor (src/wrapper/taupreload) to set dl_initialized
// if the audit feature is available (GLIBC version 2.4 or greater).
// DO NOT declare static!
#ifdef TAU_TRACK_LD_LOADER
int dl_initialized = 0;
#else
int dl_initialized = 1;
#endif


static void trim_trailing_whitespace(char* str) {
    if (str == NULL) return;
    int len = strlen(str);
    while (len > 0 && isspace((unsigned char)str[len - 1])) {
        str[--len] = '\0';
    }
}

/**
 * Reads and processes a TAU control file to dynamically change profiling settings.
 *
 * NOTE ON FILE LIFECYCLE MANAGEMENT:
 * This function does not rename or delete the control file after
 * processing. It is the responsibility of the external user or script to manage
 * the state of this file.
 *
 * To ensure all ranks/threads in a job process the exact same command set, the
 * following "atomic update" procedure is recommended:
 *
 * 1.  Write the desired commands to a temporary file (e.g., commands.tmp).
 *
 * 2.  Once the file is complete, use the 'mv' command to atomically rename it
 *     to the target control file path (e.g., 'mv commands.tmp .tau_command.conf').
 *     The 'rename' operation is atomic on POSIX filesystems, guaranteeing that
 *     no rank will read a partially written or incomplete file. Do not use 'cp'.
 *
 * 3.  Send the signal after the rename operation is complete.
 *
 * 4.  The external script is responsible for deleting or clearing the control
 *     file before the next signal is sent to prevent reprocessing old commands.
 */
 void TauRunControlFile() {
    // Get the path from the environment wrapper function.
    const char* control_file_path = TauEnv_get_control_file();

    if (control_file_path == NULL || *control_file_path == '\0') {
        fprintf(stderr, "TAU ERROR: SIGUSR1 action is 'RunControlFile' but no control file path is set.\n");
        return;
    }

    // Verify the file exists and open it.
    FILE* fp = fopen(control_file_path, "r");
    if (fp == NULL) {
        // This is not necessarily an error. The user may not have created the file yet.
        fprintf(stderr, "TAU INFO: Control file '%s' not found, nothing to do.\n", control_file_path);
        return;
    }

    fprintf(stderr, "TAU INFO: Processing control file '%s'...\n", control_file_path);

    char line_buffer[2048];

    // Read the file line-by-line.
    while (fgets(line_buffer, sizeof(line_buffer), fp)) {
        char* line_ptr = line_buffer;

        // Skip leading whitespace
        while (isspace(*line_ptr)) line_ptr++;

        // Skip comments and empty lines
        if (*line_ptr == '#' || *line_ptr == '\0') {
            continue;
        }
        
        // Trim trailing whitespace/newline from the whole line
        trim_trailing_whitespace(line_ptr);

        char* command = line_ptr;
        char* arg = NULL;

        // Check for a arg using the ':' delimiter
        char* colon = strchr(line_ptr, ':');
        if (colon != NULL) {
            *colon = '\0'; // Terminate the command string
            arg = colon + 1;

            // Trim command and arg
            trim_trailing_whitespace(command);
            while (isspace(*arg)) arg++;
            // Trailing space on arg is already handled by the initial line trim
        }

        // --- COMMAND DISPATCHER ---
        if (strcasecmp(command, "exclude_ranks") == 0) {
            fprintf(stderr, "TAU  > Command: 'exclude_ranks', Argument: '%s'\n", arg ? arg : "N/A");
            if (arg) Tau_set_rank_exclusion_list(arg);
            else fprintf(stderr, "TAU WARNING: 'exclude_ranks' command requires an argument.\n");
        } else if (strcasecmp(command, "exclude_function") == 0) {
            fprintf(stderr, "TAU  > Command: 'exclude_function', Argument: '%s'\n", arg ? arg : "N/A");
            if (arg) Tau_exclude_function_by_name(arg);
            else fprintf(stderr, "TAU WARNING: 'exclude_function' command requires an arg.\n");

        } else if (strcasecmp(command, "include_function") == 0) {
            fprintf(stderr, "TAU  > Command: 'include_function', Argument: '%s'\n", arg ? arg : "N/A");
            if (arg) Tau_include_function_by_name(arg);
            else fprintf(stderr, "TAU WARNING: 'include_function' command requires an arg.\n");

        } else if (strcasecmp(command, "set_rank_mode_exclude") == 0) {
            fprintf(stderr, "TAU  > Command: 'set_rank_mode_exclude'\n");
            Tau_exclude_rank_list();
        
        } else if (strcasecmp(command, "set_rank_mode_include") == 0) {
            fprintf(stderr, "TAU  > Command: 'set_rank_mode_include'\n");
            Tau_include_rank_list();
        
        } else if (strcasecmp(command, "set_rank_mode_ignore") == 0) {
            fprintf(stderr, "TAU  > Command: 'set_rank_mode_ignore'\n");
            Tau_ignore_rank_list();

        } else if (strcasecmp(command, "tracing_on") == 0) {
            fprintf(stderr, "TAU  > Command: 'tracing_on'\n");
            Tau_tracing_on();

        } else if (strcasecmp(command, "tracing_off") == 0) {
            fprintf(stderr, "TAU  > Command: 'tracing_off'\n");
            Tau_tracing_off();

        } else if (strcasecmp(command, "enable_function_exclusion") == 0) {
            fprintf(stderr, "TAU  > Command: 'enable_function_exclusion'\n");
            Tau_enable_function_exclusion();

        } else if (strcasecmp(command, "disable_function_exclusion") == 0) {
            fprintf(stderr, "TAU  > Command: 'disable_function_exclusion'\n");
            Tau_disable_function_exclusion();

        } else if (strcasecmp(command, "exclude_default_group") == 0) {
            fprintf(stderr, "TAU  > Command: 'exclude_default_group'\n");
            Tau_exclude_default_group();

        } else if (strcasecmp(command, "include_default_group") == 0) {
            fprintf(stderr, "TAU  > Command: 'include_default_group'\n");
            Tau_include_default_group();

        } else {
            fprintf(stderr, "TAU WARNING: Unknown command in control file: '%s'\n", command);
        }
    }

    fclose(fp);
}

#ifndef TAU_DISABLE_SIGUSR

static void tauSignalHandler(int sig)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if (TauEnv_get_sigusr1_action() == TAU_ACTION_DUMP_CALLPATHS) {
    fprintf(stderr, "Caught SIGUSR1, dumping TAU callpath data\n");
    Tau_dump_callpaths();
  } else if (TauEnv_get_sigusr1_action() == TAU_ACTION_DUMP_BACKTRACES) {
    fprintf(stderr, "Caught SIGUSR1, dumping backtrace data\n");
  } else if (TauEnv_get_sigusr1_action() == TAU_ACTION_RUN_CONTROLFILE) {
    fprintf(stderr, "Caught SIGUSR1, running control file\n");
	TauRunControlFile();
  }else {
    fprintf(stderr, "Caught SIGUSR1, dumping TAU profile data\n");
    //TAU_DB_DUMP_PREFIX("profile");
    TauInternalFunctionGuard protects_this_function;
    for (int i = 0 ; i < RtsLayer::getTotalThreads() ; i++){
     if (TauEnv_get_ebs_enabled()) {
          Tau_sampling_finalize_if_necessary(i);
     }

    TauProfiler_DumpData(false, i, "profile");
  }

  }
}

static void tauToggleInstrumentationHandler(int sig)
{
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;
  // On summit, the job scheduler will send SIGUSR2 to the application
  // to tell it to shut down - if debugging a deadlock, uncomment this
  // code to find out where
#if 0
       void* callstack[128];
       int i, frames = backtrace(callstack, 128);
       char** strs = backtrace_symbols(callstack, frames);
       for (i = 0; i < frames; ++i) {
         TAU_VERBOSE("[%d,%d]:[%d,%d] %s\n", RtsLayer::getPid(), RtsLayer::getTid(), RtsLayer::myNode(), RtsLayer::myThread(), strs[i]);
       }
       free(strs);
  exit(0);
#endif
  fprintf(stderr, "Caught SIGUSR2, toggling TAU instrumentation\n");
  TauEnv_set_active_profiling(1);
  if (RtsLayer::TheEnableInstrumentation()) {
    RtsLayer::TheEnableInstrumentation() = false;
  } else {
    RtsLayer::TheEnableInstrumentation() = true;
  }
}

/* File-scope atomic so first access inside a signal handler never invokes
 * C++ static-local __cxa_guard_acquire (which is not async-signal-safe). */
static std::atomic<int> tau_in_backtrace_handler(0);

static void tauBacktraceHandler(int sig, siginfo_t *si, void *context)
{
  /* Guard against re-entry or concurrent fatal signals while profile/backtrace
   * teardown is in progress, and restore default disposition immediately so a
   * second delivery terminates cleanly instead of re-entering a hung handler. */
  struct sigaction dfl;
  memset(&dfl, 0, sizeof(dfl));
  dfl.sa_handler = SIG_DFL;
  sigemptyset(&dfl.sa_mask);
  sigaction(sig, &dfl, NULL);

  if (tau_in_backtrace_handler.exchange(1, std::memory_order_acq_rel) != 0) {
    sigset_t unblock;
    sigemptyset(&unblock);
    sigaddset(&unblock, sig);
#if defined(PTHREADS) || defined(TAU_OPENMP)
    pthread_sigmask(SIG_UNBLOCK, &unblock, NULL);
#else
    sigprocmask(SIG_UNBLOCK, &unblock, NULL);
#endif
    raise(sig);
    _exit(128 + sig);
  }

  /* Arm an async-signal-safe SIGALRM watchdog before invoking TAU routines
   * that acquire mutexes (e.g. TAU_REGISTER_CONTEXT_EVENT / TAU_PROFILE_EXIT).
   * If the process was already deadlocked on a TAU or allocator lock when this
   * signal arrived, the watchdog forces termination instead of hanging. */
  sigaction(SIGALRM, &dfl, NULL);
  sigset_t alrm_unblock;
  sigemptyset(&alrm_unblock);
  sigaddset(&alrm_unblock, SIGALRM);
#if defined(PTHREADS) || defined(TAU_OPENMP)
  pthread_sigmask(SIG_UNBLOCK, &alrm_unblock, NULL);
#else
  sigprocmask(SIG_UNBLOCK, &alrm_unblock, NULL);
#endif
  alarm(15);

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  // Trigger a context event and record metadata
  char eventname[1024];
  snprintf(eventname, sizeof(eventname),  "TAU_SIGNAL (%s)", strsignal(sig));
  TAU_REGISTER_CONTEXT_EVENT(evt, eventname);
  TAU_CONTEXT_EVENT(evt, 1);
  TAU_METADATA("SIGNAL", strsignal(sig));

  Tau_backtrace_exit_with_backtrace(1,
      "TAU: Caught signal %d (%s), dumping profile with stack trace: [rank=%d, thread=%d, pid=%d, tid=%d]... \n",
      sig, strsignal(sig), RtsLayer::myNode(), RtsLayer::myThread(), RtsLayer::getPid(), RtsLayer::getTid());
}

static void tauMemdbgHandler(int sig, siginfo_t *si, void *context)
{
  // Use the backtrace handler if this SIGSEGV wasn't due to invalid memory access
  if (sig == SIGSEGV && si->si_code != SEGV_ACCERR) {
    tauBacktraceHandler(sig, si, context);
    return;
  }

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  TAU_REGISTER_CONTEXT_EVENT(evt, "Invalid memory access");

  // Try to find allocation information for the address
  void * ptr = si->si_addr;
  TauAllocation * alloc = TauAllocation::FindContaining(ptr);

  // If allocation info was found, be more informative and maybe attempt to continue
  if (alloc && TauEnv_get_memdbg_attempt_continue()) {
    typedef TauAllocation::addr_t addr_t;

    // Unprotect range so we can resume
    size_t size = Tau_page_size();
    addr_t addr = (addr_t)((size_t)ptr & ~(size-1));
    if (TauAllocation::Unprotect(addr, size)) {
      Tau_backtrace_exit_with_backtrace(1,
          "TAU: Memory debugger caught invalid memory access and cannot continue. "
          "Dumping profile with stack trace: [rank=%d, pid=%d, tid=%d]... \n",
          RtsLayer::myNode(), RtsLayer::getPid(), RtsLayer::getTid());
    }

    // Trigger the context event and record a backtrace
    TAU_CONTEXT_EVENT(evt, 1);
    Tau_backtrace_record_backtrace(1);

  } else {
    // Trigger the context event and record a backtrace
    TAU_CONTEXT_EVENT(evt, 1);
    Tau_backtrace_exit_with_backtrace(1,
        "TAU: Memory debugger caught invalid memory access. "
        "Dumping profile with stack trace: [rank=%d, pid=%d, tid=%d]... \n",
        RtsLayer::myNode(), RtsLayer::getPid(), RtsLayer::getTid());
  }

  // Exit the handler and return to the instruction that raised the signal
}


static int tauAddSignal(int sig, tau_sighandler_t handler = tauBacktraceHandler)
{
  int ret = 0;

  struct sigaction act;
  memset(&act, 0, sizeof(struct sigaction));
  ret = sigemptyset(&act.sa_mask);
  if (ret != 0) {
    printf("TAU: Signal error: %s\n", strerror(ret));
    return -1;
  }

  ret = sigaddset(&act.sa_mask, sig);
  if (ret != 0) {
    printf("TAU: Signal error: %s\n", strerror(ret));
    return -1;
  }
  act.sa_sigaction = handler;
#if defined(TAU_BGL) || defined(TAU_BGP) || defined(TAU_BGQ)
  act.sa_flags = SA_SIGINFO;
#else
  act.sa_flags = SA_SIGINFO | SA_ONSTACK;
#endif

  ret = sigaction(sig, &act, NULL);
  if (ret != 0) {
    printf("TAU: error adding signal in sigaction: %s\n", strerror(ret));
    return -1;
  }

  return ret;
}
#endif //TAU_DISABLE_SIGUSR


#ifdef TAU_VAMPIRTRACE
//////////////////////////////////////////////////////////////////////
// Initialize VampirTrace Tracing package
//////////////////////////////////////////////////////////////////////
int Tau_init_vampirTrace(void) {
  vt_open();
  return 0;
}
#endif /* TAU_VAMPIRTRACE */

#ifdef TAU_EPILOG
//////////////////////////////////////////////////////////////////////
// Initialize EPILOG Tracing package
//////////////////////////////////////////////////////////////////////
int Tau_init_epilog(void) {
  esd_open();
  return 0;
}
#endif /* TAU_EPILOG */

extern "C"
int Tau_init_check_initialized()
{
  return tau_initialized();
}


extern "C"
int Tau_init_initializingTAU()
{
  return initializing() - tau_initialized();
}

extern "C"
void Tau_init_dl_initialized()
{
  dl_initialized = 1;
}

extern "C"
int Tau_init_check_dl_initialized()
{
  return dl_initialized;
}

extern "C"
int Tau_profile_exit_scorep()
{
//  Tau_profile_exit_all_threads();
  return 0;
}

/* disable this stupid thing */
#ifndef TAU_WINDOWS
extern "C" int __attribute__((weak)) PetscPopSignalHandler(void) {
    return 0;
}
typedef int(*PetscPopSignalHandler_p)(void);
#endif

//////////////////////////////////////////////////////////////////////
// Initialize signal handling routines
//////////////////////////////////////////////////////////////////////
extern "C"
int Tau_signal_initialization()
{
#ifndef TAU_DISABLE_SIGUSR
  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  if (TauEnv_get_track_signals()) {
    TAU_VERBOSE("TAU: Enable signal tracking\n");

    /* Disable the PETSc signal handler, if it exists */
    PetscPopSignalHandler_p foo = &PetscPopSignalHandler;
    if (foo != NULL) {
        foo();
    }

    tauAddSignal(SIGILL);
    tauAddSignal(SIGINT);
    tauAddSignal(SIGQUIT);
    tauAddSignal(SIGTERM);
    tauAddSignal(SIGPIPE);
    tauAddSignal(SIGABRT);
    tauAddSignal(SIGFPE);
    if (TauEnv_get_memdbg()) {
      tauAddSignal(SIGBUS, tauMemdbgHandler);
      tauAddSignal(SIGSEGV, tauMemdbgHandler);
    } else {
      tauAddSignal(SIGBUS);
      tauAddSignal(SIGSEGV);
    }
  }

#endif // TAU_DISABLE_SIGUSR
  return 0;
}

#ifdef TAU_ANDROID

static void
alfred_handle_command(int fd, char *cmd, int len)
{
    if (strncasecmp(cmd, "DUMP", 4) == 0) {
	Tau_profile_exit_all_threads();
	write(fd, "OKAY\n", 5);
    }

    if (strncasecmp(cmd, "PROFILERS", 9) == 0) {
	Tau_show_profiles();
	write(fd, "OKAY\n", 5);
    }
}

static void*
alfred(void *arg)
{
    int rv;
    int sfd;
    struct sockaddr_in saddr;

    JNIThreadLayer::IgnoreThisThread();

    sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
	LOGV(" *** Alfred failed to start: %s", strerror(errno));
	return NULL;
    }

    int on = 1;
    rv = setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, (const char *) &on, sizeof(on));
    if (rv < 0) {
	LOGV(" *** Alfred failed to reuse socket: %s", strerror(errno));
    }

    saddr.sin_family = AF_INET;
    saddr.sin_port   = htons(TauEnv_get_alfred_port());
    saddr.sin_addr.s_addr = htonl(INADDR_ANY);

    if (bind(sfd, (struct sockaddr *)&saddr, sizeof(saddr)) < 0) {
	LOGV(" *** Alfred failed to start: %s", strerror(errno));
	close(sfd);
	return NULL;
    }

    if (listen(sfd, 1) < 0) {
	LOGV(" *** Alfred failed to start: %s", strerror(errno));
	close(sfd);
	return NULL;
    }

    while (1) {
	char cmd[18];
	int fd;

	LOGV(" *** (S%d) Alfred at your service\n", gettid());

	fd = accept(sfd, NULL, NULL);
	if (fd < 0) {
	    LOGV(" *** Alfred failed to accept new connection: %s", strerror(errno));
	    continue;
	}

	while (1) {
	    LOGV(" *** Alfred waiting for command\n");
	    rv = read(fd, cmd, sizeof(cmd));
	    if (rv < 0) {
		LOGV(" *** Alfred failed to read data: %s", strerror(errno));
		break;
	    }

	    if (rv == sizeof(cmd)) {
		LOGV(" *** Alfred can't understand the command");
		write(fd, "UNKNOWN\n", 8);
		close(fd);
		break;
	    }

	    if (rv == 0) { // peer disconnected
		break;
	    }

	    alfred_handle_command(fd, cmd, rv);
	}
    }

    return NULL;
}
#endif

#ifdef TAU_ENABLE_LEVEL_ZERO
void TauL0EnableProfiling(void);
#endif

#ifdef TAU_ENABLE_ROCPROFILERV2
void Tau_rocm_initialize_v2(void);
#endif

#ifdef TAU_ENABLE_ROCPROFILERSDK
void Tau_rocm_initialize_v3(void);
#endif


extern "C" int Tau_init_initializeTAU()
{

  //protect against reentrancy
  if (initializing()) return 0;
  initializing() = 1;

  tau_inside_initialize() = true;

  //Initialize locks.
  RtsLayer::Initialize();

  // Protect TAU from itself
  TauInternalFunctionGuard protects_this_function;

  static bool initialized = false;
  if (initialized) return 0;
  initialized = true;

  /* initialize the memory debugger */
  Tau_memory_initialize();

  /* initialize the Profiler stack */
  Tau_stack_initialization();

  /* initialize environment variables */
  TauEnv_initialize();

#ifndef TAU_MPI
  /* Initialize the plugin system */
  Tau_initialize_plugin_system();
#endif // TAU_MPI

#ifdef TAU_EPILOG
  /* no more initialization necessary if using epilog/scalasca */
  Tau_init_epilog();
  initialized = true;
  return 0;
#endif

#ifdef TAU_SCOREP
  /* no more initialization necessary if using SCOREP */
  SCOREP_Tau_InitMeasurement();
  SCOREP_Tau_RegisterExitCallback(Tau_profile_exit_scorep);
  initialized = true;
  tau_inside_initialize() = false;
  tau_initialized() = 1;
  return 0;
#endif

#ifdef TAU_VAMPIRTRACE
  /* no more initialization necessary if using vampirtrace */
  Tau_init_vampirTrace();
  initialized = true;
  return 0;
#endif

  /* we need the timestamp of the "start" */
  Tau_snapshot_initialization();

#ifndef TAU_DISABLE_SIGUSR
  if (signal(SIGUSR1, tauSignalHandler) == SIG_ERR) {
    perror("failed to register TAU profile dump signal handler");
  }

  if (signal(SIGUSR2, tauToggleInstrumentationHandler) == SIG_ERR) {
    perror("failed to register TAU instrumentation toggle signal handler");
  }
#endif

  Tau_profiler_initialization();

  /* initialize the metrics we will be counting */
  TauMetrics_init();

  Tau_call_post_init_callbacks();

#ifdef TAU_CUPTI
	//DO NOT MOVE OR FACE ALISTER'S WRATH.
  Tau_cupti_post_init(); //MUST HAPPEN AFTER TAUMETRICS_INIT()
#ifdef TAU_CUPTIPC
  if(TauEnv_get_tauCuptiPC())
  {
      cupti_pcsampling_init();
  }
#endif //TAU_CUPTIPC
#endif //TAU_CUPTI

#ifdef TAU_ENABLE_LEVEL_ZERO
  TauL0EnableProfiling();
#endif

#ifdef TAU_ENABLE_ROCPROFILERV2 
  Tau_rocm_initialize_v2();
#endif

#ifdef TAU_ENABLE_ROCPROFILERSDK
  Tau_rocm_initialize_v3();
#endif


  // Mark initialization complete so calls below can start timers
  tau_initialized() = 1;

  Tau_signal_initialization();

  /* initialize compensation */
  if (TauEnv_get_compensate()) {
    Tau_compensate_initialization();
  }

  /* Start a top level timer BEFORE we start sampling */
  Tau_create_top_level_timer_if_necessary();

  /* initialize sampling if requested */
#if !defined(TAU_MPI) && !defined(TAU_WINDOWS)
  if (TauEnv_get_ebs_enabled()) {
    // As a Work-around for MVAPHICH 2 to move sampling initialization to after MPI_Init(),
    // don't initialize sampling if this is an MPI build of TAU
    Tau_sampling_init_if_necessary();
  }
#endif /* !TAU_MPI && !TAU_WINDOWS */

#if defined(TAU_MPI) && !defined(TAU_WINDOWS)
  if (TauEnv_get_ebs_enabled()) {
    // As a Work-around for MVAPHICH 2 to move sampling initialization to after MPI_Init(),
    // defer sampling to after MPI_Init is called if this is an MPI build of TAU
    Tau_sampling_defer_init();
  }
#endif 

#ifdef TAU_PGI
  sbrk(102400);
#endif /* TAU_PGI */

#ifndef TAU_DISABLE_METADATA
  Tau_metadata_fillMetaData();
#endif

#ifdef TAU_OPENMP
  //Tau_initialize_collector_api();
#endif

#ifdef __MIC__
  if (TauEnv_get_mic_offload()) {
    if (Tau_get_node() == -1) {
        TAU_PROFILE_SET_NODE(0);
    }
  }
#endif

  Tau_userevent_initialize();
  Tau_memory_wrapper_enable();

#ifdef TAU_ANDROID
  pthread_t thr;
  pthread_create(&thr, NULL, alfred, NULL);
#endif

#ifndef TAU_MPI
  Tau_post_init();
#endif // TAU_MPI

  initialized = true;
  tau_inside_initialize() = false;
  return 0;
}
