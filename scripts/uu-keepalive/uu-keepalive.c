// uu-keepalive: keeps a Mac reachable over UU Remote when memory runs out.
//
// A runaway process (a 35B model, a leaking script) can push macOS into swap thrashing: every
// process, UU's included, stalls on page-ins and UU drops offline although none of its processes
// died. This root daemon steps in before that point:
//
//  1. Memory brake: when free memory, the kernel's pressure level or the swap-in rate says the
//     system is about to thrash, it kills one process: an expendable one (qwen4, python, ...) if
//     any is big, otherwise the largest user process. UU, system processes and anything owned by
//     a system account are never touched.
//  2. Swap reserve: it holds a preallocated file on the disk swap lives on and deletes it when
//     free space runs low, so swap can still grow (a full disk is what turns pressure into a
//     frozen machine).
//  3. UU liveness: if a UU process stays missing, it asks launchd to start its job again.
//
// The daemon itself must keep running while the machine thrashes: the loop forks nothing, uses
// only static buffers, and runs on a locked stack with its code and data locked in memory.
//
// Build: clang -O2 -Wall -Wextra -o uu-keepalive uu-keepalive.c
// Run `uu-keepalive --help` for the options, `uu-keepalive --status` for a one-shot report.

#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <libproc.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <mach/mach.h>
#include <mach/vm_page_size.h>
#include <pthread.h>
#include <signal.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define GB (1024.0 * 1024.0 * 1024.0)
#define MB (1024.0 * 1024.0)
#define MAX_PIDS 16384
#define MAX_LIST 32
#define MAX_WATCH 8

// ---------------------------------------------------------------------------------------------
// configuration

typedef struct {
    char name[64];     // process name (exact match)
    int grace_s;       // how long it may be missing before we act
    bool restart;      // kickstart -k (restart the job) rather than a plain kickstart (start it)
    char target[160];  // launchd service target; {uid} is the console user
    // state
    time_t missing_since;
    time_t last_action;
} Watch;

static struct {
    int interval_ms;
    int warn_level, crit_level, crit_samples;
    double thrash_mb_s;
    int thrash_samples;
    double min_disk_gb;
    double min_victim_mb, min_any_victim_mb;
    int term_grace_s, cooldown_s;
    bool victims_any, dry_run, status_only;
    char reserve_path[512];
    double reserve_gb, release_gb, recreate_extra_gb;
    char log_path[512];
    char expendable[MAX_LIST][64];
    int n_expendable;
    char protect[MAX_LIST][64];
    int n_protect;
    Watch watch[MAX_WATCH];
    int n_watch;
    bool default_watch;
} cfg = {
    .interval_ms = 1000,
    .warn_level = 10,
    .crit_level = 5,
    .crit_samples = 3,
    .thrash_mb_s = 64,
    .thrash_samples = 5,
    .min_disk_gb = 2,
    .min_victim_mb = 512,
    .min_any_victim_mb = 1024,
    .term_grace_s = 3,
    .cooldown_s = 15,
    .victims_any = true,
    .reserve_path = "/var/db/uu-keepalive/reserve",
    .reserve_gb = 6,
    .release_gb = 4,
    .recreate_extra_gb = 20,
    .log_path = "/var/log/uu-keepalive.log",
    .default_watch = true,
};

// Never killed, matched as a name prefix, on top of the path and account rules in `eligible`.
static const char *builtin_protect[] = {
    "UURemote", "uuyc", "loginwindow", "WindowServer", "Dock", "Finder", "SystemUIServer",
    "ControlCenter", "sshd", "iTerm2", "Terminal", "uu-keepalive",
};
static const char *default_expendable[] = {"qwen4", "python", "Python", "ollama", "llama-server"};

static void add_list(char list[][64], int *n, const char *csv) {
    char buf[1024];
    snprintf(buf, sizeof buf, "%s", csv);
    for (char *save = NULL, *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        while (*tok == ' ') tok++;
        if (*tok && *n < MAX_LIST) snprintf(list[(*n)++], 64, "%s", tok);
    }
}

// name:grace_s:restart(0|1):target
static bool add_watch(const char *spec) {
    if (cfg.n_watch >= MAX_WATCH) return false;
    Watch *w = &cfg.watch[cfg.n_watch];
    memset(w, 0, sizeof *w);
    int restart = 0;
    if (sscanf(spec, "%63[^:]:%d:%d:%159s", w->name, &w->grace_s, &restart, w->target) != 4) return false;
    w->restart = restart != 0;
    cfg.n_watch++;
    return true;
}

// ---------------------------------------------------------------------------------------------
// logging (no stdio buffering: every line is one write)

static int log_fd = 2;

static void log_open(void) {
    if (cfg.status_only || !cfg.log_path[0]) return;
    struct stat st;
    if (stat(cfg.log_path, &st) == 0 && st.st_size > 5 * 1024 * 1024) {
        char old[600];
        snprintf(old, sizeof old, "%s.1", cfg.log_path);
        rename(cfg.log_path, old);
    }
    int fd = open(cfg.log_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        if (log_fd > 2) close(log_fd);
        log_fd = fd;
    }
}

static void logf_(const char *fmt, ...) {
    static char line[2048];
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    int n = (int)strftime(line, sizeof line, "%Y-%m-%d %H:%M:%S ", &tm);
    va_list ap;
    va_start(ap, fmt);
    n += vsnprintf(line + n, sizeof line - n - 1, fmt, ap);
    va_end(ap);
    if (n > (int)sizeof line - 2) n = sizeof line - 2;
    line[n++] = '\n';
    (void)!write(log_fd, line, n);
}

// ---------------------------------------------------------------------------------------------
// system state

typedef struct {
    int level;           // kern.memorystatus_level: % of memory available
    int pressure;        // kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
    double swap_used_gb, swap_total_gb;
    double disk_free_gb; // on the volume that holds the swap files
    double swapin_mb_s;
} Sys;

static uint64_t prev_swapins;
static struct timespec prev_ts;

static int sysctl_int(const char *name) {
    int v = -1;
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, NULL, 0) != 0) return -1;
    return v;
}

static void read_sys(Sys *s) {
    s->level = sysctl_int("kern.memorystatus_level");
    s->pressure = sysctl_int("kern.memorystatus_vm_pressure_level");
    struct xsw_usage sw;
    size_t len = sizeof sw;
    if (sysctlbyname("vm.swapusage", &sw, &len, NULL, 0) == 0) {
        s->swap_used_gb = sw.xsu_used / GB;
        s->swap_total_gb = sw.xsu_total / GB;
    }
    struct statfs fs;
    if (statfs("/System/Volumes/VM", &fs) == 0 || statfs("/", &fs) == 0)
        s->disk_free_gb = (double)fs.f_bavail * fs.f_bsize / GB;
    vm_statistics64_data_t vs;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    s->swapin_mb_s = 0;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) == KERN_SUCCESS) {
        double dt = (ts.tv_sec - prev_ts.tv_sec) + (ts.tv_nsec - prev_ts.tv_nsec) / 1e9;
        if (prev_swapins && dt > 0 && vs.swapins >= prev_swapins)
            s->swapin_mb_s = (vs.swapins - prev_swapins) * (double)vm_kernel_page_size / MB / dt;
        prev_swapins = vs.swapins;
        prev_ts = ts;
    }
}

static const char *sys_line(const Sys *s) {
    static char buf[256];
    snprintf(buf, sizeof buf, "free %d%%, pressure %d, swap %.1f/%.1f GB, disk free %.1f GB, swap-in %.0f MB/s",
             s->level, s->pressure, s->swap_used_gb, s->swap_total_gb, s->disk_free_gb, s->swapin_mb_s);
    return buf;
}

// ---------------------------------------------------------------------------------------------
// processes

static int pids[MAX_PIDS];

typedef struct {
    pid_t pid;
    uid_t uid;
    uint64_t start;   // start time, to make sure a pid was not reused
    uint64_t footprint;
    char name[2 * MAXCOMLEN + 1];
    char path[PROC_PIDPATHINFO_MAXSIZE];
} Proc;

static bool proc_get(pid_t pid, Proc *p) {
    struct proc_bsdinfo bi;
    if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &bi, sizeof bi) != (int)sizeof bi) return false;
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V4, (rusage_info_t *)&ri) != 0) return false;
    p->pid = pid;
    p->uid = bi.pbi_uid;
    p->start = bi.pbi_start_tvsec * 1000000ULL + bi.pbi_start_tvusec;
    p->footprint = ri.ri_phys_footprint;
    snprintf(p->name, sizeof p->name, "%s", bi.pbi_name[0] ? bi.pbi_name : bi.pbi_comm);
    if (proc_pidpath(pid, p->path, sizeof p->path) <= 0) p->path[0] = 0;
    return true;
}

static bool has_prefix(const char *s, const char *prefix) { return strncmp(s, prefix, strlen(prefix)) == 0; }

static bool in_list(const char *name, char list[][64], int n) {
    for (int i = 0; i < n; i++)
        if (has_prefix(name, list[i])) return true;
    return false;
}

static bool is_protected(const Proc *p) {
    if (p->pid <= 1 || p->pid == getpid()) return true;
    if (p->uid < 500) return true; // root and system accounts
    static const char *sys_paths[] = {"/System/", "/usr/", "/bin/", "/sbin/", "/Library/Apple/",
                                      "/Applications/UURemote.app/"};
    for (size_t i = 0; i < sizeof sys_paths / sizeof *sys_paths; i++)
        if (has_prefix(p->path, sys_paths[i])) return true;
    for (size_t i = 0; i < sizeof builtin_protect / sizeof *builtin_protect; i++)
        if (has_prefix(p->name, builtin_protect[i])) return true;
    return in_list(p->name, cfg.protect, cfg.n_protect);
}

// The process to kill: the largest expendable one above min_victim_mb, else (victims_any) the
// largest unprotected one above min_any_victim_mb.
static bool pick_victim(Proc *out, bool *expendable) {
    int n = proc_listallpids(pids, sizeof pids);
    if (n <= 0) return false;
    if (n > MAX_PIDS) n = MAX_PIDS;
    Proc p, best_exp = {0}, best_any = {0};
    for (int i = 0; i < n; i++) {
        if (!proc_get(pids[i], &p) || is_protected(&p)) continue;
        if (in_list(p.name, cfg.expendable, cfg.n_expendable)) {
            if (p.footprint >= cfg.min_victim_mb * MB && p.footprint > best_exp.footprint) best_exp = p;
        } else if (p.footprint >= cfg.min_any_victim_mb * MB && p.footprint > best_any.footprint) {
            best_any = p;
        }
    }
    if (best_exp.pid) {
        *out = best_exp;
        *expendable = true;
        return true;
    }
    if (cfg.victims_any && best_any.pid) {
        *out = best_any;
        *expendable = false;
        return true;
    }
    return false;
}

static bool same_alive(const Proc *v) {
    Proc now;
    return proc_get(v->pid, &now) && now.start == v->start;
}

static void kill_victim(const Proc *v, bool expendable, const char *reason, const Sys *s) {
    logf_("%s%s: killing %s (pid %d, %.2f GB%s, %s) -- %s", cfg.dry_run ? "[dry run] " : "", reason, v->name, v->pid,
          v->footprint / GB, expendable ? ", expendable" : ", largest user process", v->path, sys_line(s));
    if (cfg.dry_run || !same_alive(v)) return;
    kill(v->pid, SIGTERM);
    for (int i = 0; i < cfg.term_grace_s * 10 && same_alive(v); i++) usleep(100000);
    if (same_alive(v)) {
        kill(v->pid, SIGKILL);
        logf_("  %s did not exit on SIGTERM within %d s: SIGKILL", v->name, cfg.term_grace_s);
    }
}

// ---------------------------------------------------------------------------------------------
// swap reserve

static time_t reserve_released_at;

static bool reserve_present(void) {
    struct stat st;
    return cfg.reserve_gb > 0 && stat(cfg.reserve_path, &st) == 0 && st.st_size > 0;
}

static void reserve_create(const Sys *s) {
    char dir[512];
    snprintf(dir, sizeof dir, "%s", cfg.reserve_path);
    char *slash = strrchr(dir, '/');
    if (slash && slash != dir) {
        *slash = 0;
        mkdir(dir, 0700);
    }
    int fd = open(cfg.reserve_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) {
        logf_("swap reserve: cannot create %s: %s", cfg.reserve_path, strerror(errno));
        return;
    }
    off_t size = (off_t)(cfg.reserve_gb * GB);
    // allocate the blocks without writing them
    fstore_t st = {F_ALLOCATEALL, F_PEOFPOSMODE, 0, size, 0};
    if (fcntl(fd, F_PREALLOCATE, &st) != 0 || ftruncate(fd, size) != 0) {
        logf_("swap reserve: cannot allocate %.1f GB: %s", cfg.reserve_gb, strerror(errno));
        close(fd);
        unlink(cfg.reserve_path);
        return;
    }
    fsync(fd);
    close(fd);
    logf_("swap reserve: holding %.1f GB at %s (disk free was %.1f GB)", cfg.reserve_gb, cfg.reserve_path, s->disk_free_gb);
}

static void reserve_tick(const Sys *s, time_t now) {
    if (cfg.reserve_gb <= 0) return;
    bool present = reserve_present();
    if (present && s->disk_free_gb < cfg.release_gb) {
        if (cfg.dry_run) {
            logf_("[dry run] swap reserve: would release %.1f GB -- %s", cfg.reserve_gb, sys_line(s));
            return;
        }
        unlink(cfg.reserve_path);
        reserve_released_at = now;
        logf_("swap reserve: released %.1f GB for swap -- %s", cfg.reserve_gb, sys_line(s));
    } else if (!present && s->disk_free_gb >= cfg.reserve_gb + cfg.recreate_extra_gb && s->level > cfg.warn_level &&
               now - reserve_released_at >= 1800 && !cfg.dry_run) {
        reserve_create(s);
    }
}

// ---------------------------------------------------------------------------------------------
// UU liveness

static uid_t console_uid(void) {
    struct stat st;
    return stat("/dev/console", &st) == 0 ? st.st_uid : 0;
}

static int run_launchctl(const char *arg1, const char *arg2, const char *arg3) {
    const char *argv[] = {"/bin/launchctl", arg1, arg2, arg3, NULL}; // arg3 may be NULL
    pid_t pid;
    if (posix_spawn(&pid, argv[0], NULL, NULL, (char *const *)argv, environ) != 0) return -1;
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static bool process_running(const char *name) {
    static char path[PROC_PIDPATHINFO_MAXSIZE];
    int n = proc_listallpids(pids, sizeof pids);
    char pname[2 * MAXCOMLEN + 1];
    for (int i = 0; i < n && i < MAX_PIDS; i++) {
        if (proc_name(pids[i], pname, sizeof pname) > 0) {
            if (strcmp(pname, name) == 0) return true;
        } else if (proc_pidpath(pids[i], path, sizeof path) > 0) {
            // the name is unreadable (another user's process when we are not root); the path is not
            const char *base = strrchr(path, '/');
            if (strcmp(base ? base + 1 : path, name) == 0) return true;
        }
    }
    return false;
}

static void watch_tick(time_t now) {
    for (int i = 0; i < cfg.n_watch; i++) {
        Watch *w = &cfg.watch[i];
        if (process_running(w->name)) {
            if (w->missing_since) logf_("uu: %s is running again", w->name);
            w->missing_since = 0;
            continue;
        }
        if (!w->missing_since) {
            w->missing_since = now;
            logf_("uu: %s is not running", w->name);
        }
        // act once the grace period is over, then at most every 10 minutes
        if (now - w->missing_since < w->grace_s || (w->last_action && now - w->last_action < 600)) continue;
        w->last_action = now;
        char target[200];
        const char *u = strstr(w->target, "{uid}");
        if (u) {
            uid_t uid = console_uid();
            if (uid < 500) {
                logf_("uu: %s missing for %ld s, but no user is logged in on the console; skipping %s", w->name,
                      (long)(now - w->missing_since), w->target);
                continue;
            }
            snprintf(target, sizeof target, "%.*s%u%s", (int)(u - w->target), w->target, uid, u + 5);
        } else {
            snprintf(target, sizeof target, "%s", w->target);
        }
        if (cfg.dry_run) {
            logf_("[dry run] uu: %s missing for %ld s: would run launchctl kickstart %s%s", w->name,
                  (long)(now - w->missing_since), w->restart ? "-k " : "", target);
            continue;
        }
        int rc = w->restart ? run_launchctl("kickstart", "-k", target) : run_launchctl("kickstart", target, NULL);
        logf_("uu: %s missing for %ld s: launchctl kickstart %s%s -> exit %d", w->name, (long)(now - w->missing_since),
              w->restart ? "-k " : "", target, rc);
    }
}

// ---------------------------------------------------------------------------------------------
// main loop

static volatile sig_atomic_t stop_flag;
static void on_signal(int sig) {
    (void)sig;
    stop_flag = 1;
}

static void *loop(void *arg) {
    (void)arg;
    Sys s;
    read_sys(&s); // primes the swap-in counter
    int crit_run = 0, thrash_run = 0;
    time_t last_kill = 0, last_status = time(NULL), last_watch = 0, last_reopen = time(NULL);
    logf_("started (pid %d%s): %s", getpid(), cfg.dry_run ? ", dry run" : "", sys_line(&s));
    while (!stop_flag) {
        usleep(cfg.interval_ms * 1000);
        time_t now = time(NULL);
        read_sys(&s);

        bool crit_level = (s.level >= 0 && s.level <= cfg.crit_level) || s.pressure >= 4;
        crit_run = crit_level ? crit_run + 1 : 0;
        bool thrash = s.swapin_mb_s >= cfg.thrash_mb_s && s.level <= cfg.warn_level;
        thrash_run = thrash ? thrash_run + 1 : 0;
        bool disk_out = s.disk_free_gb < cfg.min_disk_gb && s.level <= cfg.warn_level;

        const char *reason = NULL;
        if (crit_run >= cfg.crit_samples) reason = "memory critical";
        else if (thrash_run >= cfg.thrash_samples) reason = "swap thrashing";
        else if (disk_out) reason = "no disk left for swap";

        reserve_tick(&s, now);

        if (reason && now - last_kill >= cfg.cooldown_s) {
            Proc v;
            bool exp;
            if (pick_victim(&v, &exp)) {
                kill_victim(&v, exp, reason, &s);
            } else {
                logf_("%s, but nothing to kill (no unprotected process is large enough) -- %s", reason, sys_line(&s));
            }
            last_kill = now;
            crit_run = thrash_run = 0;
        }

        if (s.level <= cfg.warn_level ? now - last_status >= 30 : now - last_status >= 3600) {
            logf_("%s%s", s.level <= cfg.warn_level ? "LOW MEMORY: " : "ok: ", sys_line(&s));
            last_status = now;
        }
        if (now - last_watch >= 5) {
            watch_tick(now);
            last_watch = now;
        }
        if (now - last_reopen >= 600) { // rotate the log if it grew
            log_open();
            last_reopen = now;
        }
    }
    logf_("stopped");
    return NULL;
}

// Keeps the daemon's own code, data and stack in memory, so it does not wait on page-ins while
// the machine thrashes (macOS has no mlockall).
static void lock_self(void *stack, size_t stack_size) {
    const struct mach_header_64 *mh = (const struct mach_header_64 *)_dyld_get_image_header(0);
    const char *segs[] = {"__TEXT", "__DATA_CONST", "__DATA"};
    for (size_t i = 0; i < sizeof segs / sizeof *segs; i++) {
        unsigned long size = 0;
        uint8_t *p = getsegmentdata(mh, segs[i], &size);
        if (p && size && mlock(p, size) != 0) logf_("warning: mlock %s: %s", segs[i], strerror(errno));
    }
    if (mlock(stack, stack_size) != 0) logf_("warning: mlock stack: %s", strerror(errno));
}

static void usage(void) {
    printf(
        "uu-keepalive: keeps the Mac reachable over UU Remote when memory runs out (run as root).\n\n"
        "  --status                 print the current state and the process that would be killed, then exit\n"
        "  --dry-run                log what would be done without doing it\n"
        "  --interval-ms N          sampling interval (default %d)\n"
        "  --warn-level N           %% free memory counted as low (default %d)\n"
        "  --crit-level N           %% free memory that triggers a kill (default %d) ...\n"
        "  --crit-samples N         ... when seen this many samples in a row (default %d)\n"
        "  --thrash-mb-s N          swap-in rate (MB/s) that, with low memory, means thrashing (default %.0f)\n"
        "  --thrash-samples N       samples in a row before acting on thrashing (default %d)\n"
        "  --min-disk-gb N          with low memory and less free disk than this, act (default %.0f)\n"
        "  --expendable a,b         killed first, name prefixes (default qwen4,python,Python,ollama,llama-server)\n"
        "  --protect a,b            never killed, name prefixes (UU and system processes always are)\n"
        "  --victims any|expendable whether the largest non-expendable process may be killed (default any)\n"
        "  --min-victim-mb N        smallest expendable process worth killing (default %.0f)\n"
        "  --min-any-victim-mb N    smallest other process worth killing (default %.0f)\n"
        "  --term-grace-s N         SIGTERM to SIGKILL delay (default %d)\n"
        "  --cooldown-s N           pause after a kill before the next one (default %d)\n"
        "  --reserve-path P         swap reserve file (default %s)\n"
        "  --reserve-gb N           its size, 0 disables it (default %.0f)\n"
        "  --release-gb N           delete it when free disk drops below this (default %.0f)\n"
        "  --watch name:grace_s:restart:target   watch a process, kickstart its launchd job when missing\n"
        "                           ({uid} = console user); replaces the default UU watches\n"
        "  --no-watch               watch nothing\n"
        "  --log P                  log file (default %s)\n",
        cfg.interval_ms, cfg.warn_level, cfg.crit_level, cfg.crit_samples, cfg.thrash_mb_s, cfg.thrash_samples,
        cfg.min_disk_gb, cfg.min_victim_mb, cfg.min_any_victim_mb, cfg.term_grace_s, cfg.cooldown_s, cfg.reserve_path,
        cfg.reserve_gb, cfg.release_gb, cfg.log_path);
}

int main(int argc, char **argv) {
    static struct option opts[] = {
        {"status", no_argument, 0, 's'},         {"dry-run", no_argument, 0, 'n'},
        {"interval-ms", required_argument, 0, 1}, {"warn-level", required_argument, 0, 2},
        {"crit-level", required_argument, 0, 3}, {"crit-samples", required_argument, 0, 4},
        {"thrash-mb-s", required_argument, 0, 5}, {"thrash-samples", required_argument, 0, 6},
        {"min-disk-gb", required_argument, 0, 7}, {"expendable", required_argument, 0, 8},
        {"protect", required_argument, 0, 9},    {"victims", required_argument, 0, 10},
        {"min-victim-mb", required_argument, 0, 11}, {"min-any-victim-mb", required_argument, 0, 12},
        {"term-grace-s", required_argument, 0, 13}, {"cooldown-s", required_argument, 0, 14},
        {"reserve-path", required_argument, 0, 15}, {"reserve-gb", required_argument, 0, 16},
        {"release-gb", required_argument, 0, 17}, {"watch", required_argument, 0, 18},
        {"no-watch", no_argument, 0, 19},        {"log", required_argument, 0, 20},
        {"help", no_argument, 0, 'h'},           {0, 0, 0, 0},
    };
    bool expendable_set = false;
    int c;
    while ((c = getopt_long(argc, argv, "snh", opts, NULL)) != -1) {
        switch (c) {
        case 's': cfg.status_only = true; break;
        case 'n': cfg.dry_run = true; break;
        case 1: cfg.interval_ms = atoi(optarg); break;
        case 2: cfg.warn_level = atoi(optarg); break;
        case 3: cfg.crit_level = atoi(optarg); break;
        case 4: cfg.crit_samples = atoi(optarg); break;
        case 5: cfg.thrash_mb_s = atof(optarg); break;
        case 6: cfg.thrash_samples = atoi(optarg); break;
        case 7: cfg.min_disk_gb = atof(optarg); break;
        case 8: add_list(cfg.expendable, &cfg.n_expendable, optarg); expendable_set = true; break;
        case 9: add_list(cfg.protect, &cfg.n_protect, optarg); break;
        case 10: cfg.victims_any = strcmp(optarg, "expendable") != 0; break;
        case 11: cfg.min_victim_mb = atof(optarg); break;
        case 12: cfg.min_any_victim_mb = atof(optarg); break;
        case 13: cfg.term_grace_s = atoi(optarg); break;
        case 14: cfg.cooldown_s = atoi(optarg); break;
        case 15: snprintf(cfg.reserve_path, sizeof cfg.reserve_path, "%s", optarg); break;
        case 16: cfg.reserve_gb = atof(optarg); break;
        case 17: cfg.release_gb = atof(optarg); break;
        case 18:
            if (!add_watch(optarg)) {
                fprintf(stderr, "bad --watch %s (want name:grace_s:restart:target)\n", optarg);
                return 2;
            }
            cfg.default_watch = false;
            break;
        case 19: cfg.default_watch = false; break;
        case 20: snprintf(cfg.log_path, sizeof cfg.log_path, "%s", optarg); break;
        case 'h': usage(); return 0;
        default: usage(); return 2;
        }
    }
    if (cfg.interval_ms < 100) cfg.interval_ms = 100;
    if (!expendable_set)
        for (size_t i = 0; i < sizeof default_expendable / sizeof *default_expendable; i++)
            add_list(cfg.expendable, &cfg.n_expendable, default_expendable[i]);
    if (cfg.default_watch) {
        // launchd keeps the daemon and the agent alive itself; these catch the case where it gave
        // up on them. UURemoteServer is the agent's child: if it stays gone, restart the agent.
        add_watch("UURemoteDaemon:30:0:system/com.netease.uuremote.daemon");
        add_watch("UURemoteService:30:0:gui/{uid}/com.netease.uuremote.agent");
        add_watch("UURemoteServer:300:1:gui/{uid}/com.netease.uuremote.agent");
    }

    if (cfg.status_only) {
        Sys s;
        read_sys(&s);
        usleep(500000);
        read_sys(&s);
        printf("%s\n", sys_line(&s));
        printf("reserve: %s (%s)\n", reserve_present() ? "held" : "not held", cfg.reserve_path);
        Proc v;
        bool exp;
        if (pick_victim(&v, &exp))
            printf("would kill first: %s (pid %d, %.2f GB%s)\n", v.name, v.pid, v.footprint / GB,
                   exp ? ", expendable" : ", largest user process");
        else
            printf("would kill first: nothing (no unprotected process is large enough)\n");
        if (geteuid() != 0) printf("(not root: processes of other users are not visible)\n");
        for (int i = 0; i < cfg.n_watch; i++)
            printf("watch %-16s %s\n", cfg.watch[i].name, process_running(cfg.watch[i].name) ? "running" : "MISSING");
        return 0;
    }

    log_open();
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGPIPE, SIG_IGN);
    setpriority(PRIO_PROCESS, 0, -10);
    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_IMPORTANT);

    // run the loop on a locked stack of our own
    size_t stack_size = 512 * 1024;
    void *stack = mmap(NULL, stack_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (stack == MAP_FAILED) {
        logf_("mmap stack: %s", strerror(errno));
        return 1;
    }
    memset(stack, 0, stack_size);
    lock_self(stack, stack_size);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstack(&attr, stack, stack_size);
    pthread_t th;
    if (pthread_create(&th, &attr, loop, NULL) != 0) {
        logf_("pthread_create failed");
        return 1;
    }
    pthread_join(th, NULL);
    return 0;
}
