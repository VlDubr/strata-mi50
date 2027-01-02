// Linux C++17. One read-only buffered batch through the production EgReader.
#include "mi50_engram_probe17.hpp"
#include "ds4_os.hpp"

static struct stat original{};
static std::atomic<unsigned> participants{0};
static std::atomic<bool> noatime{true};

static void prepare_fd(int fd) {
    same(original, info(fd));
    const int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || (flags & O_DIRECT)) fail("fd_mode");
    if (!(flags & O_NOATIME) && fcntl(fd, F_SETFL, flags | O_NOATIME) < 0) {
        if (errno != EPERM && errno != EACCES && errno != EINVAL && errno != EOPNOTSUPP)
            fail("noatime", errno);
        noatime = false;
    }
    const int rc = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    if (rc) fail("random_advice", rc);
}

// Only wrap the lazy per-thread open. The actual loop, queue, pread_full,
// notifications and joins all come from ds4_engram_io.hpp.
namespace strata::ds4::os {
inline fd_t scale_open_ro(const std::string& alias) {
    const fd_t fd = open_ro(alias);
    if (fd == kBadFd || fcntl((int)fd, F_SETFD, FD_CLOEXEC)) fail("worker_open", errno);
    prepare_fd((int)fd);
    ++participants;
    return fd;
}
}
#define open_ro scale_open_ro
#include "ds4_engram_io.hpp"
#undef open_ro

int main(int argc, char** argv) try {
    const Options o = options(argc, argv);
    if (!o.pass || (o.threads != 8 && o.threads != 16 && o.threads != 32 &&
                    o.threads != 48 && o.threads != 64) ||
        o.count < 128 || o.count > 1000000 || o.checks < 128 || o.checks > 65536) fail("limits");
    const rlimit no_core{0,0};
    if (setrlimit(RLIMIT_CORE, &no_core)) fail("core_limit", errno);
    if (sysconf(_SC_PAGESIZE) != long(page)) fail("page_size");
    const int source = open(argv[1], O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (source < 0) fail("open_source",errno);
    original = info(source);
    if (original.st_size <= off_t(begin17) || U(original.st_size) > bytes ||
        (U(original.st_size) - begin17) % width != 0 ||
        (o.sample ? U(original.st_size) == bytes : U(original.st_size) != bytes)) fail("layout");
    prepare_fd(source);
    if (!o.sample) {
        char magic[4];
        exact(source, magic, sizeof(magic), 0);
        if (std::memcmp(magic,"GGUF",4)) fail("magic");
    }
    const int proc = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    if (proc < 0) fail("open_proc",errno);

    const auto plan = make_plan(o, U(original.st_size));
    const auto& work = plan[o.pass];
    std::vector<Row> rows(o.count);
    strata::ds4::EgBatch b;
    b.reads.resize(o.count);
    U wide = 0, cross = 0;
    for (size_t i = 0; i < work.size(); ++i) {
        auto& r = b.reads[i];
        r.file = 0;
        r.off = work[i];
        r.n = width;
        r.dst = rows[i].data();
        wide += span(r.off) == 2*sector;
        cross += r.off % page + width > page;
    }
    strata::ds4::EgReader reader;
    reader.start({"/proc/self/fd/"+std::to_string(source)}, int(o.threads));
    // Give fresh workers time to enter their queue wait. No warmup reads.
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    if (reader.threads() != int(o.threads)) fail("team");
    const auto before = counters(proc);
    const auto cpu0 = usage();
    const auto start = Clock::now();
    reader.submit(b);
    reader.wait(b);
    const auto end = Clock::now();
    const auto cpu1 = usage();
    const auto after = counters(proc);
    reader.stop();

    const unsigned active = participants.load();
    if (!active || active > o.threads || b.left.load() || b.ok.size() != o.count ||
        !std::all_of(b.ok.begin(), b.ok.end(), [](uint8_t v){return v == 1;})) fail("reader");
    if (after.disk < before.disk || after.rchar < before.rchar + before.own ||
        after.syscr <= before.syscr || after.writes != before.writes) fail("proc_delta");
    const U raw = after.rchar-before.rchar, calls = after.syscr-before.syscr;
    const U rchar = raw-before.own, syscr = calls-1, logical = width*o.count;
    if (rchar != logical || syscr != o.count) fail("read_accounting");

    // Sample distinct destinations across the timed batch only after both snapshots.
    const U checked = std::min(o.count,o.checks);
    Row ref{};
    same(original,info(source));
    for (U j = 0; j < checked; ++j) {
        const U i = j*o.count/checked;
        exact(source,ref.data(),width,work[i]);
        if (ref != rows[i]) fail("row_mismatch");
    }
    same(original,info(source));
    if (close(proc) || close(source)) fail("close",errno);
    const double wall = std::chrono::duration<double,std::milli>(end-start).count();
    const double user = ms(cpu1.ru_utime)-ms(cpu0.ru_utime);
    const double system = ms(cpu1.ru_stime)-ms(cpu0.ru_stime);
    if (!(wall > 0) || user < 0 || system < 0) fail("time");
    const U disk = after.disk-before.disk;
    std::printf("{\"mode\":\"buffered\",\"reader\":\"EgReader\",\"sample\":%s,\"seed\":%" PRIu64
                ",\"pass\":%" PRIu64 ",\"threads\":%" PRIu64 ",\"active\":%u,\"rows\":%" PRIu64
                ",\"verified\":%" PRIu64 ",\"noatime\":%s,\"cross_512\":%" PRIu64 ",\"cross_4096\":%" PRIu64
                ",\"wall_ms\":%.4f,\"user_ms\":%.4f,\"system_ms\":%.4f,\"cpu_ms\":%.4f,\"rows_s\":%.2f"
                ",\"read_bytes\":%" PRIu64 ",\"write_bytes\":%" PRIu64 ",\"logical_bytes\":%" PRIu64
                ",\"bytes_row\":%.3f,\"amplification\":%.5f,\"rchar\":%" PRIu64 ",\"syscr\":%" PRIu64
                ",\"raw_rchar\":%" PRIu64 ",\"raw_syscr\":%" PRIu64 "}\n",
                o.sample?"true":"false",o.seed,o.pass,o.threads,active,o.count,checked,noatime.load()?"true":"false",
                wide,cross,wall,user,system,user+system,o.count*1000.0/wall,disk,after.writes-before.writes,
                logical,double(disk)/o.count,double(disk)/logical,rchar,syscr,raw,calls);
    return 0;
} catch (...) { fail("exception"); }
