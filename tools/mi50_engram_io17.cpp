// Linux C++17. Offline read-only ABBA probe for the MI50 Engram table.
#include "mi50_engram_probe17.hpp"
#include <condition_variable>
#include <mutex>

void direct_row(int fd, U off, unsigned char* scratch, Row& dst) {
    const U delta = off % sector;
    exact(fd, scratch, span(off), off - delta);
    std::memcpy(dst.data(), scratch + delta, width);
}

void verify(int buffered, int direct, const std::vector<U>& checks) {
    alignas(page) unsigned char scratch[2 * sector];
    Row a{}, b{};
    unsigned seen = 0;
    for (const U off : checks) {
        direct_row(direct, off, scratch, b);
        exact(buffered, a.data(), width, off);
        if (a != b) fail("row_mismatch");
        seen |= 1U << ((off % sector) / 16);
    }
    if (seen != 0xffffffffU) fail("alignment_coverage");
}

struct Team {
    std::mutex mu;
    std::condition_variable cv;
    unsigned arrived = 0, generation = 0;
    bool stop = false, direct = false;
    int fd = -1;
    const std::vector<U>* work = nullptr;
    const unsigned count;
    std::vector<std::thread> threads;

    explicit Team(unsigned n) : count(n) {
        try {
            for (unsigned i = 0; i < count; ++i) threads.emplace_back([this, i] { worker(i); });
        } catch (...) { fail("thread_start"); }
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&]{ return arrived == count; });
    }
    ~Team() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stop = true;
        }
        cv.notify_all();
        for (auto& t : threads) t.join();
    }
    void worker(unsigned i) {
        alignas(page) unsigned char scratch[2 * sector]{};
        Row dst{};
        unsigned seen = 0;
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            if (++arrived == count) cv.notify_all();
            cv.wait(lock, [&]{ return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            const auto& jobs = *work;
            const int f = fd;
            const bool d = direct;
            lock.unlock();
            for (size_t j = i; j < jobs.size(); j += count) {
                const U off = jobs[j];
                if (d) direct_row(f, off, scratch, dst);
                else exact(f, dst.data(), width, off);
                // Keep the entire destination live without accumulating or logging data.
                asm volatile("" : : "m"(dst) : "memory");
            }
            lock.lock();
        }
    }
    void run(unsigned pass, int f, bool d, const std::vector<U>& jobs, int proc,
             const struct stat& original) {
        U wide = 0, cross = 0;
        for (U off : jobs) {
            wide += span(off) == 2 * sector;
            cross += off % page + width > page;
        }
        const U n = jobs.size(), requested = d ? (n + wide)*sector : n*width;
        std::unique_lock<std::mutex> lock(mu);
        work = &jobs;
        fd = f;
        direct = d;
        arrived = 0;
        const auto before = counters(proc);
        const auto cpu0 = usage();
        const auto start = Clock::now();
        ++generation;
        cv.notify_all();
        cv.wait(lock, [&]{ return arrived == count; });
        const auto end = Clock::now();
        const auto cpu1 = usage();
        const auto after = counters(proc);
        lock.unlock();
        same(original, info(f));
        if (after.disk < before.disk || after.rchar < before.rchar + before.own ||
            after.syscr <= before.syscr) fail("proc_delta");
        const U raw = after.rchar - before.rchar, calls = after.syscr - before.syscr;
        const U rchar = raw - before.own, syscr = calls - 1;
        if (rchar != requested || syscr < n) fail("read_accounting");
        const double wall = std::chrono::duration<double, std::milli>(end-start).count();
        const double usr = ms(cpu1.ru_utime)-ms(cpu0.ru_utime);
        const double sys = ms(cpu1.ru_stime)-ms(cpu0.ru_stime);
        const U disk = after.disk-before.disk;
        std::printf("{\"pass\":%u,\"mode\":\"%s\",\"threads\":%u,\"rows\":%llu,"
                    "\"cross_512\":%llu,\"cross_4096\":%llu,\"wall_ms\":%.3f,"
                    "\"user_ms\":%.3f,\"system_ms\":%.3f,\"cpu_ms\":%.3f,"
                    "\"rows_s\":%.2f,\"read_bytes\":%llu,\"bytes_row\":%.3f,"
                    "\"amplification\":%.4f,\"rchar\":%llu,\"syscr\":%llu,"
                    "\"raw_rchar\":%llu,\"raw_syscr\":%llu}\n",
                    pass, d ? "direct" : "buffered", count, (unsigned long long)n,
                    (unsigned long long)wide, (unsigned long long)cross, wall,
                    usr, sys, usr+sys, n*1000.0/wall, (unsigned long long)disk,
                    double(disk)/n, double(disk)/(width*n), (unsigned long long)rchar,
                    (unsigned long long)syscr, (unsigned long long)raw, (unsigned long long)calls);
        std::fflush(stdout);
    }
};

int main(int argc, char** argv) {
    const Options o = options(argc, argv);
    const rlimit no_core{0, 0};
    if (setrlimit(RLIMIT_CORE, &no_core)) fail("core_limit", errno);
    constexpr int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_NOATIME;
    const int buffered = open(argv[1], flags);
    if (buffered < 0) fail("open_buffered", errno);
    const auto original = info(buffered);
    if (original.st_size <= off_t(begin17) || U(original.st_size) > bytes ||
        (U(original.st_size) - begin17) % width != 0 ||
        (o.sample ? U(original.st_size) == bytes : U(original.st_size) != bytes)) fail("layout");
    const int direct = open(argv[1], flags | O_DIRECT);
    if (direct < 0) fail("open_direct", errno);
    same(original, info(direct));
    if (sysconf(_SC_PAGESIZE) != long(page)) fail("page_size");
    const int advice = posix_fadvise(buffered, 0, 0, POSIX_FADV_RANDOM);
    if (advice) fail("fadvise", advice);
    if (!o.sample) {
        char magic[4];
        exact(buffered, magic, sizeof(magic), 0);
        if (std::memcmp(magic, "GGUF", 4)) fail("magic");
    }
    unsigned mem_align = 0, off_align = 0;
#ifdef STATX_DIOALIGN
    struct statx sx{};
    if (statx(direct, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
        (sx.stx_mask & STATX_DIOALIGN)) {
        mem_align = sx.stx_dio_mem_align;
        off_align = sx.stx_dio_offset_align;
        if (!mem_align || !off_align || page % mem_align || sector % off_align) fail("direct_alignment");
    }
#endif
    const int proc = open("/proc/self/io", O_RDONLY | O_CLOEXEC);
    if (proc < 0) fail("open_proc", errno);
    const Plan plan = make_plan(o, U(original.st_size));
    verify(buffered, direct, plan[0]);
    same(original, info(buffered));
    std::printf("{\"verified\":%llu,\"sample\":%s,\"seed\":%llu,\"mem_align\":%u,\"off_align\":%u}\n",
                (unsigned long long)o.checks, o.sample ? "true" : "false",
                (unsigned long long)o.seed, mem_align, off_align);
    std::fflush(stdout);
    {
        Team team(unsigned(o.threads));
        for (unsigned i = 1; i <= 4; ++i) {
            if (o.pass && i != o.pass) continue;
            const bool d = i == 2 || i == 3;
            team.run(i, d ? direct : buffered, d, plan[i], proc, original);
        }
    }
    close(proc);
    close(direct);
    close(buffered);
}
