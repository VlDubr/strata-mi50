"""Replay the MI50 expert profile writer and light scratch bounds without a GPU."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[1] / "engine/src/dsv41_mi50"


def between(text, begin, end):
    start = text.index(begin)
    return text[start:text.index(end, start)]


def harness():
    model = (SRC / "ds4_model.cu").read_text(encoding="utf-8")
    iq = (SRC / "ds4_iq.cu").read_text(encoding="utf-8")
    args = (SRC / "ds4_iq.cuh").read_text(encoding="utf-8")
    return (TEST.replace("@WRITE@", between(model, "mutable double profile_due_ms", "std::vector<std::string> info_lines"))
            .replace("@SET@", between(args, "struct SetArgs {", "\n};") + "\n};")
            .replace("@ROWS@", between(iq, "constexpr int kLightRows =", "\n"))
            .replace("@EXP@", between(iq, "constexpr int kLightMaxExp =", "\n"))
            .replace("@CAP@", between(iq, "constexpr size_t light_capacity(", "LightBuf* light_buf(")))


TEST = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define STRATA_USE_HIP 1
#define STRATA_EXPERIMENTAL_GFX906 1
@SET@
@ROWS@
@EXP@
@CAP@

static double current_ms = 100;
double now_ms() { return current_ms; }
namespace os {
int calls = 0;
bool fail = false;
bool replace_file(const std::string& tmp, const std::string& name) {
    ++calls;
    return !fail && std::rename(tmp.c_str(),name.c_str()) == 0;
}
}
struct Profile {
    struct Options { std::string profile; bool profile_readonly = false; } o;
    std::vector<uint32_t> prof{1,2,3,4};
    @WRITE@
};
void check(const Profile& p, uint32_t first) {
    std::ifstream f(p.o.profile, std::ios::binary);
    uint32_t data[4]{};
    f.read(reinterpret_cast<char*>(data),sizeof(data));
    assert(f && data[0]==first && data[1]==2 && data[2]==3 && data[3]==4);
    assert(f.get()==EOF);
    assert(!std::ifstream(p.o.profile+".tmp"));
}

int main(int argc, char** argv) {
    assert(argc == 2);
    Profile p;
    p.save_profile(true);
    p.o.profile = "profile.bin";
    p.o.profile_readonly = true;
    p.save_profile(true);
    assert(os::calls==0);
    p.o.profile_readonly = false;
    p.save_profile(false);
    check(p,1);
    p.prof[0]=10;
    current_ms += 59999;
    p.save_profile(false);
    const bool delay = std::atoi(argv[1]) != 0;
    check(p,delay ? 1 : 10);
    ++current_ms;
    os::fail = true;
    int before = os::calls;
    p.save_profile(false);
    assert(os::calls == before+1);
    check(p,delay ? 1 : 10);
    os::fail = false;
    p.save_profile(false);
    assert(os::calls == before+2);
    check(p,10);
    p.prof[0]=77;
    p.save_profile(true);
    check(p,77);

    SetArgs a{};
    a.n_embd=5120; a.n_ff=2304;
    for (a.n_exp=1; a.n_exp<=kLightMaxExp; ++a.n_exp) {
        const size_t need=light_capacity(a,a.n_embd);
        assert(need==light_capacity(a,a.n_ff));
        assert(need >= (size_t)a.n_exp*kLightRows*a.n_embd);
        assert(need/32 >= (size_t)a.n_exp*kLightRows*(a.n_embd/32));
        const size_t bytes = need+(need/32)*sizeof(float);
        assert(bytes==(a.n_exp<=384 ? 34560u : 73728u)*1024);
    }
    a.n_exp=384; a.n_embd=12288;
    assert(light_capacity(a,12288)==(size_t)kLightMaxExp*kLightRows*12288);
    assert(light_capacity(a,2304)==(size_t)kLightMaxExp*kLightRows*8192);
}
"""


class Io17Test(unittest.TestCase):
    def test_idle_writes_and_light_bounds(self):
        compiler = os.environ.get("CXX", "g++")
        if not shutil.which(compiler) or os.name == "nt":
            self.skipTest("POSIX C++17 host required")
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "probe"
            flags = ["-fsanitize=undefined", "-fno-sanitize-recover=all"] if os.getenv("UBSAN") else []
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", *flags,
                            "-x", "c++", "-", "-o", str(exe)], input=harness(), text=True, check=True)
            for value in (None, "0", "60", "-60", "60s", "3601", "99999999999999999999"):
                with self.subTest(value=value):
                    env = os.environ.copy()
                    env.pop("DS4_MI50_PROFILE_SECONDS", None)
                    if value is not None:
                        env["DS4_MI50_PROFILE_SECONDS"] = value
                    subprocess.run([str(exe), str(int(value == "60"))], cwd=d, env=env, check=True)

    def test_shutdown_keeps_the_final_write(self):
        main = (SRC / "ds4_main.cpp").read_text(encoding="utf-8")
        serve = between(main, "int serve(", "    return 0;\n}")
        self.assertEqual(serve.count("m.save_profile(false);"), 2)
        self.assertIn("m.save_profile();", serve[serve.rindex("settle_stop();"):])


if __name__ == "__main__":
    unittest.main()
