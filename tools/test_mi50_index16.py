#!/usr/bin/env python3
"""Check that the two-key path is confined to the intended MI50 prefill dispatch."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from . import mi50_index16 as probe
    from . import test_mi50_index14 as dispatch
else:
    import mi50_index16 as probe
    import test_mi50_index14 as dispatch


TEST = r"""
int main(int argc, char** argv) {
    assert(argc == 3);
    const bool paired = !std::strcmp(argv[1], "1");
    const bool single = !std::strcmp(argv[2], "1");
    for (bool device : {false,true})
    for (bool reject : {false,true})
    for (int n : {16383,16384,16385,65536,262144})
    for (int T : {1,2,3,4,8})
    for (int gen : {0,1,2}) {
        supported = device;
        mi50_index15::rejected.store(reject);
        const bool on = single && device && !reject && n >= 16384;
        const bool want = on && paired && T >= 4 && gen;
        Rows r{};
        r.gen = gen;
        int cand = 0;
        last.clear();
        index_score(nullptr,nullptr,nullptr,32,128,T,n,gen==2 ? &cand : nullptr,
                    2048,8,r,nullptr,n,nullptr,kKvFp4p);
        assert((last.find("mi50_index15::score_tile") != std::string::npos) == on);
        assert((last.find("cdiv(n, 512)") != std::string::npos) == want);
        assert((last.find("score_tile16") != std::string::npos) == want);
        last.clear();
        index_score_multi(nullptr,nullptr,KvPtrs{},32,128,T,n,nullptr,0,1,r,nullptr,n,nullptr,kKvFp4p);
        assert(last.find("cdiv(n, 512)") == std::string::npos);
    }
}
"""


class Index16Test(unittest.TestCase):
    def test_probe(self):
        src = probe.source()
        self.assertIn('{"index15",single_key,{}},{"index16",score15,{}}', src)
        self.assertIn('setenv("DS4_MI50_INDEX16","1",1)', src)
        self.assertIn('mi50_index15::score_tile16', src)
        self.assertIn('score.erase(score.begin())', src)

    @unittest.skipUnless(shutil.which(dispatch.CXX), "requires a C++17 compiler")
    def test_dispatch(self):
        code = dispatch.harness().split("int main(int argc,", 1)[0] + TEST
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "dispatch"
            flags = ["-std=c++17", "-O1"]
            if os.environ.get("UBSAN") == "1":
                flags += ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            subprocess.run([dispatch.CXX, *flags, "-x", "c++", "-", "-o", str(exe)],
                           input=code, text=True, check=True)
            for paired in ("", "0", "1", "10"):
                for single in ("0", "1"):
                    with self.subTest(paired=paired, single=single):
                        env = dict(os.environ, DS4_MI50_INDEX14="1", DS4_MI50_INDEX15=single, DS4_MI50_INDEX16=paired)
                        subprocess.run([exe, paired, single], check=True, env=env)


if __name__ == "__main__":
    unittest.main()
