#!/usr/bin/env python3
"""Screen sparse expert grids, independently of the Q8 prefill experiment.

python3 tools/mi50_projection16.py --emit build/projection16.cu
hipcc -O3 -std=c++17 -x hip --offload-arch=gfx906 -DSTRATA_USE_HIP=1 \
    -DSTRATA_EXPERIMENTAL_GFX906=1 -Iengine/include/strata/hip_compat \
    -Iengine/include -Iengine/third_party/ggml build/projection16.cu -o build/projection16
build/projection16 0 7 8

The HIP events time only the selected projection on prebuilt metadata.
Initial descriptor construction, H2D and Q8 quantization are excluded.
"""
import argparse
from pathlib import Path

if __package__:
    from . import mi50_chunk14 as base
else:
    import mi50_chunk14 as base


ROOT = Path(__file__).resolve().parents[1]


def once(src, before, after):
    if src.count(before) != 1:
        raise ValueError(f"unexpected projection source near {before!r}")
    return src.replace(before, after)


LIGHT = """    const unsigned slot = a.bounds[blockIdx.y];
    const int e = int(slot >> 21) - a.expert0, start = slot & 65535, count = (slot >> 16) & 31;"""
TILE = """    const unsigned slot = a.bounds[blockIdx.z];
    const int e = int(slot >> 21) - a.expert0, lo = int(slot & 65535) - a.row0, count = (slot >> 16) & 31;"""

GROUPS = r"""
    struct Group { bool tile; int rows[N]; };
    const Group groups[] = {
        {false,{0,0,1,1,2,2,2,2,3,3,4,4,5,6,6,7}},
        {false,{8,9,10,11,12,13,15,16,8,9,10,11,12,13,15,16}},
        {false,{0,1,5,0,7,9,10,24,11,12,17,13,14,0,15,16}},
        {false,{0,1,0,2,0,0,0,6,0,7,0,10,14,15,0,16}},
        {false,{0,1,17,0,23,0,0,0,0,0,0,24,0,31,0,16}},
        {true, {0,1,5,0,7,9,10,24,11,12,17,13,14,0,15,16}},
        {true, {17,0,2,1,4,7,18,8,9,10,11,12,14,19,23,26}},
        {true, {0,17,18,19,20,7,8,9,10,12,14,17,21,22,23,24}},
        {true, {17,18,19,20,21,22,23,17,18,19,20,21,22,23,17,18}}
    };
    for (const Group& group : groups) {
        const auto& rows = group.rows;
        std::vector<int> bounds{a.row0}, ids;
        a.max_rows = 0;
        a.skip_ge = 24;
        for (int i = 0; i < N; ++i) {
            const int r = rows[i];
            if (r > 0 && r < 24 && ((r > 16) == group.tile)) {
                a.max_rows = std::max(a.max_rows,r);
                ids.push_back(((Origin + i) << 21) | (r << 16) | bounds.back());
            }
            bounds.push_back(bounds.back() + r);
        }
        if (ids.empty() || bounds.back() - a.row0 > Rows) std::abort();
        a.bounds = upload(bounds);
        active = upload(ids);
        live_count = (int) ids.size();
"""


def source():
    folder = ROOT / "engine/src/dsv41_mi50"
    cu = (folder / "ds4_iq.cu").read_text(encoding="utf-8")
    prompt = (folder / "ds4_iq_hip_prompt.inc").read_text(encoding="utf-8")
    light = base.part(prompt, "template <int T, bool GU, int NE, int NT =", "// Busy experts")
    tile = base.part(prompt, "template <int T, bool GU, int RM>", "}  // namespace mi50_iq")
    light = once(light, "    const int e = blockIdx.y, start = a.bounds[e], count = a.bounds[e + 1] - start;", LIGHT)
    tile = once(tile, "    const int e = blockIdx.z, lo = a.bounds[e] - a.row0, count = a.bounds[e + 1] - a.bounds[e];", TILE)
    dispatch = base.selected(cu)
    clone = once(dispatch, base.part(cu, "struct LightBuf {", "std::mutex g_lmu"), "")
    clone = once(clone, "void deployed(SetArgs a, const int8_t* xq, const float* xd) {", """
void compact(SetArgs a, const int8_t* xq, const float* xd) {
    a.bounds = active;
    a.n_exp = live_count;
    a.expert0 = Origin;""")
    clone = clone.replace("launch_light", "launch_light16").replace("launch_set_tile", "launch_set_tile16")
    variant = "\n".join(("namespace mi50_iq {", light, tile, "}",
                         "constexpr int Origin = 301; int* active; int live_count;", clone))
    variant = variant.replace("prompt_light", "row_light16").replace("prompt_tile", "row_tile16")
    src = base.source(ROOT, final=True)
    src = once(src, dispatch, dispatch + "\n" + variant)
    # Place the extra index in the existing alignment gap after ldx. Keep
    # every old field at its production offset for the deployed comparison.
    src = once(src, "    int ldx = 0;", "    int ldx = 0, expert0 = 0;")
    src = once(src, "constexpr int N = 8, Rows = 256;", "constexpr int N = 16, Rows = 512;")
    src = once(src, base.part(src, "    const int groups[][N]", "        std::vector<Trial> cases;"), GROUPS)
    src = once(src, "        std::vector<uint8_t> ref(size), out(size);",
               '        cases.push_back({"compact",compact<T,GU>,{}});\n        std::vector<uint8_t> ref(size), out(size);')
    src = once(src, base.part(src, "                        const bool live = count", "                        int begin ="),
               "                        const bool live = count && count < 24 && ((count > 16) == group.tile);\n")
    # Keep the older independent reference only for correctness. Rotate
    # deployed and compact identically on the same weights and scratch.
    src = once(src, "        a.blobs = nullptr; a.stride = blob;",
               "        cases.erase(cases.begin());\n        a.blobs = nullptr; a.stride = blob;")
    src = once(src, '        std::printf("T=%d max=%d rows=%d us",T,a.max_rows,bounds.back() - a.row0);',
               '        std::printf("T=%d %s active=%d/%d rows=%d us",T,group.tile?"tile":"light",live_count,N,bounds.back()-a.row0);')
    src = once(src, "        OK(hipFree(const_cast<int*>(a.bounds)));",
               "        OK(hipFree(active)); OK(hipFree(const_cast<int*>(a.bounds)));")
    return once(src, "chunk14 exact", "projection16 exact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", required=True, type=Path)
    args = parser.parse_args()
    args.emit.parent.mkdir(parents=True, exist_ok=True)
    args.emit.write_bytes(source().encode("utf-8"))
