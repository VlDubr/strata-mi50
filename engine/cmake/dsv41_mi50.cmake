# DeepSeek-V4.1-Flash: the third engine path (src/dsv41_mi50, from Project Maya's maya-ds4, MIT, third_party/project-maya).
# Its own executable for now (strata-dsv41); a family switch in `strata` comes after first light.  OFF by default: it
# changes no existing target (the vendored kernels live in strata::dsv41k, so no symbol is shared with strata_kernels).
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
  if(STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906)
    add_library(strata_dsv41_kernels STATIC src/dsv41_mi50/vendor/exl3.cu src/dsv41_mi50/vendor/sampler.cu src/dsv41_mi50/vendor/moe_win.cu
                src/dsv41_mi50/vendor/exl3_cpu.cpp)
    if(NOT STRATA_ENABLE_HIP)   # (the pre-sm_80 NVIDIA decode kernels exl3.cu dispatches to)
      target_sources(strata_dsv41_kernels PRIVATE src/dsv41_mi50/vendor/exl3_legacy.cu)
    endif()
    target_include_directories(strata_dsv41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
    target_link_libraries(strata_dsv41_kernels PUBLIC ${_strata_gpu_runtime_target})
    add_executable(strata-dsv41 src/dsv41_mi50/ds4_main.cpp src/dsv41_mi50/ds4_model.cu src/dsv41_mi50/ds4_kernels.cu src/dsv41_mi50/glm5_kernels.cu src/dsv41_mi50/glm5_vision.cu src/dsv41_mi50/ds4_vision.cu
                   src/dsv41_mi50/ds4_gguf.cu src/dsv41_mi50/ds4_gguf_cpu.cpp src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_iq_cpu.cpp
                   src/dsv41_mi50/ds4_tq.cu src/dsv41_mi50/ds4_tq_cpu.cpp src/dsv41_mi50/ds4_gg_cpu.cpp src/dsv41_mi50/ds4_packinfo.cpp src/platform/io_priority.cpp)
    # the commit the binary was built from, readable with --version (set -DSTRATA_BUILD_ID=... for a tree without .git)
    if(NOT STRATA_BUILD_ID AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../BUILD_ID)   # (a git archive has no .git: the packer writes the commit here)
      file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../BUILD_ID STRATA_BUILD_ID LIMIT_COUNT 1)
    endif()
    if(NOT STRATA_BUILD_ID)
      execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR}/.. rev-parse --short=9 HEAD OUTPUT_VARIABLE STRATA_BUILD_ID
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    if(NOT STRATA_BUILD_ID)
      set(STRATA_BUILD_ID unknown)
    endif()
    set_source_files_properties(src/dsv41_mi50/ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\"")
    target_include_directories(strata-dsv41 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    # strata_prefill: the RDNA3 WMMA dense GEMM (src/prefill/wmma_gemm.cu), which gemm() prefers over hipBLAS on gfx11 (measured
    # 4.97 -> 20-40 TFLOPS on this part: the chunked prompt's dense GEMM is 11.1 s of a 4K prompt at the library's rate)
    target_link_libraries(strata-dsv41 PRIVATE strata_prefill strata_dsv41_kernels ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
    if(STRATA_ROCBLAS_AVAILABLE AND TARGET roc::rocblas)
      set_property(SOURCE src/dsv41_mi50/ds4_model.cu APPEND PROPERTY COMPILE_DEFINITIONS STRATA_ROCBLAS_AVAILABLE=1)
      target_link_libraries(strata-dsv41 PRIVATE roc::rocblas)
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(strata-dsv41 PRIVATE Threads::Threads)
    if(STRATA_ENABLE_MFLASHKV AND TARGET strata_mflashkv)   # the DeepSeek engine path shares the SSD KV store
      target_link_libraries(strata-dsv41 PRIVATE strata_mflashkv)
    endif()
    if(WIN32 AND STRATA_ENABLE_HIP)   # cudaMemGetInfo is the DXGI-budgeted hip_compat::mem_get_info (src/core/device.cu): on a Strix Halo the
      # carve-out is not all the GPU may use, and the engine sizes its expert tiers by what the budget says is free
      target_link_libraries(strata-dsv41 PRIVATE strata_core)
    endif()
    if(STRATA_NATIVE_EXPERTS)   # Strata's CPU trellis kernels (tq_cpu.hpp) for the trellis experts on the CPU lane
      target_link_libraries(strata-dsv41 PRIVATE ggml-cpu strata_kernels_cpu)
      target_compile_definitions(strata-dsv41 PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    if(STRATA_NATIVE_EXPERTS)
      # the CPU lane's ggml-type rows: ggml-cpu's dots against Strata's AVX2 i-quant rows (bits and GB/s); no GPU, no model
      add_executable(ds4_gg_bench tests/dsv41/gg_dot_bench.cpp src/dsv41_mi50/ds4_gg_cpu.cpp)
      target_include_directories(ds4_gg_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
      target_link_libraries(ds4_gg_bench PRIVATE ggml-cpu strata_kernels_cpu Threads::Threads)
      target_compile_definitions(ds4_gg_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
      # the PCIe lane's cost model on this CPU (Project Maya #312's tests/ds4_lane_bench): no GPU, no model
      add_executable(ds4_lane_bench tests/dsv41/ds4_lane_bench.cpp src/dsv41_mi50/ds4_gguf_cpu.cpp src/dsv41_mi50/ds4_iq_cpu.cpp
                     src/dsv41_mi50/ds4_tq_cpu.cpp src/dsv41_mi50/ds4_gg_cpu.cpp)
      target_include_directories(ds4_lane_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
      target_link_libraries(ds4_lane_bench PRIVATE ggml-cpu strata_dsv41_kernels strata_kernels_cpu Threads::Threads)
      target_compile_definitions(ds4_lane_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    # the GGUF kernels against a double-precision reference, the PCIe lane's streamed experts against the VRAM ones' bit for
    # bit (--lane), and the packed KV caches against the BF16 rows (needs a GPU, no model; built by name)
    add_executable(ds4_gguf_test EXCLUDE_FROM_ALL tests/dsv41/ds4_gguf_test.cu src/dsv41_mi50/ds4_gguf.cu src/dsv41_mi50/ds4_gguf_cpu.cpp
                   src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_iq_cpu.cpp src/dsv41_mi50/ds4_kernels.cu src/dsv41_mi50/ds4_tq.cu
                   src/dsv41_mi50/ds4_tq_cpu.cpp src/dsv41_mi50/ds4_gg_cpu.cpp)
    target_include_directories(ds4_gguf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    target_link_libraries(ds4_gguf_test PRIVATE strata_prefill strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)
    if(STRATA_NATIVE_EXPERTS)
      target_link_libraries(ds4_gguf_test PRIVATE ggml-cpu strata_kernels_cpu)
      target_compile_definitions(ds4_gguf_test PRIVATE STRATA_DSV41_TQ_CPU=1)
    endif()
    # the router on a non-finite gate input (valid, distinct picks; the same picks as the host's top-k when finite) and its
    # launch times; needs a GPU, no model; built by name
    # GLM-5.3-Flash's kernels against double-precision references; needs a GPU, no model
    add_executable(glm5_kernels_test EXCLUDE_FROM_ALL tests/dsv41/glm5_kernels_test.cu src/dsv41_mi50/glm5_kernels.cu)
    target_include_directories(glm5_kernels_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
    target_link_libraries(glm5_kernels_test PRIVATE ${_strata_gpu_runtime_target})
    add_executable(ds4_route_guard_test EXCLUDE_FROM_ALL tests/dsv41/ds4_route_guard_test.cu src/dsv41_mi50/ds4_kernels.cu)
    target_include_directories(ds4_route_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
    target_link_libraries(ds4_route_guard_test PRIVATE strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)
    add_executable(ds4_sparse_combine_test EXCLUDE_FROM_ALL tests/dsv41/moe_combine_sparse_test.cu src/dsv41_mi50/ds4_kernels.cu)
    target_include_directories(ds4_sparse_combine_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
    target_link_libraries(ds4_sparse_combine_test PRIVATE strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)
    if(STRATA_NATIVE_EXPERTS)
      # the trellis experts (device kernels ds4_tq.cu, CPU lane ds4_tq_cpu.cpp) against a double reference; needs a GPU, no model
      # both test .cpp files launch kernels, so they compile as HIP on the AMD backend and as CUDA on the NVIDIA one
      if(STRATA_ENABLE_HIP)
        set(_ds4_test_lang HIP)
      elseif(STRATA_ENABLE_CUDA)
        set(_ds4_test_lang CUDA)
      else()
        set(_ds4_test_lang CXX)
      endif()
      set_source_files_properties(tests/dsv41/tq_expert_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      add_executable(ds4_tq_test tests/dsv41/tq_expert_test.cpp src/dsv41_mi50/ds4_tq.cu src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_tq_cpu.cpp
                     src/dsv41_mi50/ds4_iq_cpu.cpp src/dsv41_mi50/ds4_gg_cpu.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/trellis/tqenc.cpp)
      target_include_directories(ds4_tq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_tq_test PRIVATE ggml-cpu strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_tq_test PRIVATE STRATA_DSV41_TQ_CPU=1)
      # the same with the plain-FMA tile instead of the gfx12 WMMA one (what CUDA and gfx11 builds run)
      add_executable(ds4_tq_test_portable tests/dsv41/tq_expert_test.cpp src/dsv41_mi50/ds4_tq.cu src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_tq_cpu.cpp
                     src/dsv41_mi50/ds4_iq_cpu.cpp src/dsv41_mi50/ds4_gg_cpu.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../terminal/tools/trellis/tqenc.cpp)
      target_include_directories(ds4_tq_test_portable PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_tq_test_portable PRIVATE ggml-cpu strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_tq_test_portable PRIVATE STRATA_DSV41_TQ_CPU=1 DS4_TQ_PORTABLE=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_tq_test_portable PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_tq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the i-quant experts (ds4_iq.cu) against ggml's own decode of the same blocks + a double reference, device and CPU
      # lane, for every type the device takes: the gate a new type (IQ2_XS ..) has to pass before the engine uses it
      set_source_files_properties(tests/dsv41/iq_expert_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      # GLM-5.3's experts on the device: the expert kernels' rate and a hash of their output.  usage: glm5_moe_bench [rows] [experts]
      add_executable(glm5_moe_bench EXCLUDE_FROM_ALL tests/dsv41/glm5_moe_bench.cu src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_tq.cu)
      target_include_directories(glm5_moe_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(glm5_moe_bench PRIVATE ggml-cpu strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      if(STRATA_ENABLE_HIP)
        target_compile_options(glm5_moe_bench PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      add_executable(ds4_iq_test tests/dsv41/iq_expert_test.cpp src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_iq_cpu.cpp
                     src/dsv41_mi50/ds4_gg_cpu.cpp src/dsv41_mi50/ds4_tq.cu src/dsv41_mi50/ds4_tq_cpu.cpp)
      target_include_directories(ds4_iq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
      target_link_libraries(ds4_iq_test PRIVATE ggml-cpu strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
      target_compile_definitions(ds4_iq_test PRIVATE STRATA_DSV41_TQ_CPU=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_iq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the dense weights (ds4_iq.cu dequant_rows / mv / f16_rows, ds4_gguf.cu rows / mv, the chunk GEMM) against a CPU reference for every
      # dense type and shape, no ggml, no model: tests/dsv41/dq_dense_test.cpp (run_dq_test.sh runs it a process a type and kernel)
      set_source_files_properties(tests/dsv41/dq_dense_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
      add_executable(ds4_dq_test tests/dsv41/dq_dense_test.cpp src/dsv41_mi50/ds4_iq.cu src/dsv41_mi50/ds4_tq.cu src/dsv41_mi50/ds4_gguf.cu)
      target_include_directories(ds4_dq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include
                                 ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_link_libraries(ds4_dq_test PRIVATE strata_prefill ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target} Threads::Threads)
      target_compile_definitions(ds4_dq_test PRIVATE DQ_TEST_GGUF=1 DQ_TEST_GEMM=1)
      if(STRATA_ENABLE_HIP)
        target_compile_options(ds4_dq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endif()
      # the kept conversations' .meta file and prefix matching (ds4_slotmeta.hpp): no GPU, no model
      add_executable(ds4_slot_test tests/dsv41/slot_test.cpp)
      target_include_directories(ds4_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_slot_test PRIVATE cxx_std_17)
      # Standalone checks for the MI50 expert planner and CPU job publication.
      add_executable(ds4_placement_test tests/dsv41/ds4_placement_test.cpp)
      target_include_directories(ds4_placement_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_placement_test PRIVATE cxx_std_17)
      add_executable(ds4_prompt_reuse_test tests/dsv41/ds4_prompt_reuse_test.cpp)
      target_include_directories(ds4_prompt_reuse_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_prompt_reuse_test PRIVATE cxx_std_17)
      add_executable(ds4_pool_test tests/dsv41/ds4_pool_test.cpp)
      target_include_directories(ds4_pool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_pool_test PRIVATE cxx_std_17)
      target_link_libraries(ds4_pool_test PRIVATE Threads::Threads)
      # restore points (ds4_marks.hpp, from Project Maya #639): which point a prompt goes back to, which ones a read keeps
      add_executable(ds4_marks_test tests/dsv41/marks_test.cpp)
      target_include_directories(ds4_marks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_marks_test PRIVATE cxx_std_17)
      # the staging ring's slots by the measured host link (ds4_ring_link.hpp, from Project Maya #609)
      add_executable(ds4_ring_link_test tests/dsv41/ring_link_test.cpp)
      target_include_directories(ds4_ring_link_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_ring_link_test PRIVATE cxx_std_17)
      # the serve loop's event queue (ds4_evt.hpp, from Project Maya #587)
      add_executable(ds4_evt_test tests/dsv41/evt_test.cpp)
      target_include_directories(ds4_evt_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_evt_test PRIVATE cxx_std_17)
      find_package(Threads)
      if(Threads_FOUND)
        target_link_libraries(ds4_evt_test PRIVATE Threads::Threads)
      endif()
      add_executable(ds4_experts_rule_test tests/dsv41/experts_rule_test.cpp)
      target_include_directories(ds4_experts_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_experts_rule_test PRIVATE cxx_std_17)
      # the timing pick's per-size-class flow correction (ds4_path_policy.hpp, from Project Maya #612)
      add_executable(ds4_path_policy_test tests/dsv41/path_policy_test.cpp)
      target_include_directories(ds4_path_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_path_policy_test PRIVATE cxx_std_17)
      add_executable(ds4_pick_rule_test tests/dsv41/pick_rule_test.cpp)
      target_include_directories(ds4_pick_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50)
      target_compile_features(ds4_pick_rule_test PRIVATE cxx_std_17)
    endif()
    if(STRATA_ENABLE_HIP)
      foreach(_t strata_dsv41_kernels strata-dsv41)
        target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
      endforeach()
    endif()
  endif()
endif()

# ---- DeepSeek-V4.1 on a box with no GPU toolkit ------------------------------------------------
# The whole DSV41 block above lives inside if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP), so with neither backend on
# -DSTRATA_BUILD_DSV41=ON was silently unused and the host-side benchmark could not be built at all (found on p1004,
# 2026-10-23: the CPU lane is exactly what a box without a usable GPU needs to measure).  This branch builds the one target
# that has no device code, so the CPU-lane A/B runs anywhere.
if(STRATA_BUILD_DSV41 AND NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  message(STATUS "STRATA_BUILD_DSV41: no GPU backend, building the host-side benchmark only (ds4_gg_bench)")
  if(STRATA_NATIVE_EXPERTS)
    add_executable(ds4_gg_bench tests/dsv41/gg_dot_bench.cpp src/dsv41_mi50/ds4_gg_cpu.cpp)
    target_include_directories(ds4_gg_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41_mi50
                               ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_ggml_root}/ggml/include)
    target_link_libraries(ds4_gg_bench PRIVATE ggml-cpu strata_kernels_cpu Threads::Threads)
    target_compile_definitions(ds4_gg_bench PRIVATE STRATA_DSV41_TQ_CPU=1)
  endif()
endif()
