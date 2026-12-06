# TOML spec execution: models/spec/*.toml lowered onto the backend catalogue (src/exec/lowering.cpp), the HIP stage
# resolver (host) and the HIP executor of compiled spec programs (src/exec/executor_hip.hip).
if(TARGET strix_model_decl AND TARGET strix_exec_catalog)
    add_library(strix_exec_lowering STATIC src/exec/lowering.cpp src/exec/hip_stage_resolver.cpp)
    target_include_directories(strix_exec_lowering PUBLIC include PRIVATE src)
    target_link_libraries(strix_exec_lowering PUBLIC strix_exec_catalog strix_model_decl)
    strix_target_warnings(strix_exec_lowering)

    if(BUILD_TESTING)
        add_executable(strix-exec-decl-lowering-tests tests/exec/decl_lowering_tests.cpp)
        target_include_directories(strix-exec-decl-lowering-tests PRIVATE src)
        target_link_libraries(strix-exec-decl-lowering-tests PRIVATE strix_exec_lowering)
        strix_target_warnings(strix-exec-decl-lowering-tests)
        add_test(NAME strix-exec-decl-lowering-tests COMMAND strix-exec-decl-lowering-tests "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(strix-exec-decl-lowering-tests PROPERTIES LABELS "host;cpu;plan" TIMEOUT 30)
        # Node tool (needs a checkpoint, no GPU): admits a spec against the pack's headers. Not a CTest.
        add_executable(strix-exec-spec-pack-check tests/exec/spec_pack_check.cpp)
        target_include_directories(strix-exec-spec-pack-check PRIVATE src)
        target_link_libraries(strix-exec-spec-pack-check PRIVATE strix_exec_lowering strix-weight)
        strix_target_warnings(strix-exec-spec-pack-check)
    endif()

    if(STRIX_ENABLE_HIP_RUNTIME)
        add_library(strix_exec_hip STATIC src/exec/executor_hip.hip)
        target_include_directories(strix_exec_hip PUBLIC include PRIVATE src)
        target_include_directories(strix_exec_hip SYSTEM PUBLIC "${STRIX_HIP_INCLUDE_DIR}")
        set_target_properties(strix_exec_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON
                              HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
        target_link_libraries(strix_exec_hip PUBLIC strix_exec_lowering "${STRIX_HIP_RUNTIME_LIBRARY}")
        strix_target_warnings(strix_exec_hip)
    endif()
endif()
