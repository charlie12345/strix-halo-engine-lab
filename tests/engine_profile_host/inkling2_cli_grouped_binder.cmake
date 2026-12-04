# Inkling 2 command line: generation and the gate bind the HIP grouped MoE through ONE shared binder
# (bind_cli_hip_grouped_moe, the same switch + pretile resolver as strix-serve), never through a local copy.
file(READ "${STRIX_ROOT}/apps/inkling2_mini_gpu_main.hpp" text)
string(REGEX MATCHALL "bind_cli_hip_grouped_moe[(]" binds "${text}")
list(LENGTH binds n_binds)
string(REGEX MATCHALL "resolve_hip_grouped_switch[(]" switches "${text}")
list(LENGTH switches n_switches)
string(REGEX MATCHALL "set_wide_grouped_decode[(]" images "${text}")
list(LENGTH images n_images)
string(FIND "${text}" "cli::cli_grouped_moe_request(options.tier, loaded->scope.device_class)" generation)
if(NOT n_binds EQUAL 3 OR NOT n_switches EQUAL 1 OR NOT n_images EQUAL 1 OR generation EQUAL -1)
    message(FATAL_ERROR "inkling2 CLI grouped MoE binder is not shared: binder sites ${n_binds} (want definition + "
        "gate + generation = 3), switch resolutions ${n_switches} (want 1), image binds ${n_images} (want 1), "
        "generation request found=${generation}")
endif()
message(STATUS "inkling2 CLI grouped MoE: one shared binder for generation and the gate")
