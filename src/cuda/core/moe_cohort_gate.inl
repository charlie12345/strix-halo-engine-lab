// CUDA binding of the microscaled R1 expert union. Included from its detail namespace.

// Only the mask build reads the full route. A warp scans one expert at a time
// inside one CTA, so the compact count needs no stream reset or host read.
template <unsigned TopK>
__global__ __launch_bounds__(kThreads) void build_cohort_gate(Args args, unsigned rows,
                                                            r1_route::CohortGatePlan* plan) {
    using namespace r1_route;
    __shared__ unsigned ids[kCohortGateAssignments];
    __shared__ unsigned count;
    const unsigned assignments = rows * TopK;
    for (unsigned a = threadIdx.x; a < assignments; a += kThreads) {
        ids[a] = args.failure && args.failure[a / TopK] != 0U ? args.experts : args.ids[a];
    }
    if (threadIdx.x == 0U) count = 0U;
    __syncthreads();
    const unsigned lane = threadIdx.x % kWarp;
    for (unsigned expert = threadIdx.x / kWarp; expert < args.experts; expert += kWarps) {
        unsigned masks[kCohortGateWords];
        unsigned nonempty = 0U;
#pragma unroll
        for (unsigned word = 0; word < kCohortGateWords; ++word) {
            const unsigned a = word * kWarp + lane;
            masks[word] = wave_ballot(a < assignments && ids[a] == expert);
            nonempty |= masks[word];
        }
        if (lane == 0U && nonempty != 0U) {
            auto& entry = plan->entries[atomicAdd(&count, 1U)];
            entry.expert = expert;
#pragma unroll
            for (unsigned word = 0; word < kCohortGateWords; ++word) entry.mask[word] = masks[word];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0U) plan->count = count;
}

template <packed::MatrixFormat Format, unsigned TopK, unsigned GateColumns>
__global__ __launch_bounds__(kThreads) void gate_up_cohort(Args args, const r1_route::CohortGatePlan* plan) {
    if (blockIdx.y >= plan->count) return;
    const auto& entry = plan->entries[blockIdx.y];
    unsigned mask[r1_route::kCohortGateWords];
#pragma unroll
    for (unsigned word = 0; word < r1_route::kCohortGateWords; ++word) mask[word] = entry.mask[word];
    gate_up_union_expert<Format, TopK, GateColumns, kUnionInputs<r1_route::kWideUnionRows>>(args, entry.expert, mask);
}
