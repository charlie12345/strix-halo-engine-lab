#include "step_inputs.cuh"
#include "strix/exec/step_lanes.hpp"

namespace strix::cuda::core::step_inputs {
namespace {

template <class View>
__global__ void scatter(const exec::StepBlock* step, View v) {
    detail::scatter_row(*step, v, threadIdx.x);
}

template <class View>
cudaError_t launch(const exec::StepBlock* step, View v, cudaStream_t stream) {
    scatter<<<1, kRows, 0, stream>>>(step, v);
    return cudaGetLastError();
}

__global__ void scatter_cohort_tokens(const exec::CohortTableRow* table, unsigned rows, std::uint32_t* ids) {
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) ids[row] = (table[row].flags & exec::step_valid) != 0U ? table[row].token : 0U;
}

}  // namespace

cudaError_t enqueue(const exec::StepBlock* step, Linear v, cudaStream_t stream) { return launch(step, v, stream); }
cudaError_t enqueue(const exec::StepBlock* step, Tree v, cudaStream_t stream) { return launch(step, v, stream); }
cudaError_t enqueue(const exec::StepBlock* step, FedRow v, cudaStream_t stream) { return launch(step, v, stream); }
cudaError_t enqueue(const exec::StepBlock* step, FedRows v, cudaStream_t stream) { return launch(step, v, stream); }
cudaError_t enqueue(const exec::StepBlock* step, Slots v, cudaStream_t stream) { return launch(step, v, stream); }

cudaError_t enqueue_cohort_tokens(const exec::CohortTableRow* table, unsigned rows,
                                  std::uint32_t* ids, cudaStream_t stream) {
    if (!table || !ids || rows == 0U || rows > exec::kCohortTableMaxRows) return cudaErrorInvalidValue;
    constexpr unsigned threads = 128U;
    scatter_cohort_tokens<<<(rows + threads - 1U) / threads, threads, 0, stream>>>(table, rows, ids);
    return cudaGetLastError();
}

}  // namespace strix::cuda::core::step_inputs
