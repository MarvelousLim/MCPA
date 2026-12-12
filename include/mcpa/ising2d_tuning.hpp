#pragma once

#include "mcpa/ising2d_cuda.hpp"

#include <string>

namespace mcpa::ising2d {

// Check configuration before opening output files or resuming a checkpoint.
void validate_kernel_mode(const std::string& mode);

// Construct after initialization or restore. Reuse on the same CUDA device
// and default stream for shells of this shape, sweep count and direction.
class EquilibrationPlan {
public:
    EquilibrationPlan(DeviceEngineView device, EngineShape shape, int sweeps,
                      Energy boundary, WalkDirection direction, const std::string& mode);
    ~EquilibrationPlan();
    EquilibrationPlan(const EquilibrationPlan&) = delete;
    EquilibrationPlan& operator=(const EquilibrationPlan&) = delete;

    [[nodiscard]] cudaError_t run(DeviceEngineView device, Energy boundary) const noexcept;
    int group_size() const noexcept { return group_; }
    int trial_replicas() const noexcept { return sample_; }
    int trial_sweeps() const noexcept { return trial_sweeps_; }
    const char* reason() const noexcept { return reason_; }

private:
    EngineShape shape_;
    int sweeps_;
    WalkDirection direction_;
    int group_ = 0;
    int sample_ = 0;
    int trial_sweeps_ = 0;
    const char* reason_ = "explicit";
    unsigned* bits_ = nullptr;
};

} // namespace mcpa::ising2d
