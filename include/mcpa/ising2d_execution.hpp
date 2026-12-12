#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mcpa::ising2d {

// Package policy is independent of the spin-layout policy. Width counts
// independent seeds, never replicas within one scientific population.
struct ExecutionPlan {
    int width;
    const char* reason;
};

inline ExecutionPlan plan_execution(const std::string& mode, const std::string& kernel,
                                    int runs, bool checkpoints, int replicas, int sites,
                                    int sweeps, int sm_count, int l2_bytes) {
    constexpr int max_width = 32;
    if (mode == "serial") return {1, "explicit"};
    int limit = max_width;
    if (mode.compare(0, 6, "batch:") == 0) {
        const auto end = mode.data() + mode.size();
        const auto parsed = std::from_chars(mode.data() + 6, end, limit);
        if (parsed.ec != std::errc{} || parsed.ptr != end || limit < 2 || limit > max_width)
            throw std::invalid_argument("batch width must be 2..32");
    } else if (mode != "batch" && mode != "auto") {
        throw std::invalid_argument("--execution expects auto, serial, batch or batch:N");
    }
    const bool forced = mode != "auto";
    if (checkpoints || (kernel != "auto" && kernel != "reference")) {
        if (forced)
            throw std::invalid_argument("batch requires no checkpoints and kernel auto or reference");
        return {1, checkpoints ? "checkpoint" : "kernel-override"};
    }
    if (runs == 1) {
        if (forced) throw std::invalid_argument("batch requires --runs >= 2");
        return {1, "single-walk"};
    }
    // Bound the combined byte-spin population, and avoid multiplying
    // allocations for a production job accidentally launched in batch mode.
    const std::int64_t bytes = std::int64_t(replicas) * sites;
    const int capacity = static_cast<int>((32LL << 20) / bytes);
    if (forced) {
        const int width = std::min(limit, runs);
        if (width > capacity || std::int64_t(width) * replicas > 65536)
            throw std::invalid_argument("batch exceeds 32 MiB of spins or 65536 replicas");
        return {width, "explicit"};
    }
    if (replicas > 512 || bytes * sweeps > 1000000) return {1, "large-walk"};
    // Aim for one 128-thread block per SM while keeping spins within half L2.
    const int width = std::min({runs, max_width, capacity,
        static_cast<int>(std::max(l2_bytes, 0) / 2 / bytes),
        (128 * sm_count + replicas - 1) / replicas});
    if (width < 2) return {1, "device-limit"};
    return {width, "small-walks"};
}

} // namespace mcpa::ising2d
