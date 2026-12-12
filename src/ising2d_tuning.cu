#include "mcpa/ising2d_tuning.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <stdexcept>
#include <vector>

namespace mcpa::ising2d {
namespace {
constexpr int threads = 128;
constexpr std::size_t MiB = 1024 * 1024;

int parse_mode(const std::string& mode) {
    if (mode == "auto" || mode == "benchmark" || mode == "reference" || mode == "packed") return 0;
    if (mode.compare(0, 7, "packed:") == 0) {
        int n = 0;
        for (char c : mode.substr(7)) {
            if (c < '0' || c > '9' || n > (INT_MAX - (c - '0')) / 10)
                throw std::invalid_argument("invalid packed group size");
            n = n * 10 + c - '0';
        }
        if (n > 0) return n;
    }
    throw std::invalid_argument("MCPA_KERNEL must be auto, benchmark, reference, packed or packed:<positive group>");
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Ising kernel selection: ") + cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* data = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFree(data); }
    bool allocate(std::size_t count) {
        auto rc = cudaMalloc(&data, count * sizeof(T));
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return false;
        }
        check(rc);
        return true;
    }
};

// One warp per word. All lanes participate even in a partially filled word.
template<bool pack>
__global__ void convert(Spin* spins, unsigned* bits, int sites,
                        unsigned words, std::size_t total) {
    const unsigned lane = threadIdx.x % 32;
    const std::size_t word = std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (word >= total) return;
    const unsigned j = (word % words) * 32 + lane;
    const auto index = (word / words) * sites + j;
    if (pack) {
        const auto mask = __ballot_sync(0xffffffffu, j < unsigned(sites) && spins[index] > 0);
        if (!lane) bits[word] = mask;
    } else if (j < unsigned(sites)) {
        spins[index] = ((bits[word] >> lane) & 1u) ? spin_up : spin_down;
    }
}

// Specialize the measured size. Other L use exactly the same geometry helper.
template<int fixed_L>
__global__ void advance(DeviceEngineView d, EngineShape shape, unsigned* bits,
                        unsigned words, int attempts, Energy boundary, WalkDirection direction) {
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= unsigned(shape.replicas)) return;
    const int L = fixed_L ? fixed_L : shape.linear_size;
    const unsigned N = fixed_L ? fixed_L * fixed_L : shape.site_count;
    auto* row = bits + std::size_t(r) * words;
    auto spin = [&](unsigned j) { return 2 * int((row[j / 32] >> (j % 32)) & 1u) - 1; };
    auto rng = d.philox[r];
    Energy energy = d.population.energies[r];
    FlipCount flips = 0;
    for (int k = 0; k < attempts; ++k) {
        const unsigned j = curand(&rng) % N;
        const auto n = square_torus_neighbors_unchecked(j, L);
        const int sum = spin(n.left) + spin(n.right) + spin(n.up) + spin(n.down);
        const Energy candidate = energy + 2 * spin(j) * sum;
        if (strict_constraint(candidate, boundary, direction)) {
            row[j / 32] ^= 1u << (j % 32);
            energy = candidate;
            ++flips;
        }
    }
    d.philox[r] = rng;
    d.population.energies[r] = energy;
    d.population.flip_counts[r] = flips;
}

unsigned words_per_row(EngineShape shape) { return (unsigned(shape.site_count) + 31) / 32; }

cudaError_t launch(DeviceEngineView d, EngineShape shape, int sweeps, Energy boundary,
                   WalkDirection direction, int group, unsigned* bits) {
    if (!group) return equilibrate(d, shape, sweeps, boundary, direction);
    const unsigned words = words_per_row(shape);
    const int attempts = sweeps * shape.site_count;
    while (shape.replicas > 0) {
        const int count = std::min(shape.replicas, group);
        auto part = shape;
        part.replicas = count;
        const auto total = std::size_t(count) * words;
        const unsigned blocks = (unsigned(count) + threads - 1) / threads;
        const unsigned grid = (total + 7) / 8;
        convert<true><<<grid,256>>>(d.population.spins, bits, shape.site_count, words, total);
        auto rc = cudaPeekAtLastError();
        if (rc != cudaSuccess) return rc;
        if (shape.linear_size == 100)
            advance<100><<<blocks,threads>>>(d, part, bits, words, attempts, boundary, direction);
        else
            advance<0><<<blocks,threads>>>(d, part, bits, words, attempts, boundary, direction);
        rc = cudaPeekAtLastError();
        if (rc != cudaSuccess) return rc;
        convert<false><<<grid,256>>>(d.population.spins, bits, shape.site_count, words, total);
        rc = cudaPeekAtLastError();
        if (rc != cudaSuccess) return rc;
        d.population.spins += std::size_t(count) * shape.site_count;
        d.population.energies += count;
        d.population.flip_counts += count;
        d.philox += count;
        shape.replicas -= count;
    }
    return cudaSuccess;
}

struct Trial {
    Buffer<Spin> spins;
    Buffer<Energy> energies;
    Buffer<FlipCount> flips;
    Buffer<PhiloxState> rng;
    bool allocate(EngineShape shape) {
        return spins.allocate(spin_bytes(shape)) && energies.allocate(shape.replicas)
            && flips.allocate(shape.replicas) && rng.allocate(shape.replicas);
    }
    DeviceEngineView view() const {
        return {{spins.data, energies.data, flips.data}, rng.data};
    }
    void reset(DeviceEngineView source, EngineShape shape) const {
        check(cudaMemcpyAsync(spins.data, source.population.spins, spin_bytes(shape), cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(energies.data, source.population.energies, energy_bytes(shape), cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(rng.data, source.philox, philox_bytes(shape), cudaMemcpyDeviceToDevice));
        // Both kernels overwrite the per-call flip count.
    }
};

__global__ void compare_bytes(const unsigned char* a, const unsigned char* b,
                              std::size_t n, int* mismatch) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if (a[i] != b[i]) {
            atomicExch(mismatch, 1);
            return;
        }
}

bool equal(const Trial& a, const Trial& b, EngineShape shape, int* mismatch) {
    check(cudaMemset(mismatch, 0, sizeof(int)));
    auto compare = [&](const void* x, const void* y, std::size_t n) {
        compare_bytes<<<256,256>>>(static_cast<const unsigned char*>(x),
                                    static_cast<const unsigned char*>(y), n, mismatch);
        check(cudaPeekAtLastError());
    };
    compare(a.spins.data, b.spins.data, spin_bytes(shape));
    compare(a.energies.data, b.energies.data, energy_bytes(shape));
    compare(a.flips.data, b.flips.data, flip_count_bytes(shape));
    compare(a.rng.data, b.rng.data, philox_bytes(shape));
    int result;
    check(cudaMemcpy(&result, mismatch, sizeof(int), cudaMemcpyDeviceToHost));
    return result == 0;
}

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

struct Candidate {
    int group;
    std::array<float, 3> samples{};
    float median() {
        std::sort(samples.begin(), samples.end());
        return samples[1];
    }
};

} // namespace

void validate_kernel_mode(const std::string& mode) { parse_mode(mode); }

EquilibrationPlan::EquilibrationPlan(DeviceEngineView device, EngineShape shape, int sweeps,
                                     Energy boundary, WalkDirection direction, const std::string& mode)
    : shape_(shape), sweeps_(sweeps), direction_(direction) {
    const int requested = parse_mode(mode);
    if (shape.linear_size < 3 || std::int64_t(shape.linear_size) * shape.linear_size != shape.site_count
        || shape.replicas < 1 || sweeps < 0 || sweeps > INT_MAX / shape.site_count
        || !device.population.spins || !device.population.energies
        || !device.population.flip_counts || !device.philox)
        throw std::invalid_argument("invalid Ising equilibration plan");
    if (mode == "reference") return;
    const bool automatic = mode == "auto";
    if ((automatic || mode == "benchmark") && (sweeps == 0 || shape.replicas < threads ||
                      std::int64_t(shape.site_count) * sweeps * shape.replicas < 1000000)) {
        reason_ = "small-workload";
        return;
    }

    int index;
    cudaDeviceProp gpu{};
    check(cudaGetDevice(&index));
    check(cudaGetDeviceProperties(&gpu, index));
    // Below L2 capacity, the byte layout can already benefit from reuse.
    // Keep equality eligible for packing. Forced and timed modes bypass this gate.
    if (automatic && gpu.l2CacheSize > 0 &&
        spin_bytes(shape) < static_cast<std::size_t>(gpu.l2CacheSize)) {
        reason_ = "population-fits-l2";
        return;
    }
    const auto words = words_per_row(shape);
    const auto row = sizeof(unsigned) * words;
    // Center the search on a power of two using at most half the L2 cache.
    const auto target = std::max(gpu.l2CacheSize, 0) / 2 / row;
    int center = threads;
    while (std::size_t(center) * 2 <= target) center *= 2;
    Buffer<unsigned> bits;
    if (mode != "benchmark") {
        // Auto is purely analytic. Only allocate the packed buffer used by real shells.
        if (automatic && target < threads) {
            reason_ = "insufficient-cache";
            return;
        }
        group_ = std::min(requested ? requested : center, shape.replicas);
        if (std::size_t(group_) * words > std::size_t(gpu.maxGridSize[0]) * 8 ||
            !bits.allocate(std::size_t(group_) * words)) {
            if (!automatic)
                throw std::runtime_error("packed group exceeds available CUDA resources");
            group_ = 0;
            reason_ = "insufficient-scratch";
            return;
        }
        if (automatic) reason_ = "cache-estimate";
    } else {
        // Keep both scratch populations independent of all live and checkpoint state.
        std::size_t free_bytes, total_bytes;
        check(cudaMemGetInfo(&free_bytes, &total_bytes));
        const auto budget = std::min(384 * MiB, free_bytes / 2);
        const auto per_replica = 2 * (std::size_t(shape.site_count) * sizeof(Spin)
            + sizeof(PhiloxState) + sizeof(Energy) + sizeof(FlipCount)) + row;
        const auto cap = std::min<std::size_t>(budget / per_replica, 32768);
        sample_ = std::min({shape.replicas, int(cap), std::max(2 * center, 4096)});
        if (sample_ < threads) {
            reason_ = "insufficient-trial-memory";
            return;
        }
        // Avoid partial blocks in the sample unless testing the full population.
        if (sample_ != shape.replicas) sample_ = sample_ / threads * threads;
        auto trial_shape = shape;
        trial_shape.replicas = sample_;
        trial_sweeps_ = std::min(sweeps, std::max(1, int((1LL << 27) /
                         (std::int64_t(sample_) * shape.site_count))));
        Trial reference, candidate;
        Buffer<int> mismatch;
        if (!bits.allocate(std::size_t(sample_) * words) || !reference.allocate(trial_shape)
            || !candidate.allocate(trial_shape) || !mismatch.allocate(1)) {
            reason_ = "trial-allocation-failed";
            return;
        }
        std::vector<Candidate> choices{{0}};
        for (int group : {std::max(threads, center / 2), center, center * 2, sample_}) {
            group = std::min(group, sample_);
            if (group != choices.back().group) choices.push_back({group});
        }
        Event start, stop;
        auto measure = [&](int group) {
            auto& work = group ? candidate : reference;
            work.reset(device, trial_shape);
            check(cudaEventRecord(start.value));
            check(launch(work.view(), trial_shape, trial_sweeps_, boundary, direction, group, bits.data));
            check(cudaEventRecord(stop.value));
            check(cudaEventSynchronize(stop.value));
            float ms;
            check(cudaEventElapsedTime(&ms, start.value, stop.value));
            return ms;
        };
        // Warm up and verify on disposable copies before collecting timings.
        measure(0);
        for (const auto& c : choices) if (c.group) {
            measure(c.group);
            if (!equal(reference, candidate, trial_shape, mismatch.data)) {
                reason_ = "trial-mismatch";
                return;
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (auto& c : choices) c.samples[i] = measure(c.group);
            if (i < 2) std::reverse(choices.begin(), choices.end());
        }
        float best = choices.front().median() * 0.98f;
        for (auto& c : choices) if (c.group && c.median() < best) {
            best = c.samples[1];
            group_ = c.group;
        }
        reason_ = group_ ? "timed" : "reference-within-2pct";
    }
    if (group_) {
        bits_ = bits.data;
        bits.data = nullptr;
    }
}

EquilibrationPlan::~EquilibrationPlan() {
    if (bits_) cudaFree(bits_);
}

cudaError_t EquilibrationPlan::run(DeviceEngineView device, Energy boundary) const noexcept {
    if (!device.population.spins || !device.population.energies ||
        !device.population.flip_counts || !device.philox) return cudaErrorInvalidValue;
    return launch(device, shape_, sweeps_, boundary, direction_, group_, bits_);
}
} // namespace mcpa::ising2d
