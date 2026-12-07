#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

struct DepPlan {
    static constexpr int layers = 48;
    static constexpr int experts = 512;
    static constexpr int k = 10;
    static constexpr int words = experts / 32;
    using Mask = std::array<uint32_t, words>;
    using Pair = std::pair<int32_t, int32_t>;

    std::array<Mask, layers> masks{};
    std::array<Mask, layers> core{};
    std::array<int, layers> counts{};
    std::string hash;       // SHA-256 of the canonical membership bits and policy version
    std::string model;      // optional split GGUF filename asserted by the plan

    bool allows(int layer, int id) const {
        return layer >= 0 && layer < layers && id >= 0 && id < experts &&
               (masks[layer][id / 32] & (uint32_t{1} << (id % 32)));
    }
    bool identity() const;
    int allowed_count() const;
    void prioritize(std::vector<Pair>& profile, bool allowed_only = false) const;
    int missing(std::span<const int32_t> residency, int64_t slots, Pair& first) const;
    bool parse(std::string_view input, std::string& error);
    bool load(const std::string& path, std::string& error);
    void update_hash();
    std::string json() const;   // frozen-pool-plan/v1, the same format parse() reads
};

struct DepMove {
    int layer, old_id, new_id, slot;
    uint64_t ram_offset = UINT64_MAX;
};

// A slot stays in its layer and tier. These maps describe payloads, not allocations.
bool dep_ram_layout(const DepPlan& plan, std::span<const int32_t> gpu, std::span<const uint64_t> sizes,
                    std::vector<uint64_t>& ram, uint64_t& bytes);
bool dep_tier_moves(const DepPlan& from, const DepPlan& to, std::span<const int32_t> gpu,
                    std::span<const uint64_t> ram, const std::vector<DepPlan::Pair>& profile,
                    std::vector<int32_t>& next_gpu, std::vector<uint64_t>& next_ram,
                    std::vector<DepMove>& moves, std::string& error);

bool dep_plan_name(std::string_view name);
bool dep_switch_compatible(const DepPlan& from, const DepPlan& to);
bool dep_recovery_compatible(const DepPlan& from, const DepPlan& to);
bool dep_switch_moves(const DepPlan& from, const DepPlan& to, std::span<const int32_t> residency,
                      int slots, std::vector<DepMove>& moves, std::string& error);

enum class DepSwitchResult { committed, refused, poisoned };
using DepWrite = std::function<bool(const DepMove&, bool forward, bool& dirty, std::string&)>;
using DepPublish = std::function<bool(bool forward, std::string&)>;
DepSwitchResult dep_switch_transaction(std::span<const DepMove> moves, const DepWrite& write,
                                       const DepPublish& publish, std::string& error);

// Installed on the engine thread before recording any graphs. GPU graph
// launches hold the captured device address until the graph is retired.
inline const DepPlan* dep_plan = nullptr;
inline const uint32_t* dep_plan_device = nullptr;
inline bool dep_strict_residency = false;
inline bool dep_ram_residency = false;

inline const uint32_t* dep_layer_mask(int64_t layer) {
    return dep_plan && dep_plan->counts[(size_t) layer] != DepPlan::experts
        ? dep_plan_device + layer * DepPlan::words : nullptr;
}

} // namespace strata::core
