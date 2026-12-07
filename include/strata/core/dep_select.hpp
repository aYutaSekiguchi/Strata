#pragma once

#include "strata/core/dep_plan.hpp"

namespace strata::core {

constexpr int dep_select_core = 96;
constexpr int dep_select_pool = 192;
constexpr int dep_select_max_window = 4096;
using DepSelectOrder = std::array<std::array<int, DepPlan::experts>, DepPlan::layers>;

bool dep_select_load_order(const std::string& path, const DepPlan& base,
                           DepSelectOrder& order, std::string& error);
bool dep_select_base(const DepPlan& plan);
bool dep_select_trigger(int64_t reused, int64_t prompt, double threshold);
int dep_select_changes(const DepPlan& from, const DepPlan& to);

class DepSelectVotes {
public:
    explicit DepSelectVotes(int tokens);
    // Rows arrive in increasing token order independently for each layer.
    void record(int layer, int64_t pos, int count, const float* logits);
    bool rank(const DepPlan& base, const DepSelectOrder& order, DepPlan& plan) const;
    double score_ms = 0;

private:
    int tokens_;
    bool valid_ = true;
    std::array<int, DepPlan::layers> next_{};
    std::array<std::array<unsigned, DepPlan::experts>, DepPlan::layers> counts_{};
    std::array<std::array<double, DepPlan::experts>, DepPlan::layers> mass_{};
};

// Serial engine only. Capture a separate verifier graph while this is set.
inline DepSelectVotes* dep_select_votes = nullptr;
inline bool dep_select_available = false;

} // namespace strata::core
