#include "strata/core/dep_select.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace strata::core {
namespace {
using Clock = std::chrono::steady_clock;

void add(DepPlan::Mask& mask, int expert) {
    mask[expert / 32] |= uint32_t{1} << (expert % 32);
}

int core_count(const DepPlan& plan, int layer) {
    int n = 0;
    for (int w = 0; w < DepPlan::words; ++w) n += std::popcount(plan.core[layer][w]);
    return n;
}
}

bool dep_select_base(const DepPlan& plan) {
    for (int l = 0; l < DepPlan::layers; ++l) {
        for (int w = 0; w < DepPlan::words; ++w)
            if (plan.core[l][w] & ~plan.masks[l][w]) return false;
        const int core = core_count(plan, l);
        const int pool = plan.counts[l];
        if (core < 1 || core >= pool || pool >= DepPlan::experts) return false;
    }
    return true;
}

bool dep_select_load_order(const std::string& path, const DepPlan& base,
                           DepSelectOrder& order, std::string& error) {
    try {
        if (!dep_select_base(base))
            throw std::runtime_error("base plan must define a valid protected core and dynamic slots");
        std::ifstream file(path, std::ios::ate);
        if (!file || file.tellg() <= 0 || file.tellg() > 1024 * 1024)
            throw std::runtime_error("expected a readable teacher order of at most 1 MiB");
        file.seekg(0);
        const auto rows = nlohmann::json::parse(file).at("order");
        if (!rows.is_array() || rows.size() != DepPlan::layers)
            throw std::runtime_error("expected 48 teacher rows");
        for (int l = 0; l < DepPlan::layers; ++l) {
            const auto& row = rows[l];
            if (!row.is_array() || row.size() != DepPlan::experts)
                throw std::runtime_error("expected 512 teacher IDs per layer");
            const int core_n = core_count(base, l);
            DepPlan::Mask seen{}, core{};
            for (int r = 0; r < DepPlan::experts; ++r) {
                const auto& item = row[r];
                if (!item.is_number_integer() || item < 0 || item >= DepPlan::experts)
                    throw std::runtime_error("invalid teacher ID");
                const int id = item.get<int>();
                if (seen[id / 32] & (uint32_t{1} << (id % 32)))
                    throw std::runtime_error("duplicate teacher ID");
                add(seen, id);
                if (r < core_n) add(core, id);
                order[l][r] = id;
            }
            if (core != base.core[l]) throw std::runtime_error("teacher order does not match the protected core");
        }
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    return true;
}

bool dep_select_trigger(int64_t reused, int64_t prompt, double threshold) {
    return prompt > 0 && double(reused) / double(prompt) < threshold;
}

int dep_select_changes(const DepPlan& from, const DepPlan& to) {
    int n = 0;
    for (int l = 0; l < DepPlan::layers; ++l)
        for (int w = 0; w < DepPlan::words; ++w)
            n += std::popcount(to.masks[l][w] & ~from.masks[l][w]);
    return n;
}

DepSelectVotes::DepSelectVotes(int tokens) : tokens_(tokens) {}

void DepSelectVotes::record(int layer, int64_t pos, int count, const float* logits) {
    if (!valid_) return;
    if (layer < 0 || layer >= DepPlan::layers || pos != next_[layer] || count <= 0 ||
        pos + count > tokens_) {
        valid_ = false;
        return;
    }
    const auto start = Clock::now();
    next_[layer] += count;
    for (int i = 0; i < count; ++i, logits += DepPlan::experts) {
        if (layer == DepPlan::layers - 1 && pos + i != tokens_ - 1) continue;
        std::array<int, DepPlan::experts> ranked;
        std::iota(ranked.begin(), ranked.end(), 0);
        if (!std::all_of(logits, logits + ranked.size(), [](float x) { return std::isfinite(x); })) {
            valid_ = false;
            return;
        }
        std::partial_sort(ranked.begin(), ranked.begin() + DepPlan::k, ranked.end(), [&](int a, int b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        });
        const double peak = logits[ranked[0]];
        double sum = 0;
        for (int j = 0; j < DepPlan::experts; ++j) sum += std::exp(double(logits[j]) - peak);
        for (int j = 0; j < DepPlan::k; ++j) {
            const int e = ranked[j];
            ++counts_[layer][e];
            mass_[layer][e] += std::exp(double(logits[e]) - peak) / sum;
        }
    }
    score_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool DepSelectVotes::rank(const DepPlan& base, const DepSelectOrder& order, DepPlan& plan) const {
    if (!valid_ || tokens_ < 1 || !dep_select_base(base) ||
        !std::all_of(next_.begin(), next_.end(), [&](int n) { return n == tokens_; })) return false;
    plan = base;
    plan.masks = base.core;
    for (int l = 0; l < DepPlan::layers; ++l) {
        const int core_n = core_count(base, l);
        const int pool_n = base.counts[l];
        auto ids = order[l];
        const double rows = l == DepPlan::layers - 1 ? 1 : tokens_;
        std::array<double, DepPlan::experts> score{};
        for (int e = 0; e < DepPlan::experts; ++e)
            score[e] = counts_[l][e] + double(float(mass_[l][e])) / (rows + 1);
        // Stable at zero: the input is the per-layer teacher order.
        std::stable_sort(ids.begin() + core_n, ids.end(), [&](int a, int b) {
            if (score[a] != score[b]) return score[a] > score[b];
            return score[a] > 0 && a < b;
        });
        for (int r = core_n; r < pool_n; ++r) add(plan.masks[l], ids[r]);
    }
    plan.update_hash();
    return true;
}

} // namespace strata::core
