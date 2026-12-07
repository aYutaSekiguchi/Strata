#include "strata/core/dep_plan.hpp"
#include "strata/core/dep_route_trace.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <numeric>

using strata::core::DepPlan;
using Json = nlohmann::json;

void check(bool ok, const char* what) {
    if (!ok) { std::cerr << what << "\n"; std::exit(1); }
}

static Json fixture(int count) {
    Json j = {{"format", "frozen-pool-plan/v1"}, {"n_layer", 48}, {"n_expert", 512}, {"n_expert_used", 10},
              {"layers", Json::array()}};
    for (int i = 0; i < 48; ++i) {
        std::vector<int> ids(count);
        std::iota(ids.begin(), ids.end(), 0);
        j["layers"].push_back({{"il", i}, {"pool_size", count}, {"allowed_experts", ids}});
    }
    return j;
}

int main() {
    DepPlan plan;
    std::string err;
    auto good = fixture(10);
    check(plan.parse(good.dump(), err), "valid plan");
    check(plan.allows(47, 9) && !plan.allows(47, 10) && !plan.allows(-1, 9) && !plan.allows(47, 512), "membership");
    check(!plan.identity() && plan.hash.size() == 64, "restricted SHA-256");
    std::vector<DepPlan::Pair> ranking{{1, 511}, {1, 3}, {1, 3}, {0, 5}};
    plan.prioritize(ranking);
    check(ranking.size() == 481 && ranking[0] == DepPlan::Pair{1, 3} && ranking[1] == DepPlan::Pair{0, 5}
          && ranking[480] == DepPlan::Pair{1, 511}, "complete allowed-first ranking");
    std::vector<int32_t> residency(48 * 512, -1);
    for (int s = 0; s < 480; ++s) {
        const auto [l, e] = ranking[s];
        residency[l * 512 + e] = s;
    }
    DepPlan::Pair missing{};
    check(plan.missing(residency, 480, missing) == 0, "full coverage");
    check(plan.missing(residency, 479, missing) == 1 && missing == ranking[479], "out of range slot");
    check(plan.missing({}, 480, missing) == 480 && missing == DepPlan::Pair{0, 0}, "absent residency table");
    auto hash = plan.hash;
    auto reordered = good;
    std::reverse(reordered["layers"].begin(), reordered["layers"].end());
    std::reverse(reordered["layers"][0]["allowed_experts"].begin(), reordered["layers"][0]["allowed_experts"].end());
    reordered["plan_hash"] = "supplied label";
    reordered["active_top_k_max"] = 10;
    check(plan.parse(reordered.dump(), err) && hash == plan.hash, "canonical identity");
    auto modified = good;
    modified["layers"][0]["allowed_experts"][9] = 511;
    check(plan.parse(modified.dump(), err) && hash != plan.hash && plan.allows(0,511), "different membership");
    check(plan.parse(fixture(512).dump(), err) && plan.identity(), "identity plan");
    const std::string identity_hash = plan.hash;
    const auto reject = [&](const Json& j, const char* why) {
        check(!plan.parse(j.dump(), err) && plan.hash == identity_hash && plan.identity(), why);
    };
    modified = good; modified["layers"][47]["il"] = 46; reject(modified, "duplicate layer");
    modified = good; modified["layers"].erase(0); reject(modified, "missing layer");
    modified = good; modified["layers"][0]["pool_size"] = 30; reject(modified, "wrong pool size");
    modified = good; modified["layers"][0]["allowed_experts"][9] = 0; reject(modified, "duplicate expert");
    modified = good; modified["layers"][0]["allowed_experts"][9] = 18446744073709551615ull; reject(modified, "integer overflow");
    modified = good; modified["layers"][0]["allowed_experts"][9] = 3.0; reject(modified, "float ID");
    modified = good; modified["layers"][0]["allowed_experts"][9] = true; reject(modified, "boolean ID");
    modified = good; modified["layers"][0]["active_top_k_max"] = 9; reject(modified, "smaller K");
    modified = good; modified["n_expert_used"] = 8; reject(modified, "wrong model K");
    modified = good; modified["model"] = "../weights.gguf"; reject(modified, "path as model");
    modified = good; modified["topk_mode"] = "original_topk_intersection"; reject(modified, "intersection mode");
    modified = good; modified["gate_scale_mode"] = "no_renorm"; reject(modified, "wrong gate scale");
    reject(fixture(9), "too few experts");
    const std::string duplicate = "{\"n_layer\":48," + good.dump().substr(1);
    check(!plan.parse(duplicate, err) && err.find("duplicate JSON key") != std::string::npos, "duplicate JSON field");

    DepPlan a, b;
    modified = good;
    modified["layers"][1]["allowed_experts"][9] = 500;
    modified["layers"][42]["allowed_experts"][9] = 511;
    check(a.parse(good.dump(), err) && b.parse(modified.dump(), err), "switch fixtures");
    check(strata::core::dep_plan_name("a-good_01") && !strata::core::dep_plan_name("../B"), "registry IDs");
    std::vector<strata::core::DepMove> moves;
    check(strata::core::dep_switch_moves(a, b, residency, 480, moves, err) && moves.size() == 2,
          "two-layer diff");
    check(moves[0].layer == 1 && moves[0].old_id == 9 && moves[0].new_id == 500 &&
          moves[1].layer == 42 && moves[1].old_id == 9 && moves[1].new_id == 511, "retain intersections");
    check(!strata::core::dep_switch_compatible(a, plan), "identity or changed capacity cannot switch");

    auto recovery_base = fixture(12), recovery_target = recovery_base;
    for (int l = 0; l < DepPlan::layers; ++l) {
        recovery_base["layers"][l]["core_experts"] = {0, 1};
        recovery_target["layers"][l]["core_experts"] = {0, 1};
        recovery_target["layers"][l]["allowed_experts"][10] = 510;
        recovery_target["layers"][l]["allowed_experts"][11] = 511;
    }
    DepPlan rec_a, rec_b;
    check(rec_a.parse(recovery_base.dump(), err) && rec_b.parse(recovery_target.dump(), err) &&
          strata::core::dep_recovery_compatible(rec_a, rec_b), "recovery changes exactly two non-core experts per layer");
    auto invalid_recovery = recovery_target;
    invalid_recovery["layers"][47]["core_experts"] = {0, 2};
    check(rec_b.parse(invalid_recovery.dump(), err) && !strata::core::dep_recovery_compatible(rec_a, rec_b),
          "reject changed recovery core");
    invalid_recovery = recovery_target;
    invalid_recovery["layers"][42]["allowed_experts"][10] = 10;
    check(rec_b.parse(invalid_recovery.dump(), err) && !strata::core::dep_recovery_compatible(rec_a, rec_b),
          "reject unequal per-layer recovery swaps");

    using strata::core::DepSwitchResult;
    for (int fault = 0; fault < 6; ++fault) {
        bool published = false;
        int rollback = 0;
        int slots[] = {9, 9};
        auto write = [&](const strata::core::DepMove& m, bool forward, bool& dirty, std::string&) {
            const int i = m.layer == 1 ? 0 : 1;
            if (fault == 1 && forward && i == 0) return false;  // clean first source failure
            if (fault == 2 && forward && i == 1) return false;  // clean after one write
            dirty = true;
            slots[i] = forward ? m.new_id : m.old_id;
            if (!forward) ++rollback;
            if (fault == 3 && forward && i == 1) return false;  // dirty destination
            if (fault == 5 && !forward) return false;            // rollback failure
            return true;
        };
        auto publish = [&](bool forward, std::string&) {
            published = forward;
            return !(forward && (fault == 4 || fault == 5));    // partial publication
        };
        const auto result = strata::core::dep_switch_transaction(moves, write, publish, err);
        if (fault == 0)
            check(result == DepSwitchResult::committed && published && slots[0] == 500 && slots[1] == 511,
                  "transaction committed");
        else if (fault == 5)
            check(result == DepSwitchResult::poisoned, "failed rollback poisons the engine");
        else
            check(result == DepSwitchResult::refused && !published && slots[0] == 9 && slots[1] == 9 &&
                  rollback == (fault == 1 ? 0 : fault == 2 ? 1 : 2), "transaction rollback");
    }

    modified = good;
    modified["layers"][0]["core_experts"] = {9, 6};
    DepPlan core_a, core_b;
    check(core_a.parse(modified.dump(), err) && core_a.hash != a.hash, "core priority is hashed");
    modified["layers"][0]["core_experts"] = {6, 9};
    check(core_b.parse(modified.dump(), err) && core_a.hash == core_b.hash, "core priority ignores JSON order");
    modified["layers"][0]["core_experts"] = {511};
    reject(modified, "priority cannot add an expert");
    const std::vector<DepPlan::Pair> seed{{0, 1}, {0, 9}, {0, 511}};
    auto ranked = seed;
    core_a.prioritize(ranked, true);
    check(ranked.size() == 480 && ranked[0] == DepPlan::Pair{0, 9} && ranked[1] == DepPlan::Pair{0, 6},
          "only allowed experts with the core first");

    std::fill(residency.begin(), residency.end(), -1);
    for (int l = 0; l < 48; ++l) residency[l * 512 + (l == 0 ? 9 : 0)] = l;
    std::array<uint64_t, 48> blob_sizes;
    blob_sizes.fill(256);
    blob_sizes[42] = 768;
    std::vector<uint64_t> ram;
    uint64_t bytes = 0;
    check(strata::core::dep_ram_layout(core_a, residency, blob_sizes, ram, bytes) &&
          bytes == 9 * (47 * 256 + 768) && ram[9] == UINT64_MAX && ram[511] == UINT64_MAX,
          "compact RAM contains only the allowed complement with the actual layer stride");

    modified = good;
    modified["layers"][0]["core_experts"] = {1};  // two intersecting experts exchange tiers
    modified["layers"][42]["allowed_experts"][9] = 511;
    check(core_b.parse(modified.dump(), err), "tiered target plan");
    std::vector<int32_t> gpu_b, gpu_a;
    std::vector<uint64_t> ram_b, ram_a;
    check(strata::core::dep_tier_moves(core_a, core_b, residency, ram, seed, gpu_b, ram_b, moves, err) && moves.size() == 3,
          "tier migrations and RAM-only replacement planned together");
    check(gpu_b[1] == 0 && gpu_b[9] == -1 && ram_b[9] == ram[1] && ram_b[1] == UINT64_MAX &&
          ram_b[42*512+511] == ram[42*512+9] && ram_b[42*512+9] == UINT64_MAX, "tier placement matches target priority");
    const auto undo = strata::core::dep_switch_transaction(moves, [&](const auto& m, bool f, bool& dirty, std::string&) {
        dirty = true;
        return !f || m.ram_offset == UINT64_MAX;
    }, [&](bool, std::string&) { return true; }, err);
    check(undo == DepSwitchResult::refused, "dirty RAM failure rolls back a mixed transaction");
    check(strata::core::dep_tier_moves(core_b, core_a, gpu_b, ram_b, seed, gpu_a, ram_a, moves, err) &&
          gpu_a == residency && ram_a == ram, "tiered A/B/A restores original map");
    gpu_b[511] = 1;
    check(!strata::core::dep_tier_moves(core_b, core_a, gpu_b, ram_b, seed, gpu_a, ram_a, moves, err),
          "reject a resident disallowed expert");

    strata::core::DepRouteTrace trace;
    check(!trace.begin("gpu-test", 5349, 0, err), "legacy trace keeps its prompt cap");
    check(trace.begin("gpu-test", 5349, 0, err, 8183) && trace.check_window(5348, 1, 1, err),
          "long prefill trace covers the final verifier row");
    check(!trace.begin("gpu-test", 5349, 64, err, 8183) && !trace.begin("gpu-test", 8184, 0, err, 8183),
          "long trace rejects decode and overflow");
    check(trace.begin("gpu-test", 3, 64, err) && trace.check_window(0, 3, 3, err) &&
          !trace.check_window(3, 4, 2, err), "calibration refuses speculative rows");
    trace.allow_speculation();
    check(trace.check_window(3, 4, 2, err) && trace.check_window(66, 4, 1, err) &&
          !trace.check_window(66, 4, 2, err) && !trace.check_window(2, 4, 2, err) &&
          !trace.check_window(3, 1, 2, err) && !trace.check_window(3, 1, 0, err),
          "draft trace accepts only the committed prefix within the decode range");
}
