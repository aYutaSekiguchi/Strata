#include "strata/core/dep_select.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace strata::core;

namespace {
bool check(bool ok, const char* label) {
    if (!ok) std::fprintf(stderr, "FAIL %s\n", label);
    return ok;
}
}

int main() {
    bool ok = true;
    auto expect = [&](bool yes, const char* label) { ok &= check(yes, label); };
    DepPlan base;
    DepSelectOrder order;
    for (int l = 0; l < DepPlan::layers; ++l) {
        base.counts[l] = 192;
        for (int e = 0; e < 192; ++e) {
            base.masks[l][e / 32] |= 1u << (e % 32);
            if (e < 96) base.core[l][e / 32] |= 1u << (e % 32);
        }
        for (int r = 0; r < DepPlan::experts; ++r)
            order[l][r] = r < 96 ? r : DepPlan::experts + 95 - r;
    }
    base.update_hash();
    expect(dep_select_base(base), "protected 192/96 base");
    expect(dep_select_trigger(0, 1, .5) && dep_select_trigger(49, 100, .5) &&
           !dep_select_trigger(50, 100, .5) && !dep_select_trigger(51, 100, .5), "strict threshold");
    std::array<float, 2 * DepPlan::experts> logits{};
    logits[120] = 15;
    logits[DepPlan::experts + 121] = 15;
    DepSelectVotes votes(2);
    for (int l = 0; l < DepPlan::layers; ++l) votes.record(l, 0, 2, logits.data());
    DepPlan result;
    expect(votes.rank(base, order, result), "complete votes");
    expect(result.allows(0, 120) && result.allows(0, 121) &&
           !result.allows(47, 120) && result.allows(47, 121), "last layer only uses last prompt row");
    expect(result.allows(0, 511) && dep_select_base(result) && result.hash != base.hash,
           "zero scores fall back to teacher order");
    expect(dep_select_changes(base, result) == 48 * 96 - 95 &&
           dep_select_changes(result, result) == 0, "changed count");
    DepSelectVotes missing(2);
    missing.record(0, 0, 2, logits.data());
    expect(!missing.rank(base, order, result), "missing layer");
    DepSelectVotes repeat(1);
    for (int l = 0; l < DepPlan::layers; ++l) repeat.record(l, 0, 1, logits.data());
    repeat.record(0, 0, 1, logits.data());
    expect(!repeat.rank(base, order, result), "duplicate row");
    DepSelectVotes bad(1);
    logits[0] = std::numeric_limits<float>::quiet_NaN();
    for (int l = 0; l < DepPlan::layers; ++l) bad.record(l, 0, 1, logits.data());
    expect(!bad.rank(base, order, result), "non-finite row");

    // Generalized 50% plan (pool 256 / core 128)
    DepPlan base256;
    DepSelectOrder order256;
    for (int l = 0; l < DepPlan::layers; ++l) {
        base256.counts[l] = 256;
        for (int e = 0; e < 256; ++e) {
            base256.masks[l][e / 32] |= 1u << (e % 32);
            if (e < 128) base256.core[l][e / 32] |= 1u << (e % 32);
        }
        for (int r = 0; r < DepPlan::experts; ++r)
            order256[l][r] = r < 128 ? r : DepPlan::experts + 127 - r;
    }
    base256.update_hash();
    expect(dep_select_base(base256), "protected 256/128 base");
    std::array<float, 2 * DepPlan::experts> logits256{};
    logits256[200] = 15;
    logits256[DepPlan::experts + 201] = 15;
    DepSelectVotes votes256(2);
    for (int l = 0; l < DepPlan::layers; ++l) votes256.record(l, 0, 2, logits256.data());
    DepPlan result256;
    expect(votes256.rank(base256, order256, result256), "256/128 complete votes");
    expect(result256.allows(0, 200) && result256.allows(0, 201) &&
           !result256.allows(47, 200) && result256.allows(47, 201) &&
           result256.allows(0, 511) && dep_select_base(result256) &&
           result256.counts[0] == 256 && result256.hash != base256.hash, "256/128 selection");
    // Reject invalid core == pool (zero dynamic slots)
    DepPlan static_only = base256;
    static_only.core = static_only.masks;
    expect(!dep_select_base(static_only), "reject zero dynamic slots");
    return ok ? 0 : 1;
}
