#include "strata/core/dep_plan.hpp"
#include "nlohmann/json.hpp"

extern "C" {
#include "sha256/sha256.h"
}

#include <algorithm>
#include <fstream>
#include <bit>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace strata::core {
namespace {

using Json = nlohmann::json;
constexpr size_t max_plan_bytes = 1u << 20;

int integer(const Json& v, int min, int max, const char* field) {
    if (!v.is_number_integer() ||
        (v.is_number_unsigned() && v.get<uint64_t>() > (uint64_t) max) ||
        v.get<int64_t>() < min || v.get<int64_t>() > max)
        throw std::runtime_error(std::string("invalid integer for ") + field);
    return v.get<int>();
}

void expect_keys(const Json& item, std::initializer_list<std::string_view> fields) {
    if (!item.is_object()) throw std::runtime_error("expected an object");
    for (auto it = item.begin(); it != item.end(); ++it)
        if (std::find(fields.begin(), fields.end(), it.key()) == fields.end())
            throw std::runtime_error("unsupported field " + it.key());
}

void fixed_k(const Json& object) {
    if (object.contains("active_top_k_max")) {
        const int k = integer(object.at("active_top_k_max"), -1, DepPlan::k, "active_top_k_max");
        if (k != -1 && k != DepPlan::k) throw std::runtime_error("only original top-10 is supported");
    }
}

std::string hash_masks(const DepPlan& plan) {
    sha256_t state;
    sha256_init(&state);
    constexpr unsigned char domain[] = "strata-dep-48x512-k10-fixed-renorm-v1";
    sha256_update(&state, domain, sizeof(domain) - 1);
    auto add = [&](const auto& masks) { for (const auto& layer : masks) {
        for (uint32_t word : layer) {
            const unsigned char bytes[] = {
                (unsigned char) word, (unsigned char) (word >> 8),
                (unsigned char) (word >> 16), (unsigned char) (word >> 24),
            };
            sha256_update(&state, bytes, sizeof(bytes));
        }
    } };
    add(plan.masks);
    if (std::any_of(plan.core.begin(), plan.core.end(), [](const auto& layer) {
            return std::any_of(layer.begin(), layer.end(), [](uint32_t word) { return word != 0; });
        })) {
        constexpr unsigned char order[] = "-core-priority";
        sha256_update(&state, order, sizeof(order) - 1);
        add(plan.core);
    }
    unsigned char digest[32];
    sha256_final(&state, digest);
    std::string hex;
    constexpr char digits[] = "0123456789abcdef";
    for (unsigned char b : digest) { hex += digits[b >> 4]; hex += digits[b & 15]; }
    return hex;
}

} // namespace

void DepPlan::update_hash() { hash = hash_masks(*this); }

bool DepPlan::identity() const {
    return std::all_of(counts.begin(), counts.end(), [](int c) { return c == experts; });
}

int DepPlan::allowed_count() const {
    return std::accumulate(counts.begin(), counts.end(), 0);
}

void DepPlan::prioritize(std::vector<Pair>& profile, bool allowed_only) const {
    std::vector<Pair> ranked;
    ranked.reserve(layers * experts);
    std::array<std::array<bool, experts>, layers> listed{};
    if (allowed_only) {
        auto is_core = [&](int l, int e) { return (core[l][e / 32] >> (e % 32)) & 1u; };
        for (bool first : {true, false}) {
            auto append = [&](int l, int e) {
                if (allows(l, e) && !listed[l][e] && bool(is_core(l, e)) == first) {
                    ranked.emplace_back(l, e);
                    listed[l][e] = true;
                }
            };
            for (const auto& [l, e] : profile) append(l, e);
            for (int l = 0; l < layers; ++l)
                for (int e = 0; e < experts; ++e) append(l, e);
        }
        profile.swap(ranked);
        return;
    }
    for (const auto& pair : profile) {
        const auto [layer, expert] = pair;
        if (allows(layer, expert) && !listed[layer][expert]) {
            ranked.push_back(pair);
            listed[layer][expert] = true;
        }
    }
    for (int layer = 0; layer < layers; ++layer) {
        for (int expert = 0; expert < experts; ++expert) {
            if (allows(layer, expert) && !listed[layer][expert]) ranked.emplace_back(layer, expert);
        }
    }
    for (const auto& [layer, expert] : profile) {
        if (layer >= 0 && layer < layers && expert >= 0 && expert < experts &&
            !allows(layer, expert) && !listed[layer][expert]) {
            ranked.emplace_back(layer, expert);
            listed[layer][expert] = true;
        }
    }
    profile.swap(ranked);
}

int DepPlan::missing(std::span<const int32_t> residency, int64_t slots, Pair& first) const {
    int count = 0;
    const bool has_map = residency.size() == layers * experts;
    for (int layer = 0; layer < layers; ++layer) {
        for (int expert = 0; expert < experts; ++expert) {
            if (!allows(layer, expert)) continue;
            const int slot = has_map ? residency[layer * experts + expert] : -1;
            if (slot < 0 || slot >= slots) {
                if (count++ == 0) first = {layer, expert};
            }
        }
    }
    return count;
}

bool dep_plan_name(std::string_view name) {
    return !name.empty() && name.size() <= 48 &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == name.npos;
}

bool dep_switch_compatible(const DepPlan& from, const DepPlan& to) {
    return from.counts == to.counts &&
           std::all_of(from.counts.begin(), from.counts.end(), [](int n) {
               return n >= DepPlan::k && n < DepPlan::experts;
           });
}

bool dep_recovery_compatible(const DepPlan& from, const DepPlan& to) {
    if (!dep_switch_compatible(from, to) || from.core != to.core || from.model != to.model) return false;
    for (int l = 0; l < DepPlan::layers; ++l) {
        int removed = 0, protected_count = 0;
        for (int w = 0; w < DepPlan::words; ++w) {
            if (from.core[l][w] & ~to.masks[l][w]) return false;
            removed += std::popcount(from.masks[l][w] & ~to.masks[l][w]);
            protected_count += std::popcount(from.core[l][w]);
        }
        if (removed < 1 || removed > 8 || protected_count == 0) return false;   // a bounded swap keeps the layer's tier load
    }
    return true;
}

bool dep_switch_moves(const DepPlan& from, const DepPlan& to, std::span<const int32_t> residency,
                      int slots, std::vector<DepMove>& moves, std::string& error) {
    constexpr int L = DepPlan::layers, E = DepPlan::experts;
    moves.clear();
    if (!dep_switch_compatible(from, to) || residency.size() != L * E || slots <= 0 || slots > L * E) {
        error = "incompatible switch geometry or slot map";
        return false;
    }
    std::vector<bool> seen(slots, false);
    for (int slot : residency) {
        if (slot == -1) continue;
        if (slot < 0 || slot >= slots || seen[slot]) {
            error = "invalid resident slot ownership";
            return false;
        }
        seen[slot] = true;
    }
    DepPlan::Pair missing{};
    if (from.missing(residency, slots, missing)) { error = "current plan is not resident"; return false; }
    for (int l = 0; l < L; ++l) {
        std::array<int, E> victims{};
        int count = 0, used = 0;
        for (int e = 0; e < E; ++e)
            if (from.allows(l, e) && !to.allows(l, e)) victims[count++] = e;
        for (int e = 0; e < E; ++e) {
            if (!to.allows(l, e) || residency[l * E + e] >= 0) continue;
            if (used == count) { error = "no same-layer slot available for switch"; return false; }
            const int old = victims[used++];
            moves.push_back({l, old, e, residency[l * E + old]});
        }
    }
    return true;
}

bool dep_ram_layout(const DepPlan& plan, std::span<const int32_t> gpu, std::span<const uint64_t> sizes,
                    std::vector<uint64_t>& ram, uint64_t& bytes) {
    constexpr int L = DepPlan::layers, E = DepPlan::experts;
    if (gpu.size() != L * E || sizes.size() != L) return false;
    ram.assign(L * E, UINT64_MAX);
    bytes = 0;
    for (int l = 0; l < L; ++l) {
        for (int e = 0; e < E; ++e) {
            const int i = l * E + e;
            if (gpu[i] >= 0 && !plan.allows(l, e)) return false;
            if (gpu[i] >= 0 || !plan.allows(l, e)) continue;
            if (sizes[l] == 0 || sizes[l] >= UINT64_MAX - bytes) return false;
            ram[i] = bytes;
            bytes += sizes[l];
        }
    }
    return true;
}

bool dep_tier_moves(const DepPlan& from, const DepPlan& to, std::span<const int32_t> gpu,
                    std::span<const uint64_t> ram, const std::vector<DepPlan::Pair>& profile,
                    std::vector<int32_t>& next_gpu, std::vector<uint64_t>& next_ram,
                    std::vector<DepMove>& moves, std::string& error) {
    constexpr int L = DepPlan::layers, E = DepPlan::experts;
    if (!dep_switch_compatible(from, to) || gpu.size() != L * E || ram.size() != L * E) {
        error = "invalid DEP tier geometry";
        return false;
    }
    std::array<int, L> quota{};
    std::unordered_set<int32_t> seen_gpu;
    std::unordered_set<uint64_t> seen_ram;
    for (int i = 0; i < L * E; ++i) {
        const bool g = gpu[i] >= 0, r = ram[i] != UINT64_MAX;
        if (g + r != int(from.allows(i / E, i % E)) ||
            (g && !seen_gpu.insert(gpu[i]).second) || (r && !seen_ram.insert(ram[i]).second)) {
            error = "invalid DEP tier ownership";
            return false;
        }
        quota[i / E] += g;
    }
    auto ranked = profile;
    to.prioritize(ranked, true);
    std::array<std::array<bool, E>, L> want_gpu{};
    for (const auto& [l, e] : ranked)
        if (quota[l]-- > 0) want_gpu[l][e] = true;
    next_gpu.assign(gpu.begin(), gpu.end());
    next_ram.assign(ram.begin(), ram.end());
    moves.clear();
    for (int l = 0; l < L; ++l) {
        const int base = l * E;
        for (bool device : {true, false}) {
            std::vector<int> victims, added;
            for (int e = 0; e < E; ++e) {
                const int i = base + e;
                const bool was = device ? gpu[i] >= 0 : ram[i] != UINT64_MAX;
                const bool want = to.allows(l,e) && want_gpu[l][e] == device;
                if (was && !want) victims.push_back(e);
                if (want && !was) added.push_back(e);
            }
            if (victims.size() != added.size()) { error = "DEP tier capacity changed"; return false; }
            for (size_t i = 0; i < added.size(); ++i) {
                const int old = victims[i], next = added[i];
                if (device) {
                    moves.push_back({l, old, next, gpu[base + old]});
                    next_gpu[base + next] = gpu[base + old];
                    next_gpu[base + old] = -1;
                } else {
                    moves.push_back({l, old, next, -1, ram[base + old]});
                    next_ram[base + next] = ram[base + old];
                    next_ram[base + old] = UINT64_MAX;
                }
            }
        }
    }
    return true;
}

DepSwitchResult dep_switch_transaction(std::span<const DepMove> moves, const DepWrite& write,
                                       const DepPublish& publish, std::string& error) {
    size_t dirty_count = 0;
    bool publishing = false;
    bool ok = true;
    try {
        for (size_t i = 0; i < moves.size(); ++i) {
            bool dirty = false;
            try {
                ok = write(moves[i], true, dirty, error);
            } catch (...) {
                if (dirty) dirty_count = i + 1;
                throw;
            }
            if (dirty) dirty_count = i + 1;
            if (!ok) break;
        }
        if (ok) {
            publishing = true;
            if (publish(true, error)) return DepSwitchResult::committed;
        }
    } catch (const std::exception& e) {
        try { error = e.what(); } catch (...) {}
    } catch (...) {}

    try {
        std::string rollback;
        while (dirty_count) {
            bool changed = false;
            if (!write(moves[--dirty_count], false, changed, rollback)) return DepSwitchResult::poisoned;
        }
        if (publishing && !publish(false, rollback)) return DepSwitchResult::poisoned;
    } catch (...) { return DepSwitchResult::poisoned; }
    return DepSwitchResult::refused;
}

bool DepPlan::parse(std::string_view input, std::string& error) {
    if (input.size() > max_plan_bytes) { error = "DEP plan exceeds 1 MiB"; return false; }
    try {
        std::vector<std::unordered_set<std::string>> keys;
        auto callback = [&](int depth, Json::parse_event_t event, Json& node) {
            if (depth > 8) throw std::runtime_error("plan nesting is too deep");
            if (event == Json::parse_event_t::object_start) keys.emplace_back();
            if (event == Json::parse_event_t::key && !keys.back().insert(node.get<std::string>()).second)
                throw std::runtime_error("duplicate JSON key " + node.get<std::string>());
            if (event == Json::parse_event_t::object_end) keys.pop_back();
            return true;
        };
        const auto doc = Json::parse(input, callback);
        expect_keys(doc, {"format", "n_layer", "n_expert", "n_expert_used", "layers", "plan_hash", "model",
                          "topk_mode", "gate_scale_mode", "active_top_k_max"});
        if (doc.value("format", std::string("frozen-pool-plan/v1")) != "frozen-pool-plan/v1")
            throw std::runtime_error("expected frozen-pool-plan/v1");
        integer(doc.at("n_layer"), layers, layers, "n_layer");
        integer(doc.at("n_expert"), experts, experts, "n_expert");
        integer(doc.at("n_expert_used"), k, k, "n_expert_used");
        if (doc.value("topk_mode", std::string("masked_fixed_k")) != "masked_fixed_k" ||
            doc.value("gate_scale_mode", std::string("renorm")) != "renorm")
            throw std::runtime_error("only masked_fixed_k with renorm is supported");
        fixed_k(doc);
        if (doc.contains("plan_hash") && !doc.at("plan_hash").is_string())
            throw std::runtime_error("plan_hash label must be a string");

        DepPlan parsed;
        if (doc.contains("model")) {
            parsed.model = doc.at("model").get<std::string>();
            if (parsed.model.empty() || parsed.model.find_first_of("/\\") != std::string::npos)
                throw std::runtime_error("model must name the first GGUF shard, without a path");
        }
        const auto& rows = doc.at("layers");
        if (!rows.is_array() || rows.size() != layers) throw std::runtime_error("expected all 48 layer rows");
        for (const auto& row : rows) {
            expect_keys(row, {"il", "allowed_experts", "pool_size", "active_top_k_max", "core_experts"});
            fixed_k(row);
            const int il = integer(row.at("il"), 0, layers - 1, "il");
            if (parsed.counts[il]) throw std::runtime_error("duplicate layer " + std::to_string(il));
            const auto& ids = row.at("allowed_experts");
            if (!ids.is_array() || ids.size() < k || ids.size() > experts)
                throw std::runtime_error("layer " + std::to_string(il) + " needs 10..512 allowed experts");
            if (row.contains("pool_size"))
                integer(row.at("pool_size"), (int) ids.size(), (int) ids.size(), "pool_size");
            for (const auto& v : ids) {
                const int id = integer(v, 0, experts - 1, "original expert ID");
                if (parsed.allows(il, id)) throw std::runtime_error("duplicate expert in layer " + std::to_string(il));
                parsed.masks[il][id / 32] |= uint32_t{1} << (id % 32);
            }
            parsed.counts[il] = (int) ids.size();
            if (row.contains("core_experts")) {
                const auto& core_ids = row.at("core_experts");
                if (!core_ids.is_array() || core_ids.size() > ids.size()) throw std::runtime_error("invalid core experts");
                for (const auto& v : core_ids) {
                    const auto id = integer(v, 0, experts - 1, "core expert ID");
                    auto& word = parsed.core[il][id / 32];
                    const uint32_t bit = uint32_t{1} << (id % 32);
                    if (!parsed.allows(il, id) || (word & bit)) throw std::runtime_error("core experts must be a unique allowed subset");
                    word |= bit;
                }
            }
        }
        parsed.hash = hash_masks(parsed);
        *this = std::move(parsed);
        return true;
    } catch (const std::exception& e) {
        error = std::string("DEP plan: ") + e.what();
        return false;
    }
}

bool DepPlan::load(const std::string& path, std::string& error) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { error = "cannot open DEP plan " + path; return false; }
    std::string input(max_plan_bytes + 1, '\0');
    file.read(input.data(), (std::streamsize) input.size());
    if (file.bad()) { error = "cannot read DEP plan " + path; return false; }
    input.resize((size_t) file.gcount());
    return parse(input, error);
}

std::string DepPlan::json() const {
    auto list = [](const std::vector<int>& ids) {
        std::string out;
        for (int id : ids) out += (out.empty() ? "" : ",") + std::to_string(id);
        return out;
    };
    std::string out = "{\"format\":\"frozen-pool-plan/v1\",\"n_layer\":48,\"n_expert\":512,\"n_expert_used\":10,"
                      "\"topk_mode\":\"masked_fixed_k\",\"gate_scale_mode\":\"renorm\",\"active_top_k_max\":10,"
                      "\"plan_hash\":\"" + hash + "\"";
    if (!model.empty()) out += ",\"model\":\"" + model + "\"";
    out += ",\"layers\":[";
    for (int il = 0; il < layers; ++il) {
        std::vector<int> allowed, protected_ids;
        for (int e = 0; e < experts; ++e) {
            if (allows(il, e)) allowed.push_back(e);
            if (core[il][e / 32] & (uint32_t{1} << (e % 32))) protected_ids.push_back(e);
        }
        out += std::string(il ? "," : "") + "{\"il\":" + std::to_string(il) + ",\"allowed_experts\":[" + list(allowed) +
               "],\"pool_size\":" + std::to_string(allowed.size()) + ",\"active_top_k_max\":10,\"core_experts\":[" +
               list(protected_ids) + "]}";
    }
    return out + "]}";
}

} // namespace strata::core
