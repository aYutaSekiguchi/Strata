#pragma once

#include "strata/core/dep_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

namespace strata::core {

// Request-local raw router receipt for cold recovery replay. The interval
// excludes the last prompt token, which the ordinary verifier handles.
class DepReplayRoutes {
public:
    DepReplayRoutes() = default;
    ~DepReplayRoutes() { if (file_) std::fclose(file_); }
    DepReplayRoutes(const DepReplayRoutes&) = delete;
    DepReplayRoutes& operator=(const DepReplayRoutes&) = delete;

    bool open(const char* path, int first, int end) {
        if (first < 0 || end <= first) return false;
        first_ = first;
        end_ = end;
        next_.fill(first);
        file_ = std::fopen(path, "wbx");
        const uint32_t header[] = {0x52504544u, 1, DepPlan::layers, DepPlan::experts,
                                   (uint32_t) first, (uint32_t) end};
        return file_ && std::fwrite(header, sizeof(header), 1, file_) == 1;
    }

    std::pair<int, int> range(int64_t pos, int count) const {
        const int64_t begin = std::max<int64_t>(pos, first_), end = std::min<int64_t>(pos + count, end_);
        if (begin >= end) return {0, 0};
        return {(int) (begin - pos), (int) (end - begin)};
    }

    bool write(int layer, int64_t begin, int count, const float* logits) {
        if (!file_ || layer < 0 || layer >= DepPlan::layers || count <= 0 ||
            begin != next_[layer] || begin + count > end_) return false;
        for (int i = 0; i < count; ++i) {
            const uint32_t tag[] = {(uint32_t) layer, (uint32_t) (begin + i)};
            if (std::fwrite(tag, sizeof(tag), 1, file_) != 1 ||
                std::fwrite(logits + size_t(i) * DepPlan::experts, sizeof(float), DepPlan::experts, file_) != DepPlan::experts)
                return false;
        }
        next_[layer] += count;
        return true;
    }

    bool finish() const {
        return file_ && std::all_of(next_.begin(), next_.end(), [&](int n) { return n == end_; }) &&
               std::fflush(file_) == 0;
    }

private:
    std::FILE* file_ = nullptr;
    int first_ = 0, end_ = 0;
    std::array<int, DepPlan::layers> next_{};
};

inline DepReplayRoutes* dep_replay_routes = nullptr;

} // namespace strata::core
