#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

// Calibration-only, single request at a time. All writes are on the engine
// caller thread. Device graph captures store intermediate values, never FILEs.
class DepRouteTrace {
public:
    static constexpr int layers = 48;
    static constexpr int experts = 512;
    static constexpr int k = 10;
    static constexpr int route_bytes = (experts + 2 * k) * 4;
    static constexpr int default_prompt_limit = 3600;
    static constexpr int max_prompt_limit = 8192 - 9; // GEN 1 and the server's eight-cell guard.

    ~DepRouteTrace() { if (file_) std::fclose(file_); }
    DepRouteTrace() = default;
    DepRouteTrace(const DepRouteTrace&) = delete;
    DepRouteTrace& operator=(const DepRouteTrace&) = delete;
    void allow_speculation() { speculative_ = true; }

    bool open(const std::string& path, std::string& err) {
        const uint32_t header[] = {0x43525453u, 1, layers, experts, k}; // STRC, little endian
        file_ = std::fopen(path.c_str(), "wbx");
        if (!file_ || std::fwrite(header, sizeof(header), 1, file_) != 1) {
            err = "cannot create DEP route trace (a fresh path is required)";
            return false;
        }
        return true;
    }

    bool begin(const std::string& id, int64_t prompt, int64_t decode, std::string& err,
               int prompt_limit = default_prompt_limit) {
        if (id.empty() || id.size() >= id_.size() ||
            id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_") != std::string::npos ||
            prompt <= 0 || prompt > prompt_limit || prompt_limit > max_prompt_limit ||
            (decode != 0 && decode != 64) || (prompt_limit > default_prompt_limit && decode != 0)) {
            err = "invalid DEP request ID or dimensions";
            return false;
        }
        id_.fill('\0');
        id.copy(id_.data(), id.size());
        prompt_ = (int) prompt;
        end_ = (int) (prompt + decode);
        next_pos_.fill(0);
        return true;
    }

    bool rows(int layer, int64_t position, int count, const float* logits, const int32_t* ids,
              const float* gates, const float* parts, int width, std::string& err,
              const float* weighted_norms = nullptr) {
        if (layer < 0 || layer >= layers || position != next_pos_[layer] || count <= 0 ||
            position + count > end_ || (parts && width <= 0)) {
            err = "DEP row coverage mismatch (duplicate, skipped, or rejected row)";
            return false;
        }
        for (int row = 0; row < count; ++row) {
            const uint32_t tag[] = {(uint32_t) (position + row), (uint32_t) layer,
                                    (uint32_t) ((position + row >= prompt_ ? 1 : 0) | 2 | ((parts || weighted_norms) ? 4 : 0))};
            std::array<float, k> norm{};
            if (weighted_norms) {
                for (int i = 0; i < k; ++i) norm[i] = weighted_norms[(size_t) row * k + i];
            } else if (parts) {
                for (int i = 0; i < k; ++i) {
                    double sum = 0.0;
                    const float* p = parts + ((size_t) row * k + i) * width;
                    for (int j = 0; j < width; ++j) sum += (double) p[j] * p[j];
                    norm[i] = (float) (gates[(size_t) row * k + i] * std::sqrt(sum));
                }
            }
            if (std::fwrite(id_.data(), 1, id_.size(), file_) != id_.size() ||
                std::fwrite(tag, sizeof(tag), 1, file_) != 1 ||
                std::fwrite(logits + (size_t) row * experts, 4, experts, file_) != experts ||
                std::fwrite(ids + (size_t) row * k, 4, k, file_) != k ||
                std::fwrite(gates + (size_t) row * k, 4, k, file_) != k ||
                std::fwrite(norm.data(), 4, k, file_) != k) {
                err = "failed to write DEP route trace";
                return false;
            }
        }
        next_pos_[layer] += count;
        return true;
    }

    bool check_window(int64_t position, int proposed, int kept, std::string& err) const {
        if (position >= 0 && kept > 0 && kept <= proposed && position <= end_ - kept &&
            ((position + kept <= prompt_ && proposed == kept) ||
             (position >= prompt_ && (speculative_ || proposed == 1)))) return true;
        err = "DEP trace window does not match the accepted row range";
        return false;
    }

    bool finish(std::string& err) const {
        for (int p : next_pos_) {
            if (p != end_) { err = "DEP request ended with missing route rows"; return false; }
        }
        if (std::fflush(file_) != 0) { err = "failed to flush DEP route trace"; return false; }
        return true;
    }

private:
    std::FILE* file_ = nullptr;
    std::array<char, 16> id_{};
    std::array<int, layers> next_pos_{};
    int prompt_ = 0, end_ = 0;
    bool speculative_ = false;
};

inline DepRouteTrace* dep_route_trace = nullptr;

} // namespace strata::core
