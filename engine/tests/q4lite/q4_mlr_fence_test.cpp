#include "../../src/q4lite/q4_mlr_fence.hpp"

#include <atomic>
#include <iostream>
#include <string>
#include <vector>

using strata::q4lite::serve_detail::handle_mlr_fence;

int main() {
    std::atomic<bool> stop{true};
    std::vector<std::string> frames;
    auto emit = [&](const std::string& frame) { frames.push_back(frame); };
    const std::string nonce = "0123456789abcdef0123456789abcdef";
    if (handle_mlr_fence("GEN 8 1,2,3", stop, emit) || !stop.load() || !frames.empty())
        return 1;
    for (const auto& invalid : std::vector<std::string>{"MLR_FENCE", "MLR_FENCE x",
            "MLR_FENCE " + nonce + " ", "MLR_FENCE ABCDEF0123456789abcdef0123456789"})
        if (!handle_mlr_fence(invalid, stop, emit) || !stop.load() || frames.back() != "ERR mlr fence nonce")
            return 2;
    if (!handle_mlr_fence("MLR_FENCE " + nonce, stop, emit) || stop.load()
            || frames.back() != "MLR_FENCED " + nonce)
        return 3;
    stop.store(true);
    const std::string second(32, 'f');
    if (!handle_mlr_fence("MLR_FENCE " + second, stop, emit) || stop.load()
            || frames.back() != "MLR_FENCED " + second || frames.size() != 6)
        return 4;
    // The unified loop owns a separate prompt cancellation flag.
    std::atomic<bool> prompt_stop{true};
    stop.store(true);
    if (!handle_mlr_fence("MLR_FENCE invalid", stop, emit, &prompt_stop)
            || !stop.load() || !prompt_stop.load() || frames.back() != "ERR mlr fence nonce")
        return 5;
    if (!handle_mlr_fence("MLR_FENCE " + nonce, stop, emit, &prompt_stop)
            || stop.load() || prompt_stop.load() || frames.back() != "MLR_FENCED " + nonce)
        return 6;
    std::cout << "Q4-Lite MLR fence contract: PASS\n";
    return 0;
}
