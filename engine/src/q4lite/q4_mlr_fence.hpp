// Opt-in request boundary for the single-threaded Q4-Lite command loop.
// Invoke only from that loop, never from the stdin reader thread.
#pragma once

#include <atomic>
#include <string>

namespace strata::q4lite::serve_detail {

template<class Emit>
inline bool handle_mlr_fence(const std::string& line, std::atomic<bool>& stop, Emit emit,
                             std::atomic<bool>* prompt_stop = nullptr) {
    constexpr char prefix[] = "MLR_FENCE ";
    if (line != "MLR_FENCE" && line.compare(0, sizeof(prefix) - 1, prefix) != 0)
        return false;
    const std::string nonce = line.size() >= sizeof(prefix) - 1
        ? line.substr(sizeof(prefix) - 1) : std::string{};
    if (nonce.size() != 32 || nonce.find_first_not_of("0123456789abcdef") != std::string::npos) {
        emit(std::string("ERR mlr fence nonce"));
        return true;
    }
    // LineInput queues this command after reading preceding STOP commands.
    // The main loop reaches it only after the previous GEN has returned.
    // No KV, recurrent, draft or other model state is modified here.
    stop.store(false);
    if (prompt_stop != nullptr) prompt_stop->store(false);
    emit(std::string("MLR_FENCED ") + nonce);
    return true;
}

}  // namespace strata::q4lite::serve_detail
