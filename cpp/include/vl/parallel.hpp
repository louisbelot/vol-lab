#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace vl {

inline unsigned resolve_threads(unsigned threads) noexcept {
    return threads ? threads : std::max(1u, std::thread::hardware_concurrency());
}

template <class F>
void parallel_for(std::size_t n, unsigned threads, F&& f) {
    const std::size_t workers = std::min<std::size_t>(resolve_threads(threads), n);
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) f(i);
    };
    struct Pool {
        std::vector<std::thread> threads;
        ~Pool() {
            for (auto& t : threads) t.join();
        }
    } pool;
    pool.threads.reserve(workers ? workers - 1 : 0);
    for (std::size_t t = 1; t < workers; ++t) pool.threads.emplace_back(work);
    work();
}

}
