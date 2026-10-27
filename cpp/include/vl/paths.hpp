#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "vl/parallel.hpp"
#include "vl/rng.hpp"

namespace vl {

inline constexpr std::size_t kBlock = 1024;

template <class Block>
void for_blocks(std::size_t n, std::uint64_t seed, unsigned threads, Block&& block) {
    const std::size_t blocks = (n + kBlock - 1) / kBlock;
    const auto rngs = streams(seed, blocks);
    parallel_for(blocks, threads, [&](std::size_t b) {
        Xoshiro256 g = rngs[b];
        block(g, b * kBlock, std::min(n, (b + 1) * kBlock));
    });
}

template <class Path>
void for_paths(std::size_t n, std::uint64_t seed, unsigned threads, Path&& path) {
    for_blocks(n, seed, threads, [&](Xoshiro256& g, std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i)
            if (!path(g, i)) return;
    });
}

}
