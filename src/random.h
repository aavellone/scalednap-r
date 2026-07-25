/**
 * @file random.h
 * @brief Header-only, HPC-optimised random number generation utilities (C++20).
 *
 * @details
 * Zero-overhead wrappers around `std::mt19937_64`, the 64-bit Mersenne Twister.
 * The class is reproducible (a fixed seed yields a fixed stream) and uses
 * C++20 `std::ranges` shuffling. It is intended for the sequential paths of the
 * Milano algorithm; a single Random object is not thread-safe (see @ref Random).
 */

#pragma once

#include <random>
#include <vector>
#include <cstdint>
#include <chrono>
#include <unordered_set>
#include <numeric>
#include <algorithm>
#include <ranges>
#include <cstddef>
#include <cassert>

#include "my_exception.h"

namespace Milano {
    
    /**
     * @class Random
     * @brief Reproducible pseudo-random generator wrapping `std::mt19937_64`.
     *
     * @details
     * A thin, header-only facade over the 64-bit Mersenne Twister. Construction
     * with an explicit seed makes every derived stream deterministic, which is
     * what the algorithm relies on for seed-fixed reproducibility.
     *
     * @note **Not thread-safe.** The engine is a single `mutable` member mutated
     *       on every draw, so concurrent calls on the same object race. Under the
     *       lock-free parallel local search, give each worker its own Random.
     *
     * @note The engine is declared `mutable` so that drawing numbers is possible
     *       through a `const` Random; logically a draw does not change the
     *       object's observable identity, only its internal stream position.
     */
    class Random final {
    private:
        std::uint64_t seed_;                       ///< Seed used to (re)initialise the engine; enables Restart().
        mutable std::mt19937_64 generatore_;       ///< Underlying 64-bit Mersenne Twister engine.
        
        /**
         * @brief Builds a hard-to-predict seed by mixing a hardware source with a clock.
         * @details XORs a `std::random_device` draw with the high-resolution clock
         *          tick count. Used only for the shared @ref GENERATORE_SEED_RANDOM;
         *          deterministic runs should construct Random with an explicit seed.
         * @return A 64-bit seed value.
         */
        static std::uint64_t genera_seed_robusto() noexcept {
            std::random_device rd;
            auto t = std::chrono::high_resolution_clock::now().time_since_epoch().count();
            return static_cast<std::uint64_t>(rd()) ^ static_cast<std::uint64_t>(t);
        }
        
    public:
        /// Shared, non-deterministically seeded generator for incidental randomness.
        static Random GENERATORE_SEED_RANDOM;
        
        /**
         * @brief Constructs a generator seeded with @p s.
         * @param s Seed value; the same seed reproduces the same stream.
         */
        explicit Random(std::uint64_t s) : seed_(s), generatore_(s) {}
        
        /**
         * @brief Returns the seed this generator was constructed with.
         * @return The stored seed.
         */
        [[nodiscard]] inline std::uint64_t Seed() const noexcept { return seed_; }
        
        /**
         * @brief Resets the engine to its initial state (the construction seed).
         * @details After Restart() the stream replays identically from the start.
         */
        inline void Restart() { generatore_.seed(seed_); }
        
        /**
         * @brief Draws a uniform real in [0, 1).
         * @return A double in the half-open interval [0, 1).
         */
        [[nodiscard]] inline double RndNext() const {
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            return uniform(generatore_);
        }
        
        /**
         * @brief Draws a uniform integer in the closed interval [@p min, @p max].
         *
         * @param min Lower bound (inclusive).
         * @param max Upper bound (inclusive).
         * @return A 64-bit integer uniformly distributed in [@p min, @p max].
         *
         * @pre @p min <= @p max. Violations are an argument-order bug in the
         *      caller, not a valid input; the precondition is checked with an
         *      `assert` in debug builds and elided under `NDEBUG`. Passing
         *      @p min > @p max is undefined behaviour in `std::uniform_int_distribution`.
         */
        [[nodiscard]] inline std::uint64_t RndNextInt(std::uint64_t min, std::uint64_t max) const {
            assert(min <= max && "RndNextInt: precondition min <= max violated");
            std::uniform_int_distribution<std::uint64_t> dis(min, max);
            return dis(generatore_);
        }
        
        /**
         * @brief Samples @p k distinct integers, without replacement, from [@p min, @p max].
         *
         * @details
         * Two strategies are chosen adaptively to keep the cost low across the
         * sampling-fraction spectrum:
         *  - **Dense** (@p k is a large fraction of the range and the range is
         *    small): materialise the whole population, `std::ranges::shuffle` it,
         *    and take the first @p k. Cost O(range).
         *  - **Sparse** (@p k small relative to the range): rejection sampling
         *    into an `unordered_set` until @p k distinct values are collected.
         *
         * @param min Lower bound (inclusive).
         * @param max Upper bound (inclusive).
         * @param k   Number of distinct values to draw. Clamped to the range size,
         *            so at most `max - min + 1` values are returned.
         * @return A vector of @p k distinct values (fewer only if @p k exceeds the
         *         range). The order is unspecified.
         *
         * @throws MyException if @p min > @p max.
         *
         * @note The returned values are **not sorted**: the dense branch yields a
         *       shuffled prefix and the sparse branch yields `unordered_set`
         *       iteration order. Sort the result if a deterministic order matters.
         */
        [[nodiscard]] inline std::vector<std::uint64_t> RndSample(
                                                                  std::uint64_t min, std::uint64_t max, std::uint64_t k = 1) const
        {
            if (min > max) throw MyException("RndSample: min > max");
            
            std::uint64_t range = max - min + 1;
            if (k > range) k = range;
            if (k == 0) return {};
            
            std::vector<std::uint64_t> result;
            result.reserve(k);
            
            if (k > range / 4 && range < 5000000) {
                std::vector<std::uint64_t> population(range);
                std::iota(population.begin(), population.end(), min);
                std::ranges::shuffle(population, generatore_);
                // copy_n takes a count, avoiding a fragile begin()+ptrdiff_t cast.
                std::copy_n(population.begin(), k, std::back_inserter(result));
            } else {
                std::unordered_set<std::uint64_t> picked;
                picked.reserve(k);
                std::uniform_int_distribution<std::uint64_t> dis(min, max);
                while (picked.size() < k) picked.insert(dis(generatore_));
                result.assign(picked.begin(), picked.end());
            }
            return result;
        }
        
        /**
         * @brief In-place uniform shuffle of a random-access range.
         *
         * @param r A random-access range, taken by forwarding reference so the
         *          caller's container is shuffled in place.
         * @note The range is bound with `auto&&` (a forwarding reference): a plain
         *       `auto r` would copy the argument and shuffle the copy, leaving the
         *       caller's data untouched.
         */
        inline void RndShuffle(std::ranges::random_access_range auto&& r) const {
            std::ranges::shuffle(r, generatore_);
        }
        
        /**
         * @brief Direct access to the underlying engine.
         * @return Reference to the wrapped `std::mt19937_64`.
         * @note Exposed for algorithms (e.g. `std::ranges::shuffle`) that take an
         *       engine directly. Bypasses the class facade; use sparingly.
         */
        inline std::mt19937_64& getEngine() const { return generatore_; }
    };
    
    /// Definition of the shared generator (non-deterministic seed at load time).
    inline Random Random::GENERATORE_SEED_RANDOM{Random::genera_seed_robusto()};
    
} // namespace Milano
