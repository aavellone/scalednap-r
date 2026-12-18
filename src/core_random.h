#ifndef CORE_RANDOM_H
#define CORE_RANDOM_H
// =============================================================================
// core/random.h — the single pseudo-random generator of the engines.
//
// One generator, one naming: SplitMix64, also the seed derivation used
// everywhere (Milano's mix_seed, the per-restart seeding in
// the bindings). Milano previously wrapped std::mt19937_64 with std::uniform_*
// distributions and std::ranges::shuffle; those are fast but their output is
// NOT portable across standard libraries (libstdc++ vs libc++ diverge on the
// same engine+seed), which is a problem once the engines ship as R/Python
// packages built on many platforms. SplitMix64 with explicit bit arithmetic is
// bit-identical everywhere, tiny to copy, and needs no <random> machinery on the
// hot path — so it is the single source of truth for randomness here.
//
// The class exposes one canonical name per operation (NextU64/NextDouble/
// NextBelow/NextInt/Shuffle/Derive). Both engines use core::Random directly —
// there is no longer a per-engine Random type or a per-namespace alias.
// =============================================================================
#include <cstdint>
#include <cstddef>
#include <ranges>
#include <random>
#include <chrono>
#if defined(_MSC_VER) && !defined(__clang__)
#  include <intrin.h>   // __umulh
#endif

namespace core {

/// High 64 bits of the 128-bit product a * b. Exact integer arithmetic, so the
/// same value on every compiler: GCC and Clang use their 128-bit integer, MSVC
/// its intrinsic, and anything else four 32-bit products.
[[nodiscard]] inline std::uint64_t mulhi64(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(__SIZEOF_INT128__)
    return static_cast<std::uint64_t>((static_cast<__uint128_t>(a) * b) >> 64);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64) || defined(_M_ARM64EC))
    return __umulh(a, b);
#else
    const std::uint64_t a_lo = a & 0xFFFFFFFFu, a_hi = a >> 32;
    const std::uint64_t b_lo = b & 0xFFFFFFFFu, b_hi = b >> 32;
    const std::uint64_t lo_lo = a_lo * b_lo, hi_lo = a_hi * b_lo;
    const std::uint64_t lo_hi = a_lo * b_hi, hi_hi = a_hi * b_hi;
    const std::uint64_t cross = (lo_lo >> 32) + (hi_lo & 0xFFFFFFFFu) + lo_hi;
    return (hi_lo >> 32) + (cross >> 32) + hi_hi;
#endif
}

/// SplitMix64 finalizer (the bit-avalanche step).
inline std::uint64_t splitmix64_finalize(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/// The golden-ratio odd constant used as the SplitMix64 increment.
inline constexpr std::uint64_t kSplitMix64Gamma = 0x9E3779B97F4A7C15ULL;

/// SplitMix64 seed mixer: adds the golden-ratio increment, then finalizes.
/// This is exactly Milano's former `mix_seed` and the per-restart derivation.
inline std::uint64_t splitmix64_mix(std::uint64_t s) noexcept {
    return splitmix64_finalize(s + kSplitMix64Gamma);
}

// -----------------------------------------------------------------------------
// Random — reproducible SplitMix64 generator.
//
// Deterministic and portable: the same seed yields the same stream on every
// platform and standard library. Trivially copyable (8-byte state), so passing
// it by value or snapshotting it costs nothing.
// -----------------------------------------------------------------------------
class Random {
public:
    /// Constructs a generator seeded with @p seed. The same seed reproduces the
    /// same stream.
    explicit Random(std::uint64_t seed) noexcept : state_(seed), seed_(seed) {}

    /// The seed this generator was constructed with.
    [[nodiscard]] std::uint64_t Seed() const noexcept { return seed_; }

    /// Next 64-bit value (one SplitMix64 step; advances the stream).
    [[nodiscard]] std::uint64_t NextU64() noexcept {
        return splitmix64_finalize(state_ += kSplitMix64Gamma);
    }

    /// Uniform double in [0, 1), 53-bit mantissa resolution.
    [[nodiscard]] double NextDouble() noexcept {
        return static_cast<double>(NextU64() >> 11) * (1.0 / 9007199254740992.0);
    }

    /// Uniform integer in [0, n) via Lemire's multiply-shift (small modulo bias
    /// only). Returns 0 when n == 0.
    [[nodiscard]] std::uint64_t NextBelow(std::uint64_t n) noexcept {
        return mulhi64(NextU64(), n);
    }

    /// Uniform integer in the CLOSED interval [lo, hi] (precondition lo <= hi).
    [[nodiscard]] std::uint64_t NextInt(std::uint64_t lo, std::uint64_t hi) noexcept {
        return lo + NextBelow(hi - lo + 1);
    }

    /// In-place Fisher–Yates shuffle of any random-access range.
    void Shuffle(std::ranges::random_access_range auto&& r) noexcept {
        const std::size_t n = std::ranges::size(r);
        const auto first = std::ranges::begin(r);
        for (std::size_t i = n; i > 1; --i) {
            using Diff = std::ranges::range_difference_t<decltype(r)>;
            const std::size_t j =
                static_cast<std::size_t>(NextBelow(static_cast<std::uint64_t>(i)));
            std::ranges::iter_swap(first + static_cast<Diff>(i - 1),
                                   first + static_cast<Diff>(j));
        }
    }

    /// Derive an independent child seed WITHOUT advancing the stream. Used for
    /// per-restart reproducibility (a fixed parent seed yields a fixed sequence
    /// of child seeds).
    [[nodiscard]] std::uint64_t Derive(std::uint64_t index) const noexcept {
        return splitmix64_finalize(state_ + kSplitMix64Gamma * (index + 1));
    }

    /// Shared, non-deterministically seeded instance for incidental randomness
    /// (e.g. choosing a master seed when the caller passes 0). Not for
    /// reproducible runs — construct a seeded Random for those.
    [[nodiscard]] static Random& Shared() noexcept {
        static Random instance(RobustSeed());
        return instance;
    }

private:
    /// Hard-to-predict seed: hardware entropy mixed with a high-resolution clock.
    static std::uint64_t RobustSeed() noexcept {
        std::random_device rd;
        const auto t =
            std::chrono::high_resolution_clock::now().time_since_epoch().count();
        return (static_cast<std::uint64_t>(rd()) << 32)
             ^  static_cast<std::uint64_t>(rd())
             ^  static_cast<std::uint64_t>(t);
    }

    std::uint64_t state_;
    std::uint64_t seed_;
};

} // namespace core

#endif // CORE_RANDOM_H
