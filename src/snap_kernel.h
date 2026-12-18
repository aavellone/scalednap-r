#ifndef SNAP_KERNEL_H
#define SNAP_KERNEL_H
// =============================================================================
// snap_kernel.h — SINGLE SOURCE OF TRUTH for the Scaled-NAP objective.
//
// Every optimizer here scores communities through this one function, so the
// objective and its conventions can never silently drift between them.
//
//   sNAP_alpha(c) = ( 2*w_in/s_tot - s_tot/S ) * (s_tot/S)^alpha ,   inv_S = 1/S,
//                   S = total strength = 2m ,   self-loops excluded upstream.
//
// The arithmetic (order of operations, the alpha==0 shortcut, the s_tot/S>0
// guard) is byte-for-byte the arithmetic the engines already used, so adopting
// this kernel changed no result (verified against the golden references).
//
// DensityTable caches the density factor (s_tot/S)^alpha, the only costly part
// of the score, for integer strengths (see the class). The factor is computed by
// core::pow (core_math.h), not std::pow, so that it is the same double on every
// platform.
// =============================================================================
#include <algorithm>
#include <atomic>
#include <cmath>
#include "core_math.h"   // core::pow: the same double on every platform
#include <cstddef>
#include <limits>
#include <vector>

namespace objkernel {

/// Per-community Scaled-NAP score. inv_S = 1/S (S = total strength). Returns 0
/// for a degenerate community (s_tot <= 0) or graph (inv_S <= 0).
[[nodiscard]] inline double snap_cluster_score(double w_in, double s_tot,
                                               double inv_S, double alpha) noexcept {
    if (s_tot <= 0.0 || inv_S <= 0.0) return 0.0;
    const double p_score = (2.0 * w_in) / s_tot;
    const double penalty = s_tot * inv_S;
    const double base    = p_score - penalty;
    const double density = (alpha == 0.0) ? 1.0 : core::pow(s_tot * inv_S, alpha);
    return base * density;
}

/**
 * Exact cache of the density factor core::pow(s_tot * inv_S, alpha).
 *
 * The factor depends on a community only through its strength s_tot. On an
 * unweighted graph, or one with integer weights, every strength is an integer
 * not above S, and a small set of values covers almost every call. Slot i holds
 * the factor of s_tot = i, computed the first time it is needed by the same
 * expression, core::pow(s_tot * inv_S, alpha), with the same arguments; later
 * calls read it. The scores are therefore unchanged bit for bit. A strength that
 * is not an integer, or not below the table size, is computed as before.
 *
 * A slot is NaN until computed (core::pow never returns NaN here: s_tot > 0 and
 * inv_S > 0). Slots are read and written through relaxed atomics, so threads
 * sharing one table (for example Milano's Hogwild! sweep) do not
 * race: two threads may compute the same slot, and both store the same value.
 * The memory is at most kMaxSize doubles; copying the owner copies the table.
 */
class DensityTable {
public:
    static constexpr std::size_t kMaxSize = std::size_t{1} << 20;   ///< 8 MB at most.

    /// Prepares the table for a graph of total strength S (inv_S = 1/S) and
    /// exponent alpha: one slot per integer strength 0..min(S, kMaxSize - 1).
    /// The values already computed are kept when inv_S, alpha and the size are
    /// unchanged (they depend on nothing else), and forgotten otherwise.
    void reset(double S, double inv_S, double alpha) {
        std::size_t size = 0;
        if (S > 0.0 && inv_S > 0.0 && alpha != 0.0)
            size = (S < static_cast<double>(kMaxSize - 1))
                 ? static_cast<std::size_t>(std::floor(S)) + 1 : kMaxSize;
        if (size == tab_.size() && inv_S == inv_S_ && alpha == alpha_) return;
        tab_.assign(size, Slot(std::numeric_limits<double>::quiet_NaN()));
        limit_ = static_cast<double>(size);
        inv_S_ = inv_S;
        alpha_ = alpha;
    }

    /// core::pow(s_tot * inv_S, alpha), for the inv_S and alpha given to reset.
    [[nodiscard]] double density(double s_tot, double inv_S, double alpha) const noexcept {
        if (s_tot >= 0.0 && s_tot < limit_) {
            const auto i = static_cast<std::size_t>(s_tot);
            if (static_cast<double>(i) == s_tot) {
                std::atomic<double>& slot = tab_[i].value;
                double d = slot.load(std::memory_order_relaxed);
                if (d != d) {
                    d = core::pow(s_tot * inv_S, alpha);
                    slot.store(d, std::memory_order_relaxed);
                }
                return d;
            }
        }
        return core::pow(s_tot * inv_S, alpha);
    }

private:
    static_assert(std::atomic<double>::is_always_lock_free,
                  "DensityTable needs lock-free atomic doubles");
    /// An atomic double that can be an element of a vector: copying it copies
    /// its value. (std::atomic_ref on a vector of doubles would do the same, but
    /// the macOS standard libraries in use on CRAN do not provide it.)
    struct Slot {
        std::atomic<double> value;
        explicit Slot(double v) noexcept : value(v) {}
        Slot(const Slot& o) noexcept : value(o.value.load(std::memory_order_relaxed)) {}
        Slot& operator=(const Slot& o) noexcept {
            value.store(o.value.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };
    static_assert(sizeof(Slot) == sizeof(double));
    mutable std::vector<Slot> tab_;
    double limit_ = 0.0;   ///< tab_.size() as a double.
    double inv_S_ = std::numeric_limits<double>::quiet_NaN();
    double alpha_ = std::numeric_limits<double>::quiet_NaN();
};

/// snap_cluster_score, with the density factor read from @p table (prepared by
/// table.reset(S, inv_S, alpha)). Equal to snap_cluster_score bit for bit.
[[nodiscard]] inline double snap_cluster_score(double w_in, double s_tot,
                                               double inv_S, double alpha,
                                               const DensityTable& table) noexcept {
    if (s_tot <= 0.0 || inv_S <= 0.0) return 0.0;
    const double p_score = (2.0 * w_in) / s_tot;
    const double penalty = s_tot * inv_S;
    const double base    = p_score - penalty;
    const double density = (alpha == 0.0) ? 1.0 : table.density(s_tot, inv_S, alpha);
    return base * density;
}

} // namespace objkernel

#endif // SNAP_KERNEL_H
