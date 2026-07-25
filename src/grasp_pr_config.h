/**
 * @file grasp_pr_config.h
 * @brief Configuration types for the GRASP + Path Relinking metaheuristic layer.
 *
 * @details
 * These aggregates expose, as orthogonal knobs, the design dimensions of the
 * GRASP-with-Path-Relinking taxonomy analysed in:
 *
 *   Laguna, M., Marti, R., Martinez-Gavara, A., Perez-Pelo, S.,
 *   Resende, M.G.C. (2025). Greedy Randomized Adaptive Search Procedures with
 *   Path Relinking. An analytical review of designs and implementations.
 *   European Journal of Operational Research, 327(3), 717-734.
 *   DOI:10.1016/j.ejor.2025.02.022.
 *
 * Every default reproduces the behaviour of the pre-existing implementation
 * (cardinality-based RCL, greedy interior forward PR on all ordered elite
 * pairs, static post-processing design), so constructing any of these structs
 * with `{}` is a drop-in no-op with respect to the legacy code paths.
 *
 * All types are trivially copyable aggregates intended for by-value or
 * by-const-reference passing; none is used in hot loops (each field is read
 * O(1) times per call or per applied move).
 */
#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>

namespace Milano {

// ================================================================
// PrDirection
// ================================================================

/**
 * @brief Direction policy for relinking an elite pair (Laguna et al. 2025, Sec. 2.1).
 *
 * For an unordered pair {A, B} with F(A) >= F(B):
 *  - `forward`  : one path, initiating = B (worse), guiding = A (better).
 *  - `backward` : one path, initiating = A (better), guiding = B (worse).
 *                 Classic recommendation: PR explores the neighbourhood of
 *                 the initiating solution more thoroughly, so starting from
 *                 the better endpoint tends to pay off.
 *  - `both`     : two paths, one per direction (the legacy behaviour:
 *                 all ordered pairs). Doubles the PR cost of the pair.
 */
enum class PrDirection : std::uint8_t { forward, backward, both };

// ================================================================
// RclStrategy / RclConfig
// ================================================================

/**
 * @brief Restricted-Candidate-List flavour for the semi-greedy construction.
 *
 *  - `cardinality` : the RCL holds the top-k candidates by gain, maintained
 *                    with a size-k min-heap in a single neighbourhood pass
 *                    (the legacy strategy).
 *  - `value`       : the RCL holds every candidate with
 *                    delta >= delta_max - alpha * (delta_max - delta_min).
 *                    In this codebase the "second pass" of the value-based
 *                    filter runs over the already-collected `touched`
 *                    communities, i.e. O(t_u) per node and NOT a second
 *                    O(deg u) edge scan: asymptotics are unchanged.
 */
enum class RclStrategy : std::uint8_t { cardinality, value };

/**
 * @brief Configuration of the semi-greedy construction (GRASP Phase 1).
 */
struct RclConfig {
    RclStrategy strategy = RclStrategy::cardinality; ///< RCL flavour.
    std::size_t k        = 5;    ///< Cardinality RCL size (strategy == cardinality). k=1 is pure greedy.
    double      alpha    = 0.3;  ///< Value-based width in [0,1] (strategy == value). 0 = pure greedy, 1 = any improving.
    /**
     * @brief Draw alpha uniformly in (0, alpha] at every node visit.
     *
     * Implements the randomised-parameter variant of the value-based RCL
     * (Laguna et al. 2025, Experiment 1): instead of committing to a fixed
     * width, each construction step samples its own alpha, hedging across
     * greediness levels within a single construction.
     */
    bool        alpha_random = false;
};

// ================================================================
// PrConfig
// ================================================================

/**
 * @brief Configuration of a single path-relinking run (Laguna et al. 2025, Sec. 2).
 */
struct PrConfig {
    /**
     * @brief Truncation fraction rho in (0, 1] (Sec. 2.2, "truncated PR").
     *
     * The walk stops after ceil(rho * |Delta|) applied moves instead of
     * reaching the guide. Since improvements concentrate near the
     * initiating end of the path and the time-travel rollback returns the
     * best visited prefix anyway, rho < 1 is a pure speed-up with little
     * quality risk. rho = 1.0 (default) reproduces the full interior path.
     */
    double rho = 1.0;
    
    /**
     * @brief RCL size for Greedy Randomized PR (Sec. 2.6, "GRPR").
     *
     * At each step the walk pops up to `grpr_k` version-valid moves from
     * the lazy priority queue, applies one chosen uniformly at random and
     * re-inserts the others. grpr_k = 1 (default) is the deterministic
     * steepest walk of the legacy implementation and consumes no random
     * numbers, preserving bit-for-bit reproducibility of old runs.
     * grpr_k > 1 makes repeated relinkings of the same pair meaningful.
     */
    std::size_t grpr_k = 1;
    
    /**
     * @brief Minimum |Delta| for a pair to be worth relinking (Sec. 2.3).
     *
     * Pairs of local optima whose difference set is smaller than this
     * cannot contain an improving interior point in practice; they are
     * skipped (the start solution is returned unchanged). 0 disables the
     * guard (legacy behaviour); the review suggests values around 4.
     */
    std::uint64_t min_delta = 0;
};

// ================================================================
// EliteConfig
// ================================================================

/**
 * @brief Configuration of the elite set and of the GRASP+PR design
 *        (Laguna et al. 2025, Secs. 3-4).
 */
struct EliteConfig {
    std::size_t elite_size    = 10;   ///< Capacity e of the elite pool.
    double      min_diversity = 0.1;  ///< Diversity threshold on the aligned-difference ratio in [0,1].
    
    /// Direction policy per elite pair. `both` reproduces the legacy
    /// all-ordered-pairs behaviour; a single direction halves the PR calls.
    PrDirection direction = PrDirection::both;
    
    /**
     * @brief Evolutionary PR (Sec. 3.4).
     *
     * If true, every PR (or PR+LS) output becomes a candidate for elite
     * admission, and relinking continues as long as not-yet-relinked pairs
     * exist, up to `max_generations` sweeps. If false (default), the design
     * is static: one pass over the initial elite pairs, outputs tracked for
     * the incumbent only.
     */
    bool        evolutionary    = false;
    std::size_t max_generations = 8;   ///< Safety cap on EvPR sweeps.
    
    /**
     * @brief Apply the local search to each PR output ("Best only" design,
     *        Sec. 2 / Experiment 4 of the review).
     *
     * The refinement itself is supplied by the caller as a callable (see
     * elite_set_path_relinking), keeping this header free of dependencies
     * on the local-search machinery.
     */
    bool refine_with_ls = false;
};

// ================================================================
// GraspConfig
// ================================================================

/**
 * @brief Configuration of the GRASP exploration loop (multi-seed wrapper).
 */
struct GraspConfig {
    RclConfig rcl{}; ///< Construction-phase configuration.
    
    /**
     * @brief Early stop after this many consecutive non-improving
     *        iterations (adaptation of the restart strategy of Sec. 4.2 to
     *        the seed-list budget). 0 disables (legacy behaviour: all seeds
     *        are always consumed).
     */
    std::size_t kappa_no_improve = 0;
    
    /**
     * @brief Reactive selection of the cardinality k (Reactive GRASP).
     *
     * When true and strategy == cardinality, each iteration draws k from
     * `reactive_k_set` with probability proportional to
     * (avg_quality(k) / best_quality)^reactive_delta, after one warm-up
     * round-robin pass over the set. Requires at least
     * 2 * reactive_k_set.size() seeds to be meaningful.
     */
    bool                     reactive       = false;
    std::vector<std::size_t> reactive_k_set = {2, 3, 5, 8, 10};
    double                   reactive_delta = 2.0; ///< Exponent sharpening the preference.
};

} // namespace Milano
