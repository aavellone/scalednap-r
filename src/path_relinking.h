/**
 * @file path_relinking.h
 * @brief Path Relinking and Elite Set management for the GRASP+Milano framework.
 *
 * @details
 * This module implements the intensification phase of the GRASP+PR framework
 * (Laguna et al., 2025), integrated with the Milano algorithm for
 * persistence-based community detection.
 *
 * ### Module structure
 *
 * The module exposes three functional layers:
 *
 *  1. **`path_relinking`** — runs PR between a pair of solutions (start, guide),
 *     exploring the path in partition space that transforms start into guide.
 *     Returns the best solution found along the path via time-travel rollback.
 *
 *  2. **`elite_set_path_relinking`** — manages a pool of elite solutions with a
 *     fixed maximum size and a dual admission criterion: quality (score) and
 *     diversity (symmetric difference between partitions). Runs PR over every
 *     elite pair and returns the best global solution.
 *
 *  3. **Auxiliary functions** — `build_node2com`, `align_partitions`,
 *     `symmetric_difference_ratio` for partition handling.
 *
 * ### Path Relinking: principle
 *
 * Given two partitions P_start and P_guide, PR explores the path that
 * transforms P_start into P_guide by moving one node at a time toward its
 * target community in P_guide (after label alignment). At each step the move
 * with maximum gain is selected via a lazy priority queue (Lazy PQ) with
 * version-based invalidation. (Path relinking was originally introduced within
 * tabu search / scatter search, see Glover 1997; its GRASP integration follows
 * Resende & Ribeiro 2016 and Laguna et al. 2025.)
 *
 * At the end of the path, a time-travel rollback undoes the trailing worsening
 * moves and reconstructs the partition at the step of maximum score. The
 * measure is reinitialised on the final partition to keep its internal state
 * consistent.
 *
 * ### Elite Set: admission criteria
 *
 * A new solution P enters the elite set only if:
 *  - score(P) > score(worst elite), or the pool is not yet full;
 *  - symmetric_difference_ratio(P, E_i) >= min_diversity for every E_i already
 *    in the pool.
 *
 * The second criterion (minimum diversity) prevents premature convergence of
 * the pool toward similar solutions, following Laguna et al. (2025, §4.3).
 *
 *
 * ### References
 *  - Glover, F. (1997). Tabu search and adaptive memory programming — advances,
 *    applications and challenges. In: Interfaces in Computer Science and
 *    Operations Research, Kluwer, 1–75. DOI:10.1007/978-1-4615-4102-8_1.
 *    (Original introduction of path relinking.)
 *  - Resende, M.G.C., Ribeiro, C.C. (2016). Optimization by GRASP: Greedy
 *    Randomized Adaptive Search Procedures. Springer, New York.
 *    DOI:10.1007/978-1-4939-6530-4.
 *  - Laguna, M., Martí, R., Martínez-Gavara, A., Pérez-Peló, S.,
 *    Resende, M.G.C. (2025). Greedy Randomized Adaptive Search Procedures with
 *    Path Relinking. An analytical review of designs and implementations.
 *    European Journal of Operational Research, 327(3), 717–734.
 *    DOI:10.1016/j.ejor.2025.02.022.
 *
 * ### Dependencies
 * Requires C++20. Includes `milano_types.h`, `community_measure.h`.
 */

#pragma once

#include <vector>
#include <queue>
#include <cmath>
#include <type_traits>
#include <unordered_set>
#include <numeric>
#include <algorithm>
#include <limits>
#include <cstdint>
#include "milano_types.h"
#include "community_measure.h"
#include "grasp_pr_config.h"

namespace Milano {

// =============================================================================
// build_node2com
// =============================================================================

/**
 * @brief Converts a partition into a node→community vector.
 *
 * @param p         Partition to convert.
 * @param num_nodes Total number of nodes in the graph.
 * @return          Vector where `result[u]` is the community id of `u`.
 *
 * @note If a node appears in no community, its value stays 0. This is not an
 *       error for compact partitions (no isolated nodes).
 */
[[nodiscard]] inline std::vector<std::uint64_t>
build_node2com(const Partition& p, std::uint64_t num_nodes)
{
    std::vector<std::uint64_t> node2com(num_nodes, 0);
    for (std::size_t c = 0; c < p.size(); ++c)
        for (std::uint64_t u : p[c])
            if (u < num_nodes) node2com[u] = c;
    return node2com;
}

// =============================================================================
// symmetric_difference_ratio
// =============================================================================

/**
 * @brief Raw symmetric difference between two node→community vectors.
 *
 * @details
 * Counts the fraction of nodes whose community id differs between the two
 * vectors, comparing labels *as-is*. Community labels are arbitrary, so this
 * is meaningful ONLY when the two partitions already share a common label
 * frame; on independently-labelled partitions a mere permutation of labels
 * inflates the result up to 1.0. For a label-invariant comparison (e.g. the
 * elite-set diversity criterion) use @ref aligned_symmetric_difference_ratio,
 * which performs greedy label alignment first.
 *
 * @param n2c_a     Node→community vector of partition A.
 * @param n2c_b     Node→community vector of partition B (same label frame).
 * @param num_nodes Number of nodes (size of the vectors).
 * @return          Fraction of nodes with a different assignment, in [0, 1].
 */
[[nodiscard]] inline double
symmetric_difference_ratio(
                           const std::vector<std::uint64_t>& n2c_a,
                           const std::vector<std::uint64_t>& n2c_b,
                           std::uint64_t num_nodes)
{
    if (num_nodes == 0) return 0.0;
    std::uint64_t diff = 0;
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        if (n2c_a[u] != n2c_b[u]) ++diff;
    return static_cast<double>(diff) / static_cast<double>(num_nodes);
}

// =============================================================================
// align_partitions
// =============================================================================

/**
 * @brief Aligns the labels of `guide` to those of `start` via greedy matching
 *        to maximise node overlap.
 *
 * @details
 * Community labels are arbitrary: two partitions with the same structure but
 * permuted labels would have maximal symmetric difference without alignment.
 * This function builds a greedy mapping guide_com → start_com that maximises
 * the number of nodes with a matching label.
 *
 * Uses the touched-reset pattern to avoid std::fill O(max_start_communities)
 * at every iteration of the outer loop.
 *
 * @param guide_partition        Partition to align (PR destination).
 * @param start_node2com         Node→community mapping of the start partition.
 * @param max_start_communities  Number of communities in the start partition.
 * @return                       Vector where `result[j]` is the start id
 *                               corresponding to guide community `j`.
 */
[[nodiscard]] inline std::vector<std::uint64_t>
align_partitions(
                 const Partition&                  guide_partition,
                 const std::vector<std::uint64_t>& start_node2com,
                 std::uint64_t                     max_start_communities)
{
    std::vector<std::uint64_t> guide_to_start(guide_partition.size(), 0);
    std::vector<std::uint64_t> overlap_counts(max_start_communities, 0);
    std::vector<std::uint64_t> touched;
    touched.reserve(256);
    
    for (std::size_t j = 0; j < guide_partition.size(); ++j) {
        std::uint64_t best_start_com = 0;
        std::uint64_t max_overlap    = 0;
        
        for (std::uint64_t u : guide_partition[j]) {
            std::uint64_t sc = start_node2com[u];
            if (overlap_counts[sc] == 0) touched.push_back(sc);
            ++overlap_counts[sc];
            if (overlap_counts[sc] > max_overlap) {
                max_overlap    = overlap_counts[sc];
                best_start_com = sc;
            }
        }
        guide_to_start[j] = best_start_com;
        
        for (std::uint64_t t : touched) overlap_counts[t] = 0;
        touched.clear();
    }
    return guide_to_start;
}

// =============================================================================
// aligned_symmetric_difference_ratio  (HPC, allocation-free)
// =============================================================================

/**
 * @brief Symmetric-difference ratio between two partitions, label-invariant.
 *
 * @details
 * Community labels are arbitrary, so a raw label-by-label comparison would
 * report two structurally identical partitions as maximally different. This
 * routine performs the same greedy label alignment as align_partitions, but
 * exploits the fact that the number of *agreeing* nodes after that alignment
 * equals the sum over guide communities of their largest overlap with a
 * single start community. It therefore returns the ratio directly in a single
 * O(num_nodes) pass, without building the label map or a second comparison
 * loop.
 *
 * The two scratch vectors are supplied by the caller and reused across calls
 * so that no heap allocation occurs in the elite-admission double loop:
 *  - @p overlap_counts must have size >= number of start communities and be
 *    all-zero on entry; it is left all-zero on exit (touched-reset pattern).
 *  - @p touched is used internally and is left empty on exit.
 *
 * @param guide_partition  Partition to align (e.g. the candidate).
 * @param start_node2com   Node→community vector of the reference partition.
 * @param num_nodes        Number of nodes.
 * @param overlap_counts   Reusable scratch, size >= start communities, zeroed.
 * @param touched          Reusable scratch list (left empty on exit).
 * @return                 Fraction of nodes with a different assignment, [0,1].
 */
[[nodiscard]] inline double
aligned_symmetric_difference_ratio(
                                   const Partition&                  guide_partition,
                                   const std::vector<std::uint64_t>& start_node2com,
                                   std::uint64_t                     num_nodes,
                                   std::vector<std::uint64_t>&       overlap_counts,
                                   std::vector<std::uint64_t>&       touched)
{
    if (num_nodes == 0) return 0.0;
    
    std::uint64_t agree = 0;
    for (const auto& gcom : guide_partition) {
        std::uint64_t max_overlap = 0;
        for (std::uint64_t u : gcom) {
            const std::uint64_t sc = start_node2com[u];
            if (overlap_counts[sc] == 0) touched.push_back(sc);
            const std::uint64_t cnt = ++overlap_counts[sc];
            if (cnt > max_overlap) max_overlap = cnt;
        }
        agree += max_overlap;                     // nodes kept in agreement
        for (std::uint64_t t : touched) overlap_counts[t] = 0;
        touched.clear();
    }
    return static_cast<double>(num_nodes - agree)
    / static_cast<double>(num_nodes);
}

// =============================================================================
// PRMove, MoveRecord
// =============================================================================

/**
 * @brief Candidate move in the Path Relinking priority queue.
 *
 * @details
 * Each PQ element represents a possible move (node → target_com) with the
 * gain estimated at insertion time. The `version` field enables lazy
 * invalidation: if `version` does not match the node's current version in
 * `node_versions`, the move is stale and is recomputed before being applied.
 */
struct PRMove {
    double        gain;    ///< Estimated gain (may be negative).
    std::uint64_t node;    ///< Node to move.
    std::uint32_t version; ///< Version at insertion time.
    
    /// Max-heap: the move with the larger gain has priority.
    bool operator<(const PRMove& o) const { return gain < o.gain; }
};

/**
 * @brief Record of an applied move, used for the time-travel rollback.
 */
struct MoveRecord {
    std::uint64_t node;    ///< Moved node.
    std::uint64_t old_com; ///< Source community before the move.
};

// =============================================================================
// path_relinking
// =============================================================================

/**
 * @brief Runs forward Path Relinking between two partitions.
 *
 * @details
 * Explores the path in partition space that transforms `start_res` into
 * `guide_res`, moving one node at a time toward its target community in
 * `guide_res` (after greedy label alignment).
 *
 * ### Algorithm
 *
 *  1. **Setup** — builds the node→community vectors of start and guide;
 *     aligns guide's labels to start's.
 *
 *  2. **Delta** — identifies the nodes that disagree between start and guide
 *     (the set Δ): these are the candidate moves of the PR.
 *
 *  3. **Measure initialisation** — reinitialises `measure` via `init_graph`
 *     + `start_level` on the current (start) partition.
 *     **Fix vs the previous version**: every call reinitialises the measure
 *     independently, avoiding corrupted state across pairs.
 *
 *  4. **Lazy Priority Queue** — initialises the PQ with the moves of the
 *     nodes in Δ. At every extraction the version is checked: if stale, the
 *     gain is recomputed and reinserted; otherwise the move is applied.
 *
 *  5. **Time-travel rollback** — records every applied move in
 *     `move_history`. At the end of the path, undoes the moves from the tail
 *     back to the step of maximum score.
 *
 *  6. **Final reinitialisation** — after rollback, reinitialises `measure` on
 *     the reconstructed final partition. The internal state (in_wt_,
 *     tot_str_) is thus consistent with the returned result.
 *
 * @tparam MeasureType  Quality measure. Must satisfy `IsCommunityMeasure`.
 *                      Must have `WeightType = double` (sequential).
 *
 * @param G          Input graph (not modified).
 * @param measure    Quality measure. Reinitialised internally. Call on a
 *                   local copy to avoid side effects.
 * @param start_res  Starting solution of the PR path.
 * @param guide_res  Target solution of the PR path.
 * @param cfg        Walk configuration: truncation fraction `rho`, GRPR
 *                   RCL size `grpr_k`, minimum-|Delta| guard `min_delta`
 *                   (see PrConfig). The defaults reproduce the legacy
 *                   greedy full-length interior walk.
 * @param rng        Random generator for the GRPR draws. Untouched when
 *                   `cfg.grpr_k == 1` (deterministic steepest walk).
 * @return           Best partition found along the path. If start == guide
 *                   (empty delta), returns start_res.
 *
 * @note Complexity: O(Δ · deg_avg · log Δ), where Δ is the size of the set of
 *       disagreeing nodes.
 * @note The function modifies neither `start_res` nor `guide_res`.
 */
template <IsCommunityMeasure MeasureType>
[[nodiscard]] inline MilanoResult
path_relinking(
               const Graph&        G,
               MeasureType&        measure,
               const MilanoResult& start_res,
               const MilanoResult& guide_res,
               const PrConfig&     cfg,
               Milano::Random&     rng)
{
    const std::uint64_t num_nodes = G.Size();
    if (num_nodes == 0) return start_res;
    
    // -------------------------------------------------------------------------
    // 1. Setup: node→community vectors and label alignment.
    // -------------------------------------------------------------------------
    auto start_node2com = build_node2com(start_res.communities, num_nodes);
    auto guide_node2com = build_node2com(guide_res.communities, num_nodes);
    
    const std::uint64_t start_com_count =
    static_cast<std::uint64_t>(start_res.communities.size());
    
    auto guide_to_start = align_partitions(
                                           guide_res.communities, start_node2com, start_com_count);
    
    // -------------------------------------------------------------------------
    // 2. Delta: nodes that disagree between start and guide (after alignment).
    //    target_community[u] = u's target community in the start frame.
    //    in_delta[u] = 1 if u has not yet reached its target.
    // -------------------------------------------------------------------------
    std::vector<std::uint64_t> target_community(num_nodes);
    std::vector<std::uint8_t>  in_delta(num_nodes, 0);
    std::uint64_t delta_size = 0;
    
    for (std::uint64_t u = 0; u < num_nodes; ++u) {
        const std::uint64_t tgt = guide_to_start[guide_node2com[u]];
        target_community[u] = tgt;
        if (start_node2com[u] != tgt) {
            in_delta[u] = 1;
            ++delta_size;
        }
    }
    
    // Identical partitions (after alignment): no path to explore.
    if (delta_size == 0) return start_res;
    
    // Minimum-|Delta| guard (Laguna et al. 2025, Sec. 2.3): pairs of local
    // optima differing in very few nodes cannot host an improving interior
    // point; skip the walk entirely and return the start unchanged.
    if (cfg.min_delta > 0 && delta_size < cfg.min_delta) return start_res;
    
    // Truncated PR (Sec. 2.2): cap the number of APPLIED moves to
    // ceil(rho * |Delta|), clamped to [1, |Delta|]. rho >= 1 keeps the full
    // interior path (legacy behaviour). Improvements concentrate near the
    // initiating end, and the rollback returns the best visited prefix
    // regardless, so truncation is essentially a pure speed-up.
    const std::uint64_t max_moves =
    (cfg.rho >= 1.0)
    ? delta_size
    : std::clamp<std::uint64_t>(
                                static_cast<std::uint64_t>(
                                                           std::ceil(cfg.rho * static_cast<double>(delta_size))),
                                1, delta_size);
    std::uint64_t applied_moves = 0;
    
    // GRPR scratch (Sec. 2.6): up to grpr_k version-valid moves are staged
    // here per step; one is applied, the others re-inserted. Hoisted out of
    // the loop — no allocations at steady state.
    const std::size_t grpr_k = (cfg.grpr_k > 0) ? cfg.grpr_k : 1;
    std::vector<PRMove> grpr_rcl;
    grpr_rcl.reserve(grpr_k);
    
    // -------------------------------------------------------------------------
    // 3. Measure initialisation on start_res.
    // -------------------------------------------------------------------------
    std::vector<double> degrees(num_nodes);
    std::vector<double> self_loops_vec(num_nodes, 0.0);
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        degrees[u] = G.Strength(u);
    
    GraphContext ctx(&G, std::move(degrees), std::move(self_loops_vec));
    measure.init_graph(G);
    
    Partition current_partition = start_res.communities;
    measure.start_level(ctx, current_partition);
    
    // Initial (start) score.
    double current_score = 0.0;
    for (const auto& com : current_partition)
        current_score += measure.localScore(G, com);
    
    double      best_pr_score = current_score;
    std::size_t best_step     = 0;
    
    // Mutable node2com: updated at every applied move.
    std::vector<std::uint64_t> current_node2com = start_node2com;
    
    // Move history for the time-travel rollback.
    std::vector<MoveRecord> move_history;
    move_history.reserve(delta_size);
    
    // -------------------------------------------------------------------------
    // Lambda to compute wt_old and wt_new in a cache-friendly way:
    // scans only u's neighbours (not all nodes).
    // -------------------------------------------------------------------------
    auto get_weights = [&](std::uint64_t u,
                           std::uint64_t old_com,
                           std::uint64_t new_com)
    -> std::pair<double, double>
    {
        double wt_old = 0.0, wt_new = 0.0;
        for (const auto& [nbr, wt] : G.EdgesOf(u)) {
            const std::uint64_t nc = current_node2com[nbr];
            if (nc == old_com) wt_old += wt;
            else if (nc == new_com) wt_new += wt;
        }
        return {wt_old, wt_new};
    };
    
    // -------------------------------------------------------------------------
    // 4. Initialise the lazy Priority Queue (max-heap on gain).
    //    Versioning for lazy invalidation: node_versions[u] is incremented
    //    every time a neighbour of u is moved.
    // -------------------------------------------------------------------------
    std::vector<std::uint32_t> node_versions(num_nodes, 0);
    std::priority_queue<PRMove> pq;
    
    for (std::uint64_t u = 0; u < num_nodes; ++u) {
        if (!in_delta[u]) continue;
        auto [wt_old, wt_new] = get_weights(u, current_node2com[u], target_community[u]);
        const double gain = measure.evaluate_move(
                                                  u, current_node2com[u], target_community[u],
                                                  ctx.node_degrees[u], wt_old, wt_new, ctx.self_loops[u]);
        pq.push({gain, u, node_versions[u]});
    }
    
    // -------------------------------------------------------------------------
    // 5. Relinking loop with lazy evaluation.
    //
    // Each iteration extracts the move with the maximum estimated gain.
    // If the version is stale (lazy invalidation), the gain is recomputed
    // and reinserted into the PQ without applying the move.
    // Otherwise the move is applied, the measure is updated, the move is
    // recorded in move_history, and the neighbours are invalidated by
    // incrementing their version.
    // -------------------------------------------------------------------------
    while (delta_size > 0 && applied_moves < max_moves && !pq.empty()) {
        
        // -----------------------------------------------------------------
        // Selection stage. Stage up to grpr_k version-valid moves into
        // grpr_rcl, resolving stale entries on the way (recompute +
        // re-insert, exactly as the legacy single-pop loop did). With
        // grpr_k == 1 this degenerates to the legacy deterministic
        // steepest-move selection and consumes NO random numbers, so old
        // runs are reproduced bit-for-bit.
        // -----------------------------------------------------------------
        grpr_rcl.clear();
        while (grpr_rcl.size() < grpr_k && !pq.empty()) {
            const PRMove top = pq.top();
            pq.pop();
            
            const std::uint64_t v = top.node;
            
            // Safety: the node may already have been moved (in_delta == 0)
            // if it was inserted into the PQ more than once.
            if (!in_delta[v]) continue;
            
            // Lazy check: the version is stale → recompute and reinsert.
            if (top.version != node_versions[v]) {
                auto [wt_old, wt_new] = get_weights(v, current_node2com[v], target_community[v]);
                const double new_gain = measure.evaluate_move(
                                                              v, current_node2com[v], target_community[v],
                                                              ctx.node_degrees[v], wt_old, wt_new, ctx.self_loops[v]);
                pq.push({new_gain, v, node_versions[v]});
                continue;
            }
            
            grpr_rcl.push_back(top);
        }
        if (grpr_rcl.empty()) break; // queue exhausted
        
        // Uniform draw from the staged RCL; the non-chosen entries return
        // to the queue with their (still valid) version untouched.
        std::size_t pick = 0;
        if (grpr_rcl.size() > 1)
            pick = static_cast<std::size_t>(
                                            rng.RndNextInt(0, static_cast<std::uint64_t>(grpr_rcl.size() - 1)));
        for (std::size_t idx = 0; idx < grpr_rcl.size(); ++idx)
            if (idx != pick) pq.push(grpr_rcl[idx]);
        
        const std::uint64_t u = grpr_rcl[pick].node;
        
        // Valid version: apply the move.
        const std::uint64_t old_com = current_node2com[u];
        const std::uint64_t new_com = target_community[u];
        
        auto [wt_old, wt_new] = get_weights(u, old_com, new_com);
        
        // FIX (stale-gain drift): the adjacency-based version check only
        // detects moves of u's NEIGHBOURS, but the gain also depends on the
        // per-community aggregates (in_wt_, tot_str_) of old_com/new_com,
        // which change whenever ANY node — adjacent or not — enters or
        // leaves those communities. top.gain can therefore be stale even
        // when the version matches; accumulating it drifted current_score
        // away from the true score (empirically ~30% of applied moves,
        // per-move error up to ~4e-2), corrupting the best_step peak used
        // by the time-travel rollback. The weights are already recomputed
        // here, so one extra O(1) evaluate_move gives the exact gain.
        const double applied_gain = measure.evaluate_move(
                                                          u, old_com, new_com,
                                                          ctx.node_degrees[u], wt_old, wt_new,
                                                          ctx.self_loops[u]);
        
        current_node2com[u] = new_com;
        in_delta[u]         = 0;
        --delta_size;
        
        measure.update(u, old_com, new_com,
                       ctx.node_degrees[u], wt_old, wt_new,
                       ctx.self_loops[u], applied_gain);
        current_score += applied_gain;
        
        // Record the move for the rollback.
        move_history.push_back({u, old_com});
        ++applied_moves;
        
        // Update the best peak.
        if (current_score > best_pr_score) {
            best_pr_score = current_score;
            best_step     = move_history.size();
        }
        
        // Lazy invalidation of the neighbours: increment the version of every
        // neighbour still in delta, signalling that their gain is stale.
        for (const auto& [nbr, wt] : G.EdgesOf(u)) {
            if (in_delta[nbr]) ++node_versions[nbr];
        }
    }
    
    // -------------------------------------------------------------------------
    // 6. Time-travel rollback: undo the moves from the tail back to best_step.
    //    Only current_node2com is updated — the measure's internal structures
    //    are reinitialised from the final partition (see below).
    // -------------------------------------------------------------------------
    for (std::size_t i = move_history.size(); i > best_step; --i)
        current_node2com[move_history[i - 1].node] = move_history[i - 1].old_com;
    
    // -------------------------------------------------------------------------
    // 7. Reconstruct the final partition from current_node2com.
    // -------------------------------------------------------------------------
    std::uint64_t max_com_id = 0;
    for (std::uint64_t c : current_node2com)
        if (c > max_com_id) max_com_id = c;
    
    Partition best_partition(max_com_id + 1);
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        best_partition[current_node2com[u]].push_back(u);
    
    // Compaction: removes empty communities with std::erase_if (C++20).
    std::erase_if(best_partition,
                  [](const std::vector<std::uint64_t>& c) { return c.empty(); });
    
    // -------------------------------------------------------------------------
    // 8. Reinitialise the measure on the final partition.
    //    FIX: guarantees consistency between the measure's internal state and
    //    the returned partition. The previous version left the measure in an
    //    inconsistent state after the rollback.
    // -------------------------------------------------------------------------
    measure.start_level(ctx, best_partition);
    
    MilanoResult pr_result;
    pr_result.communities = std::move(best_partition);
    return pr_result;
}

// =============================================================================
// path_relinking — legacy wrapper
// =============================================================================

/**
 * @brief Backward-compatible overload: greedy, full-length interior PR.
 *
 * @details Delegates to the PrConfig-based primary with the default
 *          configuration (`rho = 1.0`, `grpr_k = 1`, `min_delta = 0`).
 *          With `grpr_k = 1` the walk is deterministic and consumes no
 *          random numbers, so this overload reproduces the previous
 *          implementation bit-for-bit; the internal Random is a dummy.
 */
template <IsCommunityMeasure MeasureType>
[[nodiscard]] inline MilanoResult
path_relinking(
               const Graph&        G,
               MeasureType&        measure,
               const MilanoResult& start_res,
               const MilanoResult& guide_res)
{
    const PrConfig cfg{};        // rho = 1, grpr_k = 1, min_delta = 0
    Milano::Random dummy_rng(0); // never drawn from when grpr_k == 1
    return path_relinking(G, measure, start_res, guide_res, cfg, dummy_rng);
}

// =============================================================================
// elite_set_path_relinking
// =============================================================================

/**
 * @struct NoPrRefine
 * @brief Default no-op refinement policy for elite_set_path_relinking.
 *
 * @details Never invoked at runtime (the call site checks the type at
 *          compile time and forces the refinement off), but must be
 *          well-formed for template instantiation.
 */
struct NoPrRefine {
    [[nodiscard]] MilanoResult operator()(const Partition&, std::uint64_t) const {
        return {};
    }
};

/**
 * @brief Elite-set management + Path Relinking, configurable along the
 *        design dimensions of Laguna et al. (2025).
 *
 * @details
 * **Admission rule** (Aiex et al., as formalised in the review, Sec. 4.1) —
 * a candidate S enters the pool iff:
 *   1. F(S) exceeds the best elite score (admitted regardless of
 *      diversity), or
 *   2. F(S) exceeds the worst elite score AND the label-invariant
 *      aligned-difference ratio from every member is >= `min_diversity`.
 * Condition 1 fixes a quality regression of the previous rule, under which
 * a candidate better than the whole pool could be rejected as "too
 * similar", making GRASP+PR potentially worse than plain GRASP.
 *
 * **Replacement policy** (Resende & Werneck) — when the pool is full, the
 * evicted member is the MOST SIMILAR to the entrant among those with a
 * strictly worse score, preserving pool diversity better than
 * replace-worst.
 *
 * **Direction** (Sec. 2.1) — `both` relinks every ordered pair (legacy);
 * `forward` runs worse→better once per unordered pair; `backward` runs
 * better→worse. A single direction halves the PR calls.
 *
 * **Evolutionary PR** (Sec. 3.4) — with `ecfg.evolutionary`, every PR (or
 * PR+LS) output is itself a candidate for admission, and relinking
 * continues while not-yet-relinked pairs exist, up to
 * `ecfg.max_generations` sweeps. Pairs are tracked by stable entry ids, so
 * replacements never cause a pair to be relinked twice.
 *
 * **Refinement** ("Best only" LS, Sec. 2 / Exp. 4) — with
 * `ecfg.refine_with_ls` and a callable @p refine of signature
 * `MilanoResult(const Partition&, std::uint64_t seed)`, every PR output is
 * polished by the local search before scoring/admission. The callable is
 * injected by the caller (typically wrapping `milano_communities`), which
 * keeps this header free of dependencies on the local-search machinery and
 * the include graph acyclic.
 *
 * @tparam MeasureType Quality measure (IsCommunityMeasure, WeightType=double).
 * @tparam RefineFn    Refinement callable; NoPrRefine disables refinement
 *                     at compile time.
 *
 * @param G          Input graph.
 * @param measure    Quality measure; init_graph is called here, localScore
 *                   is used for all scoring (PR runs use local copies).
 * @param candidates GRASP local optima, in arrival order.
 * @param ecfg       Elite-set / design configuration.
 * @param pcfg       Per-relinking configuration (rho, grpr_k, min_delta).
 * @param rng        RNG for GRPR draws (untouched when pcfg.grpr_k == 1).
 * @param refine     Refinement callable (see above).
 * @return           Best solution among elite members and all PR / refined
 *                   outputs. `winning_seed` is the candidate's seed for
 *                   pure elite solutions, a pair-hash for PR products.
 *
 * @note Complexity: admission O(|candidates| * e * n); PR phase
 *       e(e-1) relinkings for `both` (half for a single direction) per
 *       generation, each bounded by the path_relinking complexity, plus
 *       one local-search run per relinking when refinement is enabled.
 */
template <IsCommunityMeasure MeasureType, typename RefineFn = NoPrRefine>
[[nodiscard]] inline MilanoResult
elite_set_path_relinking(
                         const Graph&                     G,
                         MeasureType&                     measure,
                         const std::vector<MilanoResult>& candidates,
                         const EliteConfig&               ecfg,
                         const PrConfig&                  pcfg,
                         Milano::Random&                  rng,
                         RefineFn&&                       refine = RefineFn{})
{
    if (candidates.empty()) return {};
    if (candidates.size() == 1) return candidates.front();
    
    /// Compile-time gate: with the default NoPrRefine the refinement flag
    /// is force-disabled, so the no-op is provably never invoked.
    constexpr bool has_refine =
    !std::is_same_v<std::remove_cvref_t<RefineFn>, NoPrRefine>;
    const bool do_refine = ecfg.refine_with_ls && has_refine;
    
    // Guarantees that `measure` is initialised regardless of what the
    // caller did (normalised measures return 0.0 from localScore otherwise).
    measure.init_graph(G);
    
    const std::uint64_t num_nodes  = G.Size();
    const std::size_t   elite_size = std::max<std::size_t>(ecfg.elite_size, 1);
    
    auto score_of = [&](const MilanoResult& r) -> double {
        double s = 0.0;
        for (const auto& com : r.communities)
            s += measure.localScore(G, com);
        return s;
    };
    
    /// One elite entry. `id` is a stable identifier assigned at admission,
    /// monotonically increasing: it survives index reshuffling caused by
    /// replacements and keys the relinked-pairs set of the EvPR loop.
    struct EliteEntry {
        MilanoResult                result;
        double                      score;
        std::vector<std::uint64_t>  node2com; ///< Cache for the diversity computation.
        std::uint64_t               seed;     ///< Originating GRASP seed (or pair-hash).
        std::uint64_t               id;       ///< Stable identity for pair tracking.
    };
    
    std::vector<EliteEntry> elite;
    elite.reserve(elite_size);
    std::uint64_t next_id = 0;
    
    // Reusable scratch for the label-invariant diversity computation
    // (touched-reset pattern: per-call cost proportional to the communities
    // actually visited) and for the per-candidate distance vector.
    std::vector<std::uint64_t> div_overlap(num_nodes, 0);
    std::vector<std::uint64_t> div_touched;
    div_touched.reserve(256);
    std::vector<double>        dist; // dist[i] = d(candidate, elite[i])
    dist.reserve(elite_size);
    
    // ---------------------------------------------------------------------
    // try_admit: single implementation of the Aiex admission rule +
    // Resende-Werneck replacement, shared by the GRASP-candidate filtering
    // and by the EvPR loop. Returns true iff the candidate entered.
    // ---------------------------------------------------------------------
    auto try_admit = [&](const MilanoResult& cand,
                         double              cand_score,
                         std::uint64_t       cand_seed) -> bool
    {
        if (cand.communities.empty()) return false;
        
        if (elite.empty()) {
            elite.push_back({cand, cand_score,
                build_node2com(cand.communities, num_nodes),
                cand_seed, next_id++});
            return true;
        }
        
        double best_score  = -std::numeric_limits<double>::infinity();
        double worst_score =  std::numeric_limits<double>::infinity();
        for (const auto& e : elite) {
            best_score  = std::max(best_score,  e.score);
            worst_score = std::min(worst_score, e.score);
        }
        const bool pool_full = (elite.size() >= elite_size);
        
        /// Condition 1 (quality supremacy): better than the whole pool →
        /// admitted regardless of diversity.
        const bool cond1 = (cand_score > best_score);
        
        /// Quality gate of condition 2.
        if (!cond1 && pool_full && cand_score <= worst_score)
            return false;
        
        /// Distances to every member: needed by the diversity gate of
        /// condition 2 and by the most-similar replacement policy. One
        /// O(n) aligned pass per member, scratch reused, no allocation.
        dist.clear();
        for (const auto& e : elite)
            dist.push_back(aligned_symmetric_difference_ratio(
                                                              cand.communities, e.node2com, num_nodes,
                                                              div_overlap, div_touched));
        
        if (!cond1) {
            for (const double d : dist)
                if (d < ecfg.min_diversity) return false; // clone-ish: rejected
        }
        
        if (!pool_full) {
            elite.push_back({cand, cand_score,
                build_node2com(cand.communities, num_nodes),
                cand_seed, next_id++});
            return true;
        }
        
        /// Replacement (Resende & Werneck): evict the entry most similar
        /// to the entrant among those strictly worse. Under condition 1
        /// every member is worse; under condition 2 at least the worst is,
        /// so the search set is provably non-empty.
        std::size_t repl_idx = elite.size();
        double      repl_d   = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < elite.size(); ++i) {
            if (elite[i].score >= cand_score) continue;
            if (dist[i] < repl_d) { repl_d = dist[i]; repl_idx = i; }
        }
        if (repl_idx == elite.size()) return false; // defensive: nothing evictable
        
        elite[repl_idx] = {cand, cand_score,
            build_node2com(cand.communities, num_nodes),
            cand_seed, next_id++};
        return true;
    };
    
    // ---------------------------------------------------------------------
    // Phase 1: elite pool construction from the GRASP candidates.
    // ---------------------------------------------------------------------
    for (const MilanoResult& cand : candidates) {
        if (cand.communities.empty()) continue;
        (void)try_admit(cand, score_of(cand), cand.winning_seed);
    }
    
    // Empty pool after filtering: return the best raw candidate.
    if (elite.empty()) {
        return *std::max_element(
                                 candidates.begin(), candidates.end(),
                                 [&](const MilanoResult& a, const MilanoResult& b) {
                                     return score_of(a) < score_of(b);
                                 });
    }
    if (elite.size() == 1) return elite.front().result;
    
    // ---------------------------------------------------------------------
    // Incumbent: best elite member.
    // ---------------------------------------------------------------------
    MilanoResult best_overall;
    double       best_score = -std::numeric_limits<double>::infinity();
    for (const auto& e : elite) {
        if (e.score > best_score) {
            best_score   = e.score;
            best_overall = e.result;
            best_overall.winning_seed = e.seed; // pure elite solution, not from PR
        }
    }
    
    // ---------------------------------------------------------------------
    // Phase 2: Path Relinking over the elite pairs.
    //
    // Pairs are keyed by the stable ids of their (start, guide) entries in
    // a hash set, so the EvPR loop — where admissions create new pairs and
    // replacements retire old ones — never relinks the same ordered pair
    // twice. The static design (evolutionary = false) is the special case
    // of a single sweep with no re-admission.
    // ---------------------------------------------------------------------
    std::unordered_set<std::uint64_t> relinked;
    relinked.reserve(4 * elite_size * elite_size);
    auto pair_key = [](std::uint64_t a, std::uint64_t b) -> std::uint64_t {
        return (a << 32) | (b & 0xffffffffULL); // ids are small monotonic counters
    };
    
    /// Jobs of one sweep, captured as id pairs (start_id, guide_id);
    /// indices are re-resolved at execution time because admissions may
    /// reshuffle the pool mid-sweep.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> jobs;
    auto find_by_id = [&](std::uint64_t id) -> const EliteEntry* {
        for (const auto& e : elite) if (e.id == id) return &e;
        return nullptr; // replaced in the meantime: the pair is obsolete
    };
    
    const std::size_t sweeps =
    ecfg.evolutionary ? std::max<std::size_t>(ecfg.max_generations, 1) : 1;
    
    for (std::size_t sweep = 0; sweep < sweeps; ++sweep) {
        
        // Collect the not-yet-relinked ordered pairs under the direction policy.
        jobs.clear();
        for (std::size_t i = 0; i < elite.size(); ++i) {
            for (std::size_t j = i + 1; j < elite.size(); ++j) {
                // Better/worse of the unordered pair, ties broken by index
                // (deterministic given the seed list).
                const bool i_better = (elite[i].score >= elite[j].score);
                const std::size_t b = i_better ? i : j;
                const std::size_t w = i_better ? j : i;
                
                auto push_job = [&](std::size_t s, std::size_t g) {
                    const std::uint64_t key = pair_key(elite[s].id, elite[g].id);
                    if (!relinked.contains(key))
                        jobs.emplace_back(elite[s].id, elite[g].id);
                };
                switch (ecfg.direction) {
                    case PrDirection::forward:  push_job(w, b); break;
                    case PrDirection::backward: push_job(b, w); break;
                    case PrDirection::both:     push_job(i, j); push_job(j, i); break;
                }
            }
        }
        if (jobs.empty()) break; // fixed point: every live pair relinked
        
        for (const auto& [sid, gid] : jobs) {
            relinked.insert(pair_key(sid, gid));
            
            const EliteEntry* S = find_by_id(sid);
            const EliteEntry* Gd = find_by_id(gid);
            if (S == nullptr || Gd == nullptr) continue; // entry replaced mid-sweep
            
            // Local copy of the measure: complete isolation between pairs.
            MeasureType local_measure = measure;
            
            MilanoResult pr_res = path_relinking(
                                                 G, local_measure,
                                                 S->result, Gd->result,
                                                 pcfg, rng);
            
            // Pair-hash seed: identifies the PR product in the reporting.
            const std::uint64_t pair_seed =
            S->seed ^ (Gd->seed + 0x9e3779b97f4a7c15ULL
                       + (S->seed << 6) + (S->seed >> 2));
            
            // "Best only" refinement: polish the PR output with the local
            // search injected by the caller. The refined result carries its
            // own move_node_iterations; the raw PR result inherits the
            // start entry's (the PR walk itself performs no sweeps).
            if (do_refine) {
                if constexpr (has_refine) {
                    MilanoResult refined = refine(pr_res.communities, pair_seed);
                    if (!refined.communities.empty())
                        pr_res = std::move(refined);
                }
            } else {
                pr_res.move_node_iterations = S->result.move_node_iterations;
            }
            pr_res.winning_seed = pair_seed;
            
            const double pr_score = score_of(pr_res);
            
            if (pr_score > best_score) {
                best_score   = pr_score;
                best_overall = pr_res;
            }
            
            // Evolutionary design: the product competes for admission,
            // potentially creating new pairs for the next sweep.
            if (ecfg.evolutionary)
                (void)try_admit(pr_res, pr_score, pair_seed);
        }
        
        if (!ecfg.evolutionary) break;
    }
    
    return best_overall;
}

// =============================================================================
// elite_set_path_relinking — legacy wrapper
// =============================================================================

/**
 * @brief Backward-compatible overload: static design, all ordered pairs,
 *        greedy full-length PR, no refinement.
 *
 * @details Delegates to the config-based primary with
 *          `EliteConfig{elite_size, min_diversity, PrDirection::both}` and
 *          a default PrConfig. **Intentional divergence from the previous
 *          implementation**: the admission rule is upgraded to Aiex
 *          condition 1 + most-similar replacement (see the primary's
 *          documentation), fixing the regression by which a candidate
 *          better than the whole pool could be rejected for insufficient
 *          diversity. Everything else is unchanged.
 */
template <IsCommunityMeasure MeasureType>
[[nodiscard]] inline MilanoResult
elite_set_path_relinking(
                         const Graph&                     G,
                         MeasureType&                     measure,
                         const std::vector<MilanoResult>& candidates,
                         std::size_t                      elite_size    = 10,
                         double                           min_diversity = 0.1)
{
    const EliteConfig ecfg{ .elite_size    = elite_size,
            .min_diversity = min_diversity,
        .direction     = PrDirection::both };
    const PrConfig    pcfg{};
    Milano::Random    dummy_rng(0); // grpr_k == 1: never drawn from
    return elite_set_path_relinking(G, measure, candidates,
                                    ecfg, pcfg, dummy_rng);
}

} // namespace Milano
