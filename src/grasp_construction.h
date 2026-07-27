/**
 * @file grasp_construction.h
 * @brief Semi-greedy (GRASP) construction phase for the Milano algorithm.
 *
 * @details
 * This file implements the construction phase of the GRASP (Greedy Randomized
 * Adaptive Search Procedure) framework, integrated with the Milano algorithm
 * for persistence-based community detection.
 *
 * ### Algorithmic context
 * The GRASP framework (Feo & Resende, 1995; Laguna et al., 2025) iteratively
 * alternates two phases:
 *  -# **Semi-greedy construction**: generates a diversified initial solution P0
 *     by means of a Restricted Candidate List (RCL).
 *  -# **Local search**: Milano refines P0, optimising persistence until a local
 *     optimum is reached.
 *
 * The best solution over all iterations is returned as the final result.
 * Diversifying the starting points lets Milano explore different basins of
 * attraction than singleton multistart, where the only source of variation is
 * the internal shuffle of MoveNode.
 *
 * ### RCL strategy: cardinality-based (Laguna et al., 2025)
 * The literature distinguishes two families of RCL:
 *
 *  - **Value-based** (parameter alpha): every candidate with
 *    delta >= delta_max - alpha*(delta_max - delta_min) enters the RCL. Requires
 *    two passes over the neighbours: one to compute delta_max/delta_min, one to
 *    filter.
 *
 *  - **Cardinality-based** (parameter k): the RCL holds the top-k candidates by
 *    delta, with k fixed. Requires a single pass over the neighbours while
 *    maintaining a heap of size k. The cost is equivalent to a pure greedy
 *    sweep — essentially free relative to the subsequent local search.
 *
 * This file implements the **cardinality-based RCL** following the
 * recommendation of Laguna et al. (2025): the parameter `k` controls the degree
 * of randomisation. k=1 is pure greedy (deterministic); large k approaches
 * uniform selection among the positive candidates.
 *
 * The "stay singleton" option (delta = 0) is always present as a neutral
 * candidate, guaranteeing that the RCL is never empty even when every neighbour
 * yields a negative delta.
 *
 * ### Integration with Milano
 * `build_semi_greedy_partition` uses only `measure.evaluate_move` and
 * `measure.update`, both already part of the `IsCommunityMeasure` interface.
 * The weight-accumulation pattern (weights_array + touched) is identical to the
 * one used in `moveNode`, ensuring consistency and zero additional overhead.
 *
 * The result is a `Partition` ready to be passed as `initial_partition` to
 * `milano_communities`.
 *
 * ### References
 * - Hart, J.P., Shogan, A.W. (1987). Semi-greedy heuristics: an empirical
 *   study. Operations Research Letters, 6(3), 107–114.
 *   DOI:10.1016/0167-6377(87)90021-6.  (Origin of the "semi-greedy"
 *   construction later generalised by GRASP.)
 * - Feo, T.A., Resende, M.G.C. (1995). Greedy Randomized Adaptive Search
 *   Procedures. Journal of Global Optimization, 6(2), 109–133.
 *   DOI:10.1007/BF01096763.
 * - Resende, M.G.C., Ribeiro, C.C. (2016). Optimization by GRASP: Greedy
 *   Randomized Adaptive Search Procedures. Springer, New York.
 *   DOI:10.1007/978-1-4939-6530-4.
 * - Laguna, M., Martí, R., Martínez-Gavara, A., Pérez-Peló, S.,
 *   Resende, M.G.C. (2025). Greedy Randomized Adaptive Search Procedures with
 *   Path Relinking. An analytical review of designs and implementations.
 *   European Journal of Operational Research, 327(3), 717–734.
 *   DOI:10.1016/j.ejor.2025.02.022.
 *
 * ### Dependencies
 * Requires C++20. Includes `grafi.h`, `community_measure.h`, `random.h`.
 */

#pragma once

#include <vector>
#include <numeric>
#include <algorithm>
#include <limits>
#include <queue>
#include <utility>
#include "grafi.h"
#include "community_measure.h"
#include "grasp_pr_config.h"
#include "random.h"

namespace Milano {

// =============================================================================
// build_semi_greedy_partition
// =============================================================================

/**
 * @brief Builds a semi-greedy initial partition via a cardinality-based RCL
 *        (GRASP, Laguna et al. 2025).
 *
 * @details
 * Each node `u` is visited once, in random order. For every node:
 *
 *  1. **Weight accumulation** — the edges of `u` are scanned, accumulating
 *     the weight toward each neighbouring community (weights_array + touched
 *     pattern, identical to `moveNode`). Cost: O(deg(u)).
 *
 *  2. **Cardinality-based RCL construction** — a min-heap of size k is kept
 *     during the neighbour scan: for each community `c`, `evaluate_move` is
 *     called and the candidate is inserted into the heap if its delta beats
 *     the current minimum or the heap is not yet full. Cost: O(deg(u)·log k).
 *     A single pass over the neighbours — no double scan.
 *
 *  3. **Neutral candidate** — the node's own singleton community (delta = 0)
 *     is added to the RCL ONLY when no neighbouring community passes the
 *     threshold (empty heap). This guarantees a non-empty RCL without forcing
 *     a per-node chance of staying a singleton when good merges exist.
 *
 *  4. **Random selection** — one of the RCL candidates (heap + singleton) is
 *     drawn uniformly at random. Cost: O(k).
 *
 *  5. **Update** — if the node is moved, `measure.update` updates the
 *     internal structures (in_wt_, tot_str_) in O(1).
 *
 * **Total cost**: O(m · log k) for the whole partition, with a constant
 * comparable to a pure greedy sweep (small k → log k ≈ constant). In practice
 * the cost is dominated by Milano's subsequent local search.
 *
 * **Comparison with value-based RCL** (parameter alpha):
 * The value-based RCL requires two full passes over the neighbours: one to
 * compute delta_max and delta_min, one to filter the candidates. The
 * cardinality-based variant removes the first pass using a sliding-window
 * heap, reducing the construction cost by roughly 50%.
 *
 * @tparam MeasureType  Quality measure. Must satisfy `IsCommunityMeasure`.
 *                      Sequential mode only (`WeightType = double`).
 *
 * @param G        Input graph (not modified).
 * @param measure  Quality measure, already initialised with `init_graph(G)`.
 *                 Its internal structures (`in_wt_`, `tot_str_`) are modified
 *                 in place during construction via `start_level` and
 *                 subsequent `update` calls.
 * @param rcl_cfg  RCL configuration (see RclConfig).
 *                 - `cardinality`: the RCL holds the top-k candidates by
 *                   delta (excluding the neutral singleton candidate);
 *                   k=1 → pure greedy (deterministic at a fixed seed),
 *                   large k → near-uniform selection among positive
 *                   candidates. Typical values: 3–10 (Laguna et al., 2025).
 *                 - `value`: the RCL holds every candidate with
 *                   delta >= delta_max − alpha·(delta_max − delta_min);
 *                   with `alpha_random`, alpha is drawn in (0, alpha] at
 *                   every node visit. k=0 is clamped to 1.
 * @param rng      Random generator for the visit-order shuffle and the
 *                 uniform selection from the RCL.
 * @param threshold  Minimum gain to accept a candidate into the RCL
 *                 (default: 0.0). Must match the threshold `tau` used by the
 *                 subsequent call to `milano_communities`/`moveNode`,
 *                 otherwise construction may accept micro-merges that local
 *                 search cannot later undo (relevant in particular for
 *                 measures whose score is exponentially compressed for small
 *                 communities, e.g. `PersistenceModularityDensityMeasure` at
 *                 high alpha).
 *
 * @return Partition  The semi-greedily built partition, compacted (no empty
 *                    communities), ready to be passed as `initial_partition`
 *                    to `milano_communities`.
 *
 * @pre  `measure.init_graph(G)` must have been called before this function.
 *       `start_level` is invoked internally.
 *
 * @note At level 0 (original graph, no contractions) all self-loops are
 *       zero: `self_loop_u = 0.0` in every call to `evaluate_move` and
 *       `update`. If the function is used on contracted graphs (higher
 *       coarsening levels), this assumption no longer holds.
 *
 * @note The measure is modified in place. `milano_communities` correctly
 *       reinitialises it via `init_graph` + `start_level` internally, so the
 *       state left by this function does not interfere with the subsequent
 *       local search.
 *
 * @see milano_grasp_communities
 * @see IsCommunityMeasure
 */
template <IsCommunityMeasure MeasureType>
[[nodiscard]] Partition build_semi_greedy_partition(
                                                    const Graph&     G,
                                                    MeasureType&     measure,
                                                    const RclConfig& rcl_cfg,
                                                    Milano::Random&  rng,
                                                    double           threshold)
{
    const std::size_t k = (rcl_cfg.k > 0) ? rcl_cfg.k : 1; // k=0 would degenerate to all-singletons
    const std::uint64_t num_nodes = G.Size();
    if (num_nodes == 0) return {};
    
    // -------------------------------------------------------------------------
    // Initial singleton partition: every node is its own community.
    // Invariant: partition[u] holds the nodes assigned to community u.
    // During construction, emptied communities are left in place and
    // compacted at the end.
    // -------------------------------------------------------------------------
    Partition partition(num_nodes);
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        partition[u].push_back(u);
    
    // -------------------------------------------------------------------------
    // GraphContext for start_level.
    // At level 0 the degrees coincide with the original graph's Strength and
    // all self-loops are zero (no contraction applied).
    // -------------------------------------------------------------------------
    std::vector<double> node_degrees(num_nodes);
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        node_degrees[u] = G.Strength(u);
    std::vector<double> self_loops(num_nodes, 0.0);
    
    GraphContext ctx(&G, std::move(node_degrees), std::move(self_loops));
    
    /// Initialise the measure's in_wt_ and tot_str_ on the singleton partition.
    measure.start_level(ctx, partition);
    
    // -------------------------------------------------------------------------
    // node2com[u] = id of u's current community.
    // Initially node2com[u] = u (each node is its own community).
    // -------------------------------------------------------------------------
    std::vector<std::uint64_t> node2com(num_nodes);
    std::iota(node2com.begin(), node2com.end(), 0);
    
    // -------------------------------------------------------------------------
    // Structures for efficient accumulation of weights toward neighbouring
    // communities: "weights_array + touched" pattern, identical to moveNode.
    //
    // weights_array[c]: sum of edge weights from u toward community c.
    //                   Size num_nodes; initialised to 0 once and reset
    //                   selectively via `touched`.
    // touched:          List of communities touched in the current iteration.
    //                   Used for the O(deg(u)) selective reset instead of
    //                   std::fill O(num_nodes).
    // -------------------------------------------------------------------------
    std::vector<double>        weights_array(num_nodes, 0.0);
    std::vector<std::uint64_t> touched;
    touched.reserve(1024);
    
    // -------------------------------------------------------------------------
    // Random visit order of the nodes (uniform shuffle via rng).
    // A different seed per GRASP iteration → different initial partitions.
    // -------------------------------------------------------------------------
    std::vector<std::uint64_t> order(num_nodes);
    std::iota(order.begin(), order.end(), 0);
    rng.RndShuffle(order);
    
    // -------------------------------------------------------------------------
    // Auxiliary type for the cardinality-based RCL.
    //
    // The heap is a min-heap on delta: it keeps the top-k candidates with the
    // largest delta. When the heap is full and a candidate with
    // delta > heap.top().delta arrives, the minimum is evicted and the new
    // one inserted. Per-node cost: O(deg(u) · log k) with a single neighbour
    // pass.
    // -------------------------------------------------------------------------
    /// @brief (delta, community_id) pair for the cardinality-based RCL.
    struct RclEntry {
        double        delta; ///< Persistence gain as evaluated by evaluate_move.
        std::uint64_t com;   ///< Candidate community id.
        
        /// Reverse ordering: min-heap on delta (the smaller has priority).
        bool operator>(const RclEntry& o) const { return delta > o.delta; }
    };
    
    // Min-heap: std::priority_queue with greater<> exposes the minimum at the top.
    using MinHeap = std::priority_queue<RclEntry,
    std::vector<RclEntry>,
    std::greater<RclEntry>>;
    
    // -------------------------------------------------------------------------
    // Hoisted per-node scratch (HPC: no allocations inside the visiting loop).
    //  - rcl:   community ids eligible for the uniform draw (both strategies).
    //  - cands: (delta, com) pairs for the value-based filter. The value-based
    //    "second pass" runs over these already-collected candidates, i.e. over
    //    the touched communities t_u, NOT over the adjacency again: per-node
    //    extra cost O(t_u) <= O(deg u), asymptotics unchanged vs cardinality.
    // -------------------------------------------------------------------------
    std::vector<std::uint64_t> rcl;
    std::vector<RclEntry>      cands;
    rcl.reserve(64);
    cands.reserve(64);
    
    // -------------------------------------------------------------------------
    // Main loop: visit every node once, in random order.
    // -------------------------------------------------------------------------
    for (std::uint64_t u : order) {
        
        const std::uint64_t old_com    = node2com[u];
        const double        degree_u   = ctx.node_degrees[u];
        /// At level 0 there are no self-loops: self_loop_u is always 0.
        constexpr double    self_loop_u = 0.0;
        
        // ---------------------------------------------------------------------
        // Step 1: accumulate weights toward the neighbouring communities.
        // For each edge (u, v, wt): identify v's community and accumulate wt.
        // ---------------------------------------------------------------------
        for (const auto& [v, wt] : G.EdgesOf(u)) {
            const std::uint64_t c = node2com[v];
            if (weights_array[c] == 0.0)
                touched.push_back(c);
            weights_array[c] += wt;
        }
        
        /// wt_old: weight of the edges from u toward its own singleton.
        /// During construction it is always 0: u is the only member of its
        /// community, hence it has no neighbours in the same community.
        const double wt_old = weights_array[old_com];
        
        // ---------------------------------------------------------------------
        // Step 2: cardinality-based RCL construction with a size-k min-heap.
        //
        // For each community c != old_com among the neighbours:
        //   - compute delta via evaluate_move (O(1) thanks to the in_wt_ and
        //     tot_str_ aggregates maintained by measure).
        //   - insert into the heap if delta > threshold and:
        //       * the heap has fewer than k elements, or
        //       * delta > heap.top().delta (evict the current minimum).
        // Result: the heap holds the top-k candidates by delta.
        //
        // FIX: the criterion used to be `delta <= 0.0`, whereas moveNode
        // (Phase A) accepts a move only if it exceeds the configured `tau`
        // threshold (see Algorithm 1, condition "Delta - Delta* > tau" and
        // the computation of actual_threshold in main_sigolo_file.cpp). With
        // PersistenceModularityDensityMeasure at high alpha_density, the
        // density factor (s_tot/total_strength)^alpha exponentially
        // compresses the scores of small communities, producing "good" but
        // tiny deltas (e.g. 1e-7..1e-9) — below the threshold moveNode would
        // use to accept the same move. The semi-greedy construction,
        // accepting any delta>0, produced micro-merges that the subsequent
        // local search could no longer undo (it would require an opposite-sign
        // gain just as tiny, also below threshold), favouring the collapse
        // toward a few large communities observed empirically at high alpha.
        // Using the same criterion (`delta > threshold`, with threshold=0.0
        // by default for full backward compatibility) makes construction
        // consistent with what local search would accept anyway.
        // ---------------------------------------------------------------------
        MinHeap heap;
        cands.clear();
        double delta_max = -std::numeric_limits<double>::infinity();
        double delta_min =  std::numeric_limits<double>::infinity();
        const bool value_based = (rcl_cfg.strategy == RclStrategy::value);
        
        for (const std::uint64_t c : touched) {
            if (c == old_com) continue;
            
            const double wt_new = weights_array[c];
            const double delta  = measure.evaluate_move(
                                                        u, old_com, c,
                                                        degree_u, wt_old, wt_new, self_loop_u);
            
            if (delta <= threshold) continue; // non-improving candidates excluded
            
            if (value_based) {
                // Value-based RCL: collect every improving candidate and track
                // the gain range; the alpha-filter is applied below in O(t_u).
                cands.push_back({delta, c});
                delta_max = std::max(delta_max, delta);
                delta_min = std::min(delta_min, delta);
            } else if (heap.size() < k) {
                heap.push({delta, c});
            } else if (delta > heap.top().delta) {
                heap.pop();
                heap.push({delta, c});
            }
        }
        
        // ---------------------------------------------------------------------
        // Step 3: build the RCL vector from the heap contents.
        //
        // The neutral singleton candidate (stay in old_com) is added ONLY
        // when the heap is empty, i.e. when no neighbouring community yields
        // a gain above the threshold. This still guarantees a never-empty
        // RCL, but — unlike always including old_com — it no longer forces a
        // per-node 1/(k+1) probability of staying a singleton when good
        // merges exist. That uniform stay-option had injected systematic
        // fragmentation at every node, which at high alpha_density (where the
        // density factor compresses deltas and the fixed threshold blocks
        // re-merging) the local search could no longer repair, leaving GRASP
        // anchored to an over-fragmented P0 and often worse than multistart.
        // ---------------------------------------------------------------------
        rcl.clear();
        
        if (value_based) {
            if (cands.empty()) {
                // No improving candidate: keep the node as a singleton.
                rcl.push_back(old_com);
            } else {
                // alpha for this visit: fixed, or drawn in (0, alpha] when
                // alpha_random is set (randomised-parameter variant; the
                // (1 - U[0,1)) mapping makes the upper bound inclusive and
                // excludes 0, which would collapse to pure greedy).
                const double a = rcl_cfg.alpha_random
                ? rcl_cfg.alpha * (1.0 - rng.RndNext())
                : rcl_cfg.alpha;
                const double cutoff = delta_max - a * (delta_max - delta_min);
                for (const auto& e : cands)
                    if (e.delta >= cutoff) rcl.push_back(e.com);
            }
        } else if (heap.empty()) {
            // No improving candidate: keep the node as a singleton.
            rcl.push_back(old_com);
        } else {
            while (!heap.empty()) {
                rcl.push_back(heap.top().com);
                heap.pop();
            }
        }
        
        // ---------------------------------------------------------------------
        // Step 4: uniform random selection from the RCL.
        // If the RCL has a single element (the singleton) the choice is trivial.
        // ---------------------------------------------------------------------
        std::uint64_t chosen_com;
        if (rcl.size() == 1) {
            chosen_com = rcl[0];
        } else {
            const std::uint64_t idx =
            rng.RndNextInt(0, static_cast<std::uint64_t>(rcl.size() - 1));
            chosen_com = rcl[idx];
        }
        
        // ---------------------------------------------------------------------
        // Step 5: update the partition and the measure's internal structures.
        // If chosen_com == old_com the node stays a singleton: no change.
        // ---------------------------------------------------------------------
        if (chosen_com != old_com) {
            const double wt_new = weights_array[chosen_com];
            
            /// Update the measure's in_wt_ and tot_str_ in O(1).
            measure.update(u, old_com, chosen_com,
                           degree_u, wt_old, wt_new, self_loop_u, 0.0);
            
            /// Update the node→community lookup. node2com is the SINGLE source
            /// of truth during construction; `partition` is NOT maintained here.
            /// It is rebuilt from node2com in one O(N) pass after the loop (see
            /// below). This removes the O(|old_com|) cost of erasing u from a
            /// vector — up to O(N^2) overall when a community grows large during
            /// construction — and is bit-for-bit equivalent for the downstream
            /// consumer: the only difference is the intra-community node order,
            /// which milano_communities never observes (it rebuilds node2com
            /// from P0 order-independently and iterates nodes via RndShuffle).
            node2com[u] = chosen_com;
        }
        
        // ---------------------------------------------------------------------
        // Selective reset of weights_array via touched.
        // Avoids std::fill O(num_nodes): cost O(deg(u)).
        // ---------------------------------------------------------------------
        for (const std::uint64_t c : touched)
            weights_array[c] = 0.0;
        touched.clear();
    }
    
    // -------------------------------------------------------------------------
    // Rebuild the partition from node2com in a single O(N) pass, then compact.
    // `partition` still holds the initial singletons (it was passed to
    // start_level and left untouched inside the loop): we reuse its storage.
    // Bucketing by node2com[u] and compacting in ascending community-id order
    // yields the SAME communities in the SAME order as the previous incremental
    // version — only the intra-community node order differs (irrelevant, see
    // the note in Step 5).
    // -------------------------------------------------------------------------
    for (auto& com : partition)
        com.clear();
    for (std::uint64_t u = 0; u < num_nodes; ++u)
        partition[node2com[u]].push_back(u);

    Partition result;
    result.reserve(num_nodes);
    for (auto& com : partition)
        if (!com.empty())
            result.push_back(std::move(com));

    return result;
}

// ================================================================
// Legacy wrapper (cardinality-based RCL of size k)
// ================================================================

/**
 * @brief Backward-compatible overload: cardinality-based RCL of size @p k.
 *
 * @details Delegates to the RclConfig-based primary with
 *          `{RclStrategy::cardinality, k}`; identical semantics, identical
 *          random stream, bit-for-bit reproducible against the previous
 *          implementation for the same seed.
 */
template <IsCommunityMeasure MeasureType>
[[nodiscard]] Partition build_semi_greedy_partition(
                                                    const Graph&    G,
                                                    MeasureType&    measure,
                                                    std::size_t     k,
                                                    Milano::Random& rng,
                                                    double          threshold)
{
    const RclConfig cfg{ .strategy = RclStrategy::cardinality, .k = k };
    return build_semi_greedy_partition(G, measure, cfg, rng, threshold);
}

} // namespace Milano
