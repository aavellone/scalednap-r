/**
 * @file milano_algorithm.h
 * @brief Implementation of the Milano algorithm for community detection on
 *        weighted undirected graphs, based on the Louvain framework.
 *
 * @details
 * The file exposes three main components:
 *
 *  - **moveNode**: core phase of milano_communities (Phase A + Phase B).
 *    Implements two execution strategies selectable at runtime via `num_threads`:
 *      - Mode 1 — Sequential (deterministic)
 *      - Mode 2 — Hogwild! Lock-Free Asynchronous (lock-free parallelism)
 *
 *  - **milano_communities** (single seed): multi-level orchestration
 *    (hierarchical coarsening) that calls `moveNode` at every level, with the
 *    connectivity splits, so that every level is contracted only once its
 *    communities are connected and a local optimum; repeated from its own
 *    output until the partition no longer changes (fixed point: connected
 *    communities, local optimum for single-vertex moves).
 *
 *  - **milano_communities** (multiple seeds): wrapper that runs several
 *    independent restarts and returns the partition with the highest global score.
 *
 * ### Dependencies
 * Requires C++20 for: `std::atomic`, `std::thread`, `std::span`,
 * concepts (`IsCommunityMeasure`).
 *
 * @note The library features missing from the macOS SDKs in use on CRAN
 *       (`<format>`, `<source_location>`, `<ranges>`, most of `<concepts>`,
 *       `std::atomic_ref`, `fetch_add` on `std::atomic<double>`) are not used.
 *
 * ### Thread safety
 * - With `num_threads == 1`: no requirement on the measure (`WeightType = double`).
 * - With `num_threads > 1`: the measure MUST be instantiated with
 *   `WeightType = AtomicDouble` (e.g. `ModularityMeasure<AtomicDouble>`).
 *   A runtime check in `moveNode` throws `std::logic_error` otherwise.
 *
 * ### References
 *  - Niu, F., Recht, B., Ré, C., Wright, S.J. (2011). HOGWILD!: A Lock-Free
 *    Approach to Parallelizing Stochastic Gradient Descent. NIPS, 693–701.
 *    arXiv:1106.5730.  (Lock-free asynchronous update scheme used in Mode 2.)
 *  - Staudt, C.L., Meyerhenke, H. (2016). Engineering High-Performance
 *    Community Detection Heuristics for Massive Graphs. IEEE TPDS, 27(1), 171–184.
 *    arXiv:1312.1622.  (Lock-free asynchronous update scheme for community detection used in Mode 2.)
 *  - Blondel, V.D., Guillaume, J.-L., Lambiotte, R., Lefebvre, E. (2008). Fast
 *    unfolding of communities in large networks. Journal of Statistical
 *    Mechanics, P10008. DOI:10.1088/1742-5468/2008/10/P10008.  (Multi-level
 *    "Louvain" coarsening framework.)
 *  - Traag, V.A., Waltman, L., van Eck, N.J. (2019). From Louvain to Leiden:
 *    guaranteeing well-connected communities. Scientific Reports 9, 5233.
 *    DOI:10.1038/s41598-019-41695-z.  (Iteration to a fixed point, at which
 *    every vertex is locally optimally assigned; visiting only the neighbours
 *    of moved vertices; aggregating only connected communities, which Leiden
 *    obtains by a refinement phase and Milano by splitting.)
 *  - Hansen, P., Mladenović, N., Todosijević, R., Hanafi, S. (2017). Variable
 *    neighborhood search: basics and variants. EURO Journal on Computational
 *    Optimization 5(3), 423–454. DOI:10.1007/s13675-016-0075-x.  (Variable
 *    neighbourhood descent: a local optimum for several neighbourhoods; at
 *    each level, moving one node and splitting a community.)
 */

#pragma once

#include <vector>
#include <numeric>
#include <algorithm>
#include <thread>
#include <functional>
#include <atomic>
#include <span>
#include <limits>
#include "grafi.h"
#include "community_measure.h"
#include "core_random.h"
#include "core_math.h"
#include "milano_types.h"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

namespace Milano {

// =========================================================================
// DATA STRUCTURES (FlatPartition: milano_types.h)
// =========================================================================

/**
 * @brief Result returned by `moveNode` at the end of a single level.
 *
 * Holds the improvement flag, the number of sweeps and, when the partition
 * changed, the compacted node→community lookup table: the non-empty
 * communities are renumbered 0, 1, ... in increasing order of their label.
 */
struct MoveNodeResult {
    bool improvement;                       ///< `true` if the partition changed (a node moved or a community was split).
    std::uint64_t while_iterations;         ///< Number of sweeps performed in Phase A.
    std::uint64_t num_communities;          ///< Non-empty communities (set only when improvement).
    std::vector<std::uint64_t> node2com;    ///< node2com[u] = compacted community of u (set only when improvement).
    std::uint64_t split_pieces = 0;         ///< Communities created by the connectivity splits (see moveNode, @p split).
};


/**
 * @brief Raw edge used during coarsening to build the contracted graph.
 *
 * Edges are ordered lexicographically by (u, v, wt) to allow efficient merging
 * of parallel edges via `std::sort` + a linear scan (used only when the edge
 * weights are not all integers, see `detail::contract_level`).
 */
struct RawEdge {
    std::uint64_t u;  ///< Source node (always u < v after normalisation).
    std::uint64_t v;  ///< Destination node.
    double wt;        ///< Edge weight.
    
    /// @brief Lexicographic ordering by (u, v, wt), used by `std::sort`. The
    /// weight makes the order total, so the parallel edges of a pair are summed
    /// in the same order with every standard library (std::sort is not stable).
    bool operator<(const RawEdge& other) const {
        if (u != other.u) return u < other.u;
        if (v != other.v) return v < other.v;
        return wt < other.wt;
    }
};

// =========================================================================
// moveNode
// =========================================================================

namespace detail {

/// @brief Community label of node @p i: a plain read of the sequential labels.
template <class L>
[[nodiscard]] inline std::uint64_t label_of(const std::vector<L>& node2com, std::uint64_t i) noexcept {
    return node2com[i];
}
/// @brief Community label of node @p i: a relaxed load of the Hogwild! labels.
[[nodiscard]] inline std::uint64_t label_of(const std::vector<std::atomic<std::uint64_t>>& node2com,
                                            std::uint64_t i) noexcept {
    return node2com[i].load(std::memory_order_relaxed);
}
/// @brief Sets the community label of node @p i (sequential labels).
template <class L>
inline void set_label(std::vector<L>& node2com, std::uint64_t i, std::uint64_t c) noexcept {
    node2com[i] = static_cast<L>(c);
}
/// @brief Sets the community label of node @p i (Hogwild! labels: relaxed store).
inline void set_label(std::vector<std::atomic<std::uint64_t>>& node2com,
                      std::uint64_t i, std::uint64_t c) noexcept {
    node2com[i].store(c, std::memory_order_relaxed);
}

/**
 * @brief Threshold of `sweep_prefetch`, in bytes: the environment variable
 *        MILANO_PREFETCH_MIN_KB (KiB) if set, otherwise kPrefetchMinKB.
 */
inline constexpr std::uint64_t kPrefetchMinKB = 16384;
[[nodiscard]] inline std::uint64_t prefetch_min_bytes() {
    static const std::uint64_t bytes = [] {
        const char* v = std::getenv("MILANO_PREFETCH_MIN_KB");
        if (v == nullptr || *v == '\0') return kPrefetchMinKB * 1024;
        char* end = nullptr;
        const unsigned long long kb = std::strtoull(v, &end, 10);
        return (end != v) ? static_cast<std::uint64_t>(kb) * 1024 : kPrefetchMinKB * 1024;
    }();
    return bytes;
}

/**
 * @brief Whether the sequential sweep of a level prefetches (see `prefetch_ahead`).
 *
 * @details The sweep visits the vertices in random order, so nearly every read
 * goes to a random address: the vertex's row, strength, self-loop and label,
 * then the labels of its neighbours, the accumulator and the community state of
 * each neighbouring community. On a level whose arrays fit in the cache this
 * costs little and prefetching only adds work; on a larger level each read
 * waits for memory, and requesting the data of the next vertices ahead of use
 * hides most of the wait. The estimate below sums those arrays (8-byte offsets,
 * strengths, self-loops and accumulators, about 24 bytes of community state per
 * vertex, the labels and the CSR rows, 4 or 12 bytes per arc); prefetching is
 * on when it reaches `prefetch_min_bytes()`.
 */
[[nodiscard]] inline bool sweep_prefetch(const GraphContext& ctx, std::size_t label_bytes) {
    const std::uint64_t n   = ctx.graph->Size();
    const std::uint64_t nnz = ctx.graph->OffsetsData()[n];
    const std::uint64_t bytes = n * (8 + 8 + 8 + 8 + 24 + label_bytes) + nnz * ctx.graph->ArcBytes();
    return bytes >= prefetch_min_bytes();
}

/**
 * @brief Prefetches the data the sequential sweep will read for the vertices
 *        that follow position @p i of the visit order.
 *
 * @details Each kind of datum is requested at a distance that covers its
 * latency and the reads it depends on: the vertex's own data 16 vertices ahead,
 * its row of the CSR 8 ahead (its offsets have arrived by then: the first two
 * cache lines of its neighbour ids and, if stored, of its weights), the labels
 * of its neighbours 3 ahead (the row has arrived), and the accumulator and the
 * community state of each neighbouring community 1 ahead (the labels have
 * arrived). Prefetches only read memory: the sweep, hence the result, is
 * unchanged.
 */
template <class Labels, class MeasureType>
inline void prefetch_ahead(const GraphContext& ctx, const std::vector<std::uint64_t>& order,
                           std::size_t i, const Labels& node2com,
                           const std::vector<double>& weights_array, const MeasureType& measure,
                           const std::vector<std::atomic<std::uint8_t>>* affected) noexcept {
    const std::size_t size   = order.size();
    const std::uint64_t* off = ctx.graph->OffsetsData();
    const std::uint32_t* nbr = ctx.graph->NeighborsData();
    const double*        wts = ctx.graph->WeightsData();   // null without stored weights
    if (i + 16 < size) {
        const std::uint64_t v = order[i + 16];
        core::prefetch(off + v);
        core::prefetch(ctx.node_degrees.data() + v);
        core::prefetch(ctx.self_loops.data() + v);
        core::prefetch(node2com.data() + v);
        if (affected != nullptr) core::prefetch(affected->data() + v);
    }
    if (i + 8 < size) {
        const std::uint64_t v   = order[i + 8];
        const std::uint64_t b   = off[v];
        const std::uint64_t deg = off[v + 1] - b;
        core::prefetch(nbr + b);
        if (deg > 16) core::prefetch(nbr + b + 16);
        if (wts != nullptr) {
            core::prefetch(wts + b);
            if (deg > 8) core::prefetch(wts + b + 8);
        }
    }
    if (i + 3 < size) {
        const std::uint64_t v = order[i + 3];
        for (const std::uint32_t* e = nbr + off[v], *end = nbr + off[v + 1]; e != end; ++e)
            core::prefetch(node2com.data() + *e);
    }
    if (i + 1 < size) {
        const std::uint64_t v = order[i + 1];
        for (const std::uint32_t* e = nbr + off[v], *end = nbr + off[v + 1]; e != end; ++e) {
            const std::uint64_t c = node2com[*e];
            core::prefetch(weights_array.data() + c);
            if constexpr (requires { measure.prefetch_community(c); }) measure.prefetch_community(c);
        }
    }
}

/**
 * @brief Score of the level partition @p node2com, computed from scratch.
 *
 * @details The internal weight and the strength of every community are summed
 * in increasing node order, then the community values (`community_value` of the
 * measure) in increasing label order. The result depends on the labelled
 * partition only, not on the moves that produced it. moveNode uses it to stop
 * (see "Termination"): a strictly increasing sequence of these scores never
 * meets the same partition twice, and a level has finitely many. O(n + m).
 *
 * @param L Number of labels (every label is below @p L).
 */
template <class MeasureType, class Labels>
[[nodiscard]] double level_score(const GraphContext& ctx, const MeasureType& measure,
                                 const Labels& node2com, std::uint64_t L) {
    const std::uint64_t n = ctx.graph->Size();
    std::vector<double> win(L, 0.0), tot(L, 0.0);
    std::vector<std::uint8_t> used(L, 0);
    for (std::uint64_t u = 0; u < n; ++u) {
        const std::uint64_t c = label_of(node2com, u);
        used[c] = 1;
        tot[c] += ctx.node_degrees[u];
        win[c] += ctx.self_loops[u];
        for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
            if (label_of(node2com, v) == c) win[c] += wt / 2.0;
    }
    double q = 0.0;
    for (std::uint64_t c = 0; c < L; ++c)
        if (used[c] != 0) q += measure.community_value(win[c], tot[c]);
    return q;
}

/// @brief Records that community @p c lost a vertex (see `split_level`). The
///        flag is read first, so a community that loses many vertices is
///        written once (fewer invalidated cache lines in the Hogwild! mode).
inline void mark_lost(std::vector<std::atomic<std::uint8_t>>& lost, std::uint64_t c) noexcept {
    if (lost[c].load(std::memory_order_relaxed) == 0) lost[c].store(1, std::memory_order_relaxed);
}

/// @brief Scratch of `split_level`, kept across the splits of one moveNode call.
struct SplitScratch {
    std::vector<std::uint8_t>  visited;   ///< Per vertex: already in a component.
    std::vector<std::uint8_t>  first;     ///< Per label: its first component was found.
    std::vector<std::uint8_t>  used;      ///< Per label: in use (built at the first extra component).
    std::vector<std::uint8_t>  touched;   ///< Per label: community split, or one of its new pieces.
    std::vector<std::uint64_t> stack;     ///< DFS stack.
    std::vector<std::uint64_t> piece;     ///< Vertices of the current component.
};

/**
 * @brief Splits every community of the level that is not connected, in the
 *        graph of the level, into its connected components.
 *
 * @details Only the communities flagged in @p lost (a vertex left them since
 * the last check) are visited, or all of them when @p check_all: a vertex only
 * joins a community it is adjacent to, so a community that lost no vertex is
 * still connected. The vertices are scanned in increasing order. The component
 * holding the lowest vertex of a community keeps its label; every further
 * component moves, vertex by vertex in DFS order, to the lowest label with no
 * vertex, through `measure.update` (the incremental update of a move). Such a
 * label exists because the labels are at least as many as the vertices of the
 * level (see `moveNode`). The labels of the split communities and of their new
 * pieces are set in `s.touched`; @p lost is cleared. Cost: O(n + labels) plus
 * the arcs of the visited communities.
 *
 * @return The number of new communities.
 */
template <IsCommunityMeasure MeasureType, class Labels>
inline std::uint64_t split_level(const GraphContext& ctx, MeasureType& measure, Labels& node2com,
                                 std::vector<std::atomic<std::uint8_t>>& lost, bool check_all,
                                 SplitScratch& s) {
    const std::uint64_t n = ctx.graph->Size();
    const std::uint64_t L = lost.size();
    bool any = check_all;
    for (std::uint64_t c = 0; c < L && !any; ++c) any = lost[c].load(std::memory_order_relaxed) != 0;
    if (!any) return 0;

    s.visited.assign(n, 0);
    s.first.assign(L, 0);
    s.touched.assign(L, 0);
    s.used.clear();
    std::uint64_t pieces = 0, next_free = 0;
    for (std::uint64_t u = 0; u < n; ++u) {
        if (s.visited[u] != 0) continue;
        const std::uint64_t c = label_of(node2com, u);
        if (!check_all && lost[c].load(std::memory_order_relaxed) == 0) continue;

        // The component of u inside community c.
        s.piece.clear();
        s.stack.push_back(u);
        s.visited[u] = 1;
        while (!s.stack.empty()) {
            const std::uint64_t x = s.stack.back();
            s.stack.pop_back();
            s.piece.push_back(x);
            for (const auto& [y, wt] : ctx.graph->EdgesOf(x)) {
                (void)wt;
                if (s.visited[y] == 0 && label_of(node2com, y) == c) {
                    s.visited[y] = 1;
                    s.stack.push_back(y);
                }
            }
        }
        if (s.first[c] == 0) { s.first[c] = 1; continue; }   // lowest vertex of c: keeps c

        // A further component of c: it moves to the lowest free label.
        if (s.used.empty()) {
            s.used.assign(L, 0);
            for (std::uint64_t v = 0; v < n; ++v) s.used[label_of(node2com, v)] = 1;
        }
        while (s.used[next_free] != 0) ++next_free;
        const std::uint64_t to = next_free;
        s.used[to] = 1;
        for (const std::uint64_t w : s.piece) {
            // Weights toward c and toward the piece, as moveNode sums them.
            double wt_old = 0.0, wt_new = 0.0;
            for (const auto& [y, wt] : ctx.graph->EdgesOf(w)) {
                const std::uint64_t cy = label_of(node2com, y);
                if (cy == c) wt_old += wt;
                else if (cy == to) wt_new += wt;
            }
            set_label(node2com, w, to);
            measure.update(w, c, to, ctx.node_degrees[w], wt_old, wt_new, ctx.self_loops[w], 0.0);
        }
        s.touched[c]  = 1;
        s.touched[to] = 1;
        ++pieces;
    }
    for (std::uint64_t c = 0; c < L; ++c) lost[c].store(0, std::memory_order_relaxed);
    return pieces;
}

/// @brief Flags for the next sweep the vertices of the communities set in
///        @p touched (see `split_level`) and all their neighbours.
template <class Labels>
inline void seed_after_split(const GraphContext& ctx, const Labels& node2com,
                             const std::vector<std::uint8_t>& touched,
                             std::vector<std::atomic<std::uint8_t>>& affected) {
    const std::uint64_t n = ctx.graph->Size();
    for (std::uint64_t u = 0; u < n; ++u) {
        if (touched[label_of(node2com, u)] == 0) continue;
        affected[u].store(1, std::memory_order_relaxed);
        for (const auto& [v, wt] : ctx.graph->EdgesOf(u)) {
            (void)wt;
            affected[v].store(1, std::memory_order_relaxed);
        }
    }
}

/**
 * @brief Body of `moveNode` for one representation of the node -> community
 *        labels: relaxed 64-bit atomics in the Hogwild! mode, plain 32-bit
 *        integers in the sequential mode (64-bit if the labels do not fit).
 *        The sequential labels halve the memory of the most read array of the
 *        sweep; the values, hence the results, are the same.
 */
template <IsCommunityMeasure MeasureType, class Part, class Labels>
inline MoveNodeResult move_node_impl(
                               const GraphContext& ctx,
                               MeasureType& measure,
                               const Part& inner_partition,
                               double threshold,
                               std::uint64_t max_level,
                               core::Random& rng,
                               [[maybe_unused]] std::size_t num_threads,
                               [[maybe_unused]] std::size_t chunk_size,
                               bool prune,
                               bool split,
                               bool check_all,
                               bool exact_sums,
                               double tie_factor,
                               Labels& node2com)
{
    constexpr bool hogwild = std::is_same_v<Labels, std::vector<std::atomic<std::uint64_t>>>;
    std::uint64_t num_nodes = ctx.graph->Size();

    // Initial labels from the starting partition (nodes it does not cover keep 0).
    for (size_t c = 0; c < inner_partition.size(); ++c) {
        for (auto u : inner_partition[c]) {
            if (u < num_nodes) set_label(node2com, u, c);
        }
    }
    
    // Initialise the measure's internal structures for this level
    // (e.g. Stot_, in_wt_, tot_str_). The sequential labels just built are
    // passed along when the measure takes them, so it does not rebuild them.
    if constexpr (!hogwild && requires { measure.start_level(ctx, inner_partition, node2com); })
        measure.start_level(ctx, inner_partition, node2com);
    else
        measure.start_level(ctx, inner_partition);
    
    bool improvement = false;
    int nb_moves = 1;           ///< Forces at least a first sweep.
    std::uint64_t while_iterations = 0;
    
    // Vector of node indices: reshuffled at every sweep (with pruning the
    // sweeps visit pruned_order instead, so it is not needed).
    std::vector<std::uint64_t> shuffled_nodes(prune ? 0 : num_nodes);
    std::iota(shuffled_nodes.begin(), shuffled_nodes.end(), 0);
    
    // Support structures for the sequential mode, allocated once and reused
    // across sweeps via the "touched-reset" pattern
    // (avoids std::fill O(N) at every node).
    std::vector<double> weights_array(hogwild ? 0 : num_nodes, 0.0);
    std::vector<std::uint64_t> touched;
    touched.reserve(1024);

    // Hogwild!: the same scratch, one per thread, allocated once for all the
    // sweeps of the level (each worker leaves its array all zero, see below).
    struct ThreadScratch { std::vector<double> weights; std::vector<std::uint64_t> touched; };
    std::vector<ThreadScratch> thread_scratch(hogwild ? num_threads : 0);

    // Vertex pruning (see @p prune): one flag per node, atomic because the
    // Hogwild! workers set and clear them concurrently (relaxed: a lost or late
    // flag only changes which nodes the next sweep visits). Allocated only when
    // pruning is on, so the default path pays nothing.
    std::vector<std::atomic<std::uint8_t>> affected;
    std::vector<std::uint64_t> pruned_order;
    if (prune) {
        affected = std::vector<std::atomic<std::uint8_t>>(num_nodes);
        for (auto& flag : affected) flag.store(1, std::memory_order_relaxed);
        pruned_order.reserve(num_nodes);
    }

    // Connectivity (see @p split): lost[c] is set when a vertex leaves
    // community c, so that only those communities are checked. After a split
    // the sweeps visit only the flagged vertices (pruning turns on if it was
    // off) and, in the Hogwild! mode, run on one thread, as they do from the
    // start when the ties are rejected (see @p tie_factor).
    std::vector<std::atomic<std::uint8_t>> lost(split ? inner_partition.size() : 0);
    SplitScratch split_scratch;
    bool check_all_now = check_all;
    bool pruning       = prune;
    [[maybe_unused]] bool one_worker = tie_factor > 0.0;   // read only in the Hogwild! mode
    std::uint64_t split_pieces = 0;

    // Termination (see moveNode, "Termination"): the score recomputed from
    // scratch (level_score, a function of the partition alone) must strictly
    // increase from one check to the next. Checks: after every split and, with
    // non-integer weights or in the Hogwild! mode (whose stale reads can accept
    // a move that lowers the score), after the sweeps 2, 4, 8, ... that moved
    // something (so their cost grows with the logarithm of the sweeps).
    const std::uint64_t num_labels = inner_partition.size();
    const bool check_sweeps = hogwild || !exact_sums;
    double check_score = -std::numeric_limits<double>::infinity();
    std::uint64_t moving_sweeps = 0, next_check = 2;

    // =====================================================================
    // PHASE A: Local Optimum Search (with the connectivity splits)
    // =====================================================================
    for (;;) {
        while (nb_moves > 0) {
            if (max_level > 0 && while_iterations >= max_level) break;
            if (pruning) {
                // Nodes to visit in this sweep: the flagged ones, in index order
                // (cache-friendly scan). The first sweep collects every node.
                pruned_order.clear();
                for (std::uint64_t u = 0; u < num_nodes; ++u)
                    if (affected[u].load(std::memory_order_relaxed)) pruned_order.push_back(u);
                if (pruned_order.empty()) break;
            }
            while_iterations++;
            nb_moves = 0;

            // Random visit order: reduces dependence on the initial order and
            // improves the quality of the final partition.
            if (pruning) rng.Shuffle(pruned_order);
            else       rng.Shuffle(shuffled_nodes);
            const std::vector<std::uint64_t>& order = pruning ? pruned_order : shuffled_nodes;
            const std::size_t order_size = order.size();

            if constexpr (hogwild) {
                // =============================================================
                // MODE 2: HOGWILD! LOCK-FREE ASYNCHRONOUS
                //
                // The name comes from the 2011 paper (Niu, Recht, Ré, Wright —
                // "HOGWILD!: A Lock-Free Approach to Parallelizing Stochastic
                // Gradient Descent"). "To go hogwild" means to act wildly and
                // without control — which is exactly what happens here: threads
                // read and write without any explicit synchronisation, knowingly
                // accepting that some reads are "stale".
                //
                // WHY IT WORKS:
                // On sparse problems the probability that two threads collide on
                // the same cell at the same instant is low. In our case: two
                // threads modifying node2com[u] for the same node u at the same
                // time is rare because each thread works on a distinct chunk.
                // When it happens, one of the two updates "wins" — acceptable
                // because the goal is a local optimum, not an exact result.
                //
                // Threads atomically grab blocks of CHUNK_SIZE nodes via
                // fetch_add on current_chunk. Writes to node2com and to the
                // measure use memory_order_relaxed: a thread may read a node2com
                // already modified by another, or not see it yet. This
                // introduces non-determinism even at a fixed seed.
                //
                // Each thread keeps a local weights_array and touched to avoid
                // false sharing and cache thrashing across cores.
                //
                // CHUNK_SIZE sets the granularity of the work-stealing:
                // - Too small → high contention on current_chunk.
                // - Too large → load imbalance across threads.
                // The automatic value (num_nodes / threads*4) balances the two.
                //
                // COMPARISON WITH THE SEQUENTIAL MODE:
                //
                //  Aspect               | Sequential       | Hogwild!
                //  ---------------------|------------------|-------------------
                //  Synchronisation      | None             | None
                //  Stale reads          | Impossible       | Accepted
                //  Determinism          | Yes              | No
                //  Convergence          | Monotone         | Approximate
                //  Overhead             | Minimal          | Near zero
                //  Multi-core scaling   | No               | Near linear
                // =============================================================
                std::atomic<std::size_t> current_chunk{0};
                // Without pruning order_size == num_nodes (unchanged chunking).
                const std::size_t CHUNK_SIZE = (chunk_size > 0)
                ? chunk_size
                : std::max(std::size_t{1},
                           order_size / (num_threads * std::size_t{4}));
            
                std::atomic<int>  local_nb_moves{0};
                std::atomic<bool> local_improvement{false};
            
                auto worker = [&](std::size_t t) {
                    // Each thread has its own weights_array and touched:
                    // avoids false sharing and allows the touched-reset pattern
                    // without interference between threads. They persist across
                    // the sweeps of the level (thread_scratch), all zero between
                    // vertices thanks to the touched-reset.
                    std::vector<double>&        weights_array = thread_scratch[t].weights;
                    std::vector<std::uint64_t>& touched       = thread_scratch[t].touched;
                    if (weights_array.size() != num_nodes) {
                        weights_array.assign(num_nodes, 0.0);
                        touched.reserve(1024);
                    }
                
                    while (true) {
                        // Atomically grab the next block of nodes.
                        std::size_t start = current_chunk.fetch_add(CHUNK_SIZE, std::memory_order_relaxed);
                        if (start >= order_size) break;
                        std::size_t end = std::min(start + CHUNK_SIZE, order_size);

                        int thread_moves = 0;

                        for (std::size_t i = start; i < end; ++i) {
                            std::uint64_t u       = order[i];
                            if (pruning) affected[u].store(0, std::memory_order_relaxed);
                            std::uint64_t old_com = label_of(node2com, u);
                            std::uint64_t best_com = old_com;
                        
                            double best_gain   = 0.0, best_wt_new = 0.0;
                            double degree      = ctx.node_degrees[u];
                        
                            // Accumulate the edge weight toward each neighbouring community.
                            // Touched-reset pattern: update only the used cells,
                            // then zero them without scanning the whole array.
                            for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                                std::uint64_t nbr_com = label_of(node2com, nbr);
                                if (weights_array[nbr_com] == 0.0) touched.push_back(nbr_com);
                                weights_array[nbr_com] += wt;
                            }
                        
                            double wt_old = weights_array[old_com];
                        
                            // Evaluate the gain of moving to each neighbouring community
                            // (source-side terms computed once per vertex, see VertexMoveGain).
                            VertexMoveGain gain_of(measure, u, old_com, degree, wt_old, ctx.self_loops[u]);
                            for (std::uint64_t nbr_com : touched) {
                                if (nbr_com == old_com) continue;
                                double wt_new = weights_array[nbr_com];
                                double gain   = gain_of(nbr_com, wt_new);
                            
                                if (gain - best_gain > threshold) {
                                    // Ties rejected: the gain must exceed its own rounding error.
                                    if (tie_factor > 0.0
                                        && !(gain > tie_factor * measure.gain_error(old_com, nbr_com, degree))) continue;
                                    best_com    = nbr_com;
                                    best_gain   = gain;
                                    best_wt_new = wt_new;
                                }
                            }
                        
                            // Selective reset: O(neighbours) instead of O(N).
                            for (std::uint64_t com : touched) weights_array[com] = 0.0;
                            touched.clear();
                        
                            if (best_com != old_com) {
                                // Relaxed update: no memory barrier. Other threads
                                // may read the old value of node2com[u] for a short
                                // period.
                                set_label(node2com, u, best_com);
                                measure.update(u, old_com, best_com, degree,
                                               wt_old, best_wt_new, ctx.self_loops[u], best_gain);
                                thread_moves++;
                                if (split) mark_lost(lost, old_com);
                                if (pruning) {
                                    for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                                        (void)wt;
                                        if (label_of(node2com, nbr) != best_com)
                                            affected[nbr].store(1, std::memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    
                        // Atomic accumulation of the current thread's moves.
                        local_nb_moves.fetch_add(thread_moves, std::memory_order_relaxed);
                        if (thread_moves > 0) local_improvement.store(true, std::memory_order_relaxed);
                    }
                };
            
                // Launch the threads and wait for all of them to finish. After a
                // split, or when the ties are rejected, one worker runs in this
                // thread: it is the only writer, so
                // every move sees the current state and raises the score, as in
                // the sequential mode (the sweeps then visit few vertices).
                if (one_worker) {
                    worker(0);
                } else {
                    std::vector<std::thread> threads;
                    threads.reserve(num_threads);
                    for (std::size_t t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
                    for (auto& t : threads) t.join();
                }
            
                nb_moves = local_nb_moves.load(std::memory_order_relaxed);
                if (local_improvement.load(std::memory_order_relaxed)) improvement = true;
            
            } else {
                // =============================================================
                // MODE 1: SEQUENTIAL
                //
                // Nodes are processed one at a time in the random order produced
                // by Shuffle. Every update to node2com and to the measure is
                // immediately visible to the subsequent nodes in the same sweep:
                // convergence is strictly monotone.
                //
                // weights_array and touched are allocated once before the outer
                // while loop and reused across sweeps via the touched-reset
                // pattern, eliminating any O(N) reallocation.
                //
                // A single thread reads and writes node2com here, so the labels
                // are plain integers (32-bit when they fit, see moveNode).
                //
                // On a level too large for the cache the data of the next
                // vertices are prefetched (see sweep_prefetch / prefetch_ahead).
                // =============================================================
                const bool prefetch = sweep_prefetch(ctx, sizeof(typename Labels::value_type));
                for (std::size_t oi = 0; oi < order_size; ++oi) {
                    const std::uint64_t u = order[oi];
                    if (prefetch)
                        prefetch_ahead(ctx, order, oi, node2com, weights_array, measure,
                                       pruning ? &affected : nullptr);
                    if (pruning) affected[u].store(0, std::memory_order_relaxed);
                    std::uint64_t old_com  = label_of(node2com, u);
                    std::uint64_t best_com = old_com;
                
                    double best_gain   = 0.0, best_wt_new = 0.0;
                    double degree      = ctx.node_degrees[u];
                
                    // Accumulate the edge weight toward each neighbouring community.
                    for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                        std::uint64_t nbr_com = label_of(node2com, nbr);
                        if (weights_array[nbr_com] == 0.0) touched.push_back(nbr_com);
                        weights_array[nbr_com] += wt;
                    }
                
                    double wt_old = weights_array[old_com];
                
                    // Evaluate the gain toward each distinct neighbouring community
                    // (source-side terms computed once per vertex, see VertexMoveGain).
                    VertexMoveGain gain_of(measure, u, old_com, degree, wt_old, ctx.self_loops[u]);
                    for (std::uint64_t nbr_com : touched) {
                        if (nbr_com == old_com) continue;
                        double wt_new = weights_array[nbr_com];
                        double gain   = gain_of(nbr_com, wt_new);
                    
                        if (gain - best_gain > threshold) {
                            // Ties rejected: the gain must exceed its own rounding error.
                            if (tie_factor > 0.0
                                && !(gain > tie_factor * measure.gain_error(old_com, nbr_com, degree))) continue;
                            best_com    = nbr_com;
                            best_gain   = gain;
                            best_wt_new = wt_new;
                        }
                    }
                
                    // Selective reset: update only the cells used by this node.
                    for (std::uint64_t com : touched) weights_array[com] = 0.0;
                    touched.clear();
                
                    if (best_com != old_com) {
                        // In sequential mode the update is immediately visible to
                        // the next node in the same sweep.
                        set_label(node2com, u, best_com);
                        measure.update(u, old_com, best_com, degree,
                                       wt_old, best_wt_new, ctx.self_loops[u], best_gain);
                        improvement = true;
                        nb_moves++;
                        if (split) mark_lost(lost, old_com);
                        if (pruning) {
                            for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                                (void)wt;
                                if (label_of(node2com, nbr) != best_com)
                                    affected[nbr].store(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
            }

            // Non-integer weights, or Hogwild!: at the checks, another sweep
            // only if the score has strictly increased (the stopping rule of
            // Louvain, with no threshold).
            if (check_sweeps && nb_moves > 0 && ++moving_sweeps == next_check) {
                next_check *= 2;
                const double score = level_score(ctx, measure, node2com, num_labels);
                if (!(score > check_score)) break;
                check_score = score;
            }
        } // end of the sweeps

        // -----------------------------------------------------------------
        // Connectivity (see @p split): the communities that are no longer
        // connected are split into their components; then the sweeps
        // resume from the vertices of the split communities and their
        // neighbours, until a check splits nothing (or the sweeps reach
        // max_level).
        // -----------------------------------------------------------------
        if (!split) break;
        const std::uint64_t pieces = split_level(ctx, measure, node2com, lost, check_all_now, split_scratch);
        check_all_now = false;
        if (pieces == 0) break;
        improvement = true;
        split_pieces += pieces;
        // The partition after each split must score strictly more than after
        // the previous one; otherwise stop here (the partition is connected).
        {
            const double score = level_score(ctx, measure, node2com, num_labels);
            if (!(score > check_score)) break;
            check_score = score;
        }
        if (max_level > 0 && while_iterations >= max_level) break;
        if (!pruning) {
            affected = std::vector<std::atomic<std::uint8_t>>(num_nodes);   // all zero
            pruned_order.reserve(num_nodes);
            pruning = true;
        }
        seed_after_split(ctx, node2com, split_scratch.touched, affected);
        one_worker = true;
        nb_moves   = 1;
    } // end of Phase A
    
    // =====================================================================
    // PHASE B: O(N) compaction of the labels
    //
    // Labels lie in [0, L), L = number of starting communities. If a node
    // moved, the non-empty labels are renumbered 0, 1, ... in increasing
    // order (the order in which the former list-of-lists compaction kept
    // them), and node2com is rewritten with the new numbers. Without moves
    // the caller keeps its partition, so nothing is computed.
    // =====================================================================
    MoveNodeResult result{improvement, while_iterations, 0, {}};
    result.split_pieces = split_pieces;
    if (improvement) {
        const std::uint64_t L = inner_partition.size();
        std::vector<std::uint64_t> remap(L, 0);
        for (std::uint64_t u = 0; u < num_nodes; ++u) remap[label_of(node2com, u)] = 1;
        std::uint64_t k = 0;
        for (std::uint64_t c = 0; c < L; ++c)
            if (remap[c] != 0) remap[c] = k++;
        result.node2com.resize(num_nodes);
        for (std::uint64_t u = 0; u < num_nodes; ++u)
            result.node2com[u] = remap[label_of(node2com, u)];
        result.num_communities = k;
    }
    return result;
}

} // namespace detail

/**
 * @brief Core phase of milano_communities: local search for the community optimum.
 *
 * @details
 * Runs the move-node phase of the Milano framework on a single graph level
 * (possibly contracted). The function is split into two phases:
 *
 * ---
 * ### Phase A — Local Optimum Search
 *
 * For every sweep, the nodes are visited in random order (`Shuffle`). For
 * each node `u`, the gains of moving it to every neighbouring community are
 * computed and the node is moved to the one with the maximum gain (if it
 * exceeds `threshold`). The loop repeats until there are no more improvements
 * or the `max_level` number of sweeps is reached.
 *
 * **Mode 1 — Sequential** (`num_threads == 1`):
 *
 * Nodes are processed one at a time in the order produced by `Shuffle`.
 * Every update to `node2com` and to the measure is immediately visible to the
 * subsequent nodes in the same sweep: convergence is strictly monotone and
 * the behaviour is fully deterministic at a fixed seed.
 *
 * - **Pros**: full determinism, guaranteed monotone convergence, no
 *   synchronisation overhead, excellent cache locality on `weights_array`
 *   (reused across nodes without reallocation).
 * - **Cons**: does not exploit multi-core CPUs; on very large graphs the
 *   running time scales linearly with the number of nodes.
 *
 * **Mode 2 — Hogwild! Lock-Free Asynchronous** (`num_threads > 1`):
 *
 * Threads atomically grab blocks of nodes (`CHUNK_SIZE`) from `current_chunk`
 * and process them in parallel without any explicit synchronisation between
 * threads. Writes to `node2com` and to the measure use `memory_order_relaxed`:
 * a thread may read a `node2com` state already modified by another, or not see
 * it yet. This introduces non-determinism even at a fixed seed.
 *
 * Each thread keeps its own local `weights_array` and `touched` to avoid false
 * sharing and cache thrashing across cores.
 *
 * `CHUNK_SIZE` is computed automatically as
 * `max(1, num_nodes / (num_threads * 4))` when not provided, so as to create
 * ~4 chunks per thread and balance the load dynamically.
 *
 * - **Pros**: near-linear scalability on large graphs with many cores; no
 *   locks, no barriers, minimal coordination overhead.
 * - **Cons**: non-deterministic (even at a fixed seed); possible intra-sweep
 *   micro-regressions due to stale reads of `node2com`; mandatorily requires
 *   `WeightType = AtomicDouble` on the measure (checked at runtime via
 *   `std::logic_error`).
 *
 * ---
 * ### Phase B — O(N) compaction of the labels
 *
 * If a node moved, the communities left empty are dropped and the others are
 * renumbered contiguously in increasing order of their starting index; the
 * result is the compacted `node2com`, from which the caller rebuilds the
 * partitions (see `run_levels`).
 *
 * @tparam MeasureType  Quality-measure type. Must satisfy the
 *                      `IsCommunityMeasure` concept. With `num_threads > 1`
 *                      it must expose `is_parallel_safe == true`.
 *
 * @param ctx                  Graph context: pointer to the current graph,
 *                             node degrees and self-loops.
 * @param measure              Quality-measure instance (modified in place via
 *                             `start_level` and `update`).
 * @param inner_partition      Starting partition of the nodes of this level
 *                             (a `FlatPartition`, or any type with the same
 *                             `size()` / `operator[]` interface).
 * @param threshold            Minimum gain to accept a move. A higher value
 *                             reduces the number of moves but speeds up
 *                             convergence.
 * @param max_level            Maximum number of sweeps (0 = unlimited).
 * @param rng                  Random number generator for `Shuffle`.
 * @param num_threads          Number of inner threads.
 *                             - `1`  → Sequential mode.
 *                             - `>1` → Hogwild! Lock-Free mode.
 * @param chunk_size           Block size of nodes per thread in parallel mode.
 *                             `0` = automatic
 *                             (`max(1, num_visited / (num_threads * 4))`).
 * @param prune                Vertex pruning (used by the refinement iterations
 *                             of `milano_communities`, never by its first
 *                             iteration). Every node starts flagged, so the
 *                             first sweep visits all of them; a visited node is
 *                             unflagged, and a node that moves flags its
 *                             neighbours outside its new community. Each later
 *                             sweep visits only the flagged nodes (collected by
 *                             a linear scan, then shuffled), so its cost follows
 *                             the moves instead of the graph size. Phase A stops
 *                             when a sweep moves no node. Default `false`: every
 *                             sweep visits all nodes (unchanged behaviour).
 * @param split                Connectivity (used by `milano_communities` at
 *                             every level). When the sweeps stop, every
 *                             community that is no longer connected in the
 *                             graph of the level is split into its connected
 *                             components (see `detail::split_level`; only the
 *                             communities that lost a vertex are checked). If
 *                             something was split, the sweeps resume with
 *                             pruning from the vertices of the split
 *                             communities and their neighbours, and the check
 *                             is repeated: the call ends when a check splits
 *                             nothing (or the sweeps reach @p max_level, after
 *                             a check). So the communities returned are
 *                             connected, and without @p max_level they are a
 *                             local optimum for moving one vertex. In the
 *                             Hogwild! mode the sweeps after a split run on one
 *                             thread, so each of their moves raises the score.
 *                             Requires labels for every vertex: @p
 *                             inner_partition has at least as many communities,
 *                             empty ones included, as the level has vertices.
 *                             Default `false`: no check (unchanged behaviour).
 * @param check_all            With @p split: the first check visits every
 *                             community, for a starting partition that may not
 *                             be connected. Default `false`.
 * @param exact_sums           Whether the weights are integers (see
 *                             `exact_weight_sums`): then the accumulators are
 *                             exact and the sequential sweeps need no check.
 *                             Default `false`: after the sweeps 2, 4, 8, ...
 *                             that moved something the sweeps go on only if
 *                             the score recomputed from scratch increased
 *                             (always so in the Hogwild! mode).
 * @param tie_factor           If > 0 the ties are rejected: a move must gain
 *                             more than @p tie_factor times the rounding error
 *                             of its gain (`gain_error` of the measure), and
 *                             the sweeps run on one thread, so that with
 *                             integer weights every move truly raises the
 *                             score. Default 0: a positive computed gain is
 *                             enough, and may be a tie seen as positive by
 *                             rounding (see `milano_communities`, "Termination").
 *
 * @return MoveNodeResult  Improvement flag (a node moved or a community was
 *                         split), sweep counter, number of split pieces and,
 *                         on a change, the compacted node2com and community
 *                         count.
 *
 * @throws std::logic_error  If `num_threads > 1` and `MeasureType::is_parallel_safe == false`,
 *                           or if @p split is set and @p inner_partition has
 *                           fewer communities than the level has vertices.
 */
template <IsCommunityMeasure MeasureType, class Part>
inline MoveNodeResult moveNode(
                               const GraphContext& ctx,
                               MeasureType& measure,
                               const Part& inner_partition,
                               double threshold,
                               std::uint64_t max_level,
                               core::Random& rng,
                               std::size_t num_threads = 1,
                               std::size_t chunk_size = 0,
                               bool prune = false,
                               bool split = false,
                               bool check_all = false,
                               bool exact_sums = false,
                               double tie_factor = 0.0)
{
    // Contract check: the parallel mode requires AtomicDouble.
    if (num_threads > 1 && !MeasureType::is_parallel_safe) {
        throw std::logic_error(
                               "[Milano] moveNode: parallel mode (num_threads > 1) requires "
                               "WeightType = AtomicDouble. Use e.g. ModularityMeasure<AtomicDouble>.");
    }

    const std::uint64_t num_nodes = ctx.graph->Size();

    // The connectivity split moves the extra components to free labels.
    if (split && inner_partition.size() < num_nodes) {
        throw std::logic_error(
                               "[Milano] moveNode: split requires at least one label per vertex "
                               "(pad the starting partition with empty communities).");
    }

    // Hogwild!: labels read and written concurrently, so relaxed 64-bit atomics.
    if (num_threads > 1) {
        std::vector<std::atomic<std::uint64_t>> node2com(num_nodes);
        return detail::move_node_impl(ctx, measure, inner_partition, threshold, max_level, rng,
                                      num_threads, chunk_size, prune, split, check_all, exact_sums, tie_factor, node2com);
    }
    // Sequential: plain labels, 32-bit whenever every label (< number of
    // starting communities) fits.
    if (inner_partition.size() <= (std::uint64_t{1} << 32)) {
        std::vector<std::uint32_t> node2com(num_nodes, 0);
        return detail::move_node_impl(ctx, measure, inner_partition, threshold, max_level, rng,
                                      num_threads, chunk_size, prune, split, check_all, exact_sums, tie_factor, node2com);
    }
    std::vector<std::uint64_t> node2com(num_nodes, 0);
    return detail::move_node_impl(ctx, measure, inner_partition, threshold, max_level, rng,
                                  num_threads, chunk_size, prune, split, check_all, exact_sums, tie_factor, node2com);
}

// =========================================================================
// split_disconnected — connectivity-repair post-processing
// =========================================================================

namespace detail {

/// @brief Body of `split_disconnected`, with labels of type @p L: a node's label
///        is its community, and becomes DONE once the node is visited (one array
///        instead of a label array and a visited array).
template <class L>
inline FlatPartition split_disconnected_impl(const Graph& G, const FlatPartition& partition) {
    const std::uint64_t n = G.Size();

    // label[u] = index of the community that owns u; DONE = visited, or not
    // assigned (defensive: keeps the intra-community membership test robust
    // even if the input does not cover every vertex). A community index never
    // equals DONE (the caller picks L so that it fits below DONE), so the test
    // label[v] == com_id means "not visited and in the same community".
    constexpr L DONE = std::numeric_limits<L>::max();
    std::vector<L> label(n, DONE);
    for (std::uint64_t c = 0; c < partition.size(); ++c)
        for (std::uint64_t u : partition[c])
            if (u < n) label[u] = static_cast<L>(c);

    FlatPartition result;
    result.offsets.reserve(partition.size() + 1);
    result.nodes.reserve(partition.nodes.size());

    std::vector<std::uint64_t> stack;   // Explicit DFS stack (no recursion).

    for (std::uint64_t c = 0; c < partition.size(); ++c) {
        // Each still-unvisited node of this community seeds one connected
        // component of the subgraph it induces on G.
        for (std::uint64_t seed : partition[c]) {
            if (seed >= n || label[seed] == DONE) continue;

            const L com_id = label[seed];

            stack.push_back(seed);
            label[seed] = DONE;
            while (!stack.empty()) {
                std::uint64_t u = stack.back();
                stack.pop_back();
                result.nodes.push_back(u);
                for (const auto& [v, w] : G.EdgesOf(u)) {
                    (void)w;
                    // Follow intra-community edges only.
                    if (label[v] == com_id) {
                        label[v] = DONE;
                        stack.push_back(v);
                    }
                }
            }
            result.offsets.push_back(result.nodes.size());   // end of this component
        }
    }
    return result;
}

} // namespace detail

/**
 * @brief Splits every internally-disconnected community into its connected
 *        components (connectivity repair of the final partition).
 *
 * @details
 * After the multi-level coarsening, a returned community may be internally
 * disconnected: a super-node fuses vertices that are no longer joined by any
 * path inside the community. This is the well-known Louvain-style artifact and
 * it is independent of @f$\alpha@f$. This pass rewrites each such community as
 * the connected components of the subgraph it induces on @p G.
 *
 * The traversal is an iterative DFS restricted to intra-community edges: a
 * `node2com` label array turns the "same community?" membership test into O(1),
 * so no induced subgraph is ever materialised. Every vertex is discovered once
 * and every arc is scanned once from each endpoint, hence the total cost is
 * @f$O(n+m)@f$ (one linear pass, of the same order as a single MoveNode sweep)
 * with @f$O(n)@f$ auxiliary memory.
 *
 * Correctness note: for @f$\alpha\in[0,1]@f$ splitting a disconnected community
 * never decreases @f$\sum_c \sNAP_\alpha(c)@f$ (fusing two internally
 * disconnected parts is non-improving, cf. the merging proposition with
 * @f$w_{\text{between}}=0@f$), so this step can only keep or raise the score.
 *
 * @param G          Input graph (original-node domain; not modified).
 * @param partition  Partition to repair (original node IDs). Assumed to be a
 *                   valid partition of a subset of @c [0, G.Size()).
 * @return The repaired partition: every community is replaced by its connected
 *         components, each listed in DFS order (an already-connected community
 *         stays one block; the components of a community appear consecutively,
 *         in first-seen order).
 */
inline FlatPartition split_disconnected(const Graph& G, const FlatPartition& partition) {
    // 32-bit labels whenever every community index fits below the DONE mark:
    // half the memory of the array read at every edge. Same result.
    if (partition.size() < std::numeric_limits<std::uint32_t>::max())
        return detail::split_disconnected_impl<std::uint32_t>(G, partition);
    return detail::split_disconnected_impl<std::uint64_t>(G, partition);
}

/// @brief `split_disconnected` on a list-of-lists `Partition` (same result).
inline Partition split_disconnected(const Graph& G, const Partition& partition) {
    return split_disconnected(G, FlatPartition::from_partition(partition)).to_partition();
}

// =========================================================================
// Level trace (debug, pure observation)
// =========================================================================

/**
 * @brief Appends the partition reached at a level to the file named by the
 *        environment variable MILANO_LEVEL_TRACE (no-op when it is unset).
 *
 * @details
 * Debug aid used only to draw the illustrative figures of the paper: one line
 * "level,vertex,community" per vertex, in the original-vertex domain. Level
 * `final` is the returned partition (after split_disconnected). It reads the
 * partition and writes a file; it never changes the algorithm, so the golden
 * gates stay bit-identical.
 */
template <class Part>
inline void trace_level(const std::string& level, const Part& partition) {
    static const char* path = std::getenv("MILANO_LEVEL_TRACE");
    if (path == nullptr || *path == '\0') return;
    std::ofstream f(path, std::ios::app);
    for (std::size_t c = 0; c < partition.size(); ++c)
        for (std::uint64_t u : partition[c]) f << level << ',' << u << ',' << c << '\n';
}

// =========================================================================
// run_levels — one multi-level pass (internal)
// =========================================================================

namespace detail {

/**
 * @brief Partition of the original nodes after a contracted level that moved.
 *
 * @details Community @c c lists, for every node @c s = 0, 1, ... of the level
 * with `node2com[s] == c`, the original nodes of @c s (community @c s of
 * @p mapping, in order): the order in which the list-of-lists version appended
 * them. A counting sort: O(n) time, no allocation per community.
 *
 * @param node2com  Compacted labels of the level (see `MoveNodeResult`).
 * @param k         Number of communities (labels lie in [0, k)).
 * @param mapping   Original nodes of each node of the level.
 */
inline FlatPartition regroup(const std::vector<std::uint64_t>& node2com, std::uint64_t k,
                             const FlatPartition& mapping) {
    FlatPartition out;
    out.offsets.assign(k + 1, 0);
    const std::uint64_t n = node2com.size();
    for (std::uint64_t s = 0; s < n; ++s)
        out.offsets[node2com[s] + 1] += mapping.offsets[s + 1] - mapping.offsets[s];
    for (std::uint64_t c = 0; c < k; ++c) out.offsets[c + 1] += out.offsets[c];
    out.nodes.resize(out.offsets[k]);
    std::vector<std::uint64_t> cursor(out.offsets.begin(), out.offsets.end() - 1);
    for (std::uint64_t s = 0; s < n; ++s) {
        std::uint64_t& pos = cursor[node2com[s]];
        for (std::uint64_t x : mapping[s]) out.nodes[pos++] = x;
    }
    return out;
}

/// @brief `regroup` at level 0, where node @c s of the level is the original node @c s.
inline FlatPartition regroup_identity(const std::vector<std::uint64_t>& node2com, std::uint64_t k) {
    FlatPartition out;
    out.offsets.assign(k + 1, 0);
    const std::uint64_t n = node2com.size();
    for (std::uint64_t s = 0; s < n; ++s) ++out.offsets[node2com[s] + 1];
    for (std::uint64_t c = 0; c < k; ++c) out.offsets[c + 1] += out.offsets[c];
    out.nodes.resize(n);
    std::vector<std::uint64_t> cursor(out.offsets.begin(), out.offsets.end() - 1);
    for (std::uint64_t s = 0; s < n; ++s) out.nodes[cursor[node2com[s]]++] = s;
    return out;
}

/// @brief See core::exact_weight_sums.
using core::exact_weight_sums;

/// @brief Edges, degrees and self-loops of a contracted graph (see `contract_level`).
struct ContractedLevel {
    std::unique_ptr<Graph> graph;      ///< The contracted graph (one node per community).
    std::vector<double> degrees;       ///< Degree (strength) of each super-node.
    std::vector<double> self_loops;    ///< Self-loop weight of each super-node.
};

/**
 * @brief Contraction of a level: one super-node per community of @p node2com,
 *        intra-community edges as self-loops, parallel edges merged.
 *
 * @details Degrees and self-loops are accumulated node by node, in increasing
 * node order. Each pair of adjacent communities becomes one edge, weighted by
 * the sum of the edges between them, built in one of two ways:
 *  - @p exact_sums (see `core::exact_weight_sums`): community by community. The
 *    nodes of community cu, in increasing order, add the weights of their
 *    edges toward every other community cv into an accumulator marked by a
 *    stamp array (and their internal edges to the self-loop of cu); the
 *    communities touched by cu, sorted, are row cu of the contracted graph,
 *    which is thus built directly in CSR form. O(E) plus those small sorts,
 *    instead of sorting all E edges and building the graph from an edge list.
 *    The sums are exact, so the weights are those of the sort below, bit for
 *    bit, whichever side of an edge adds them.
 *  - otherwise: all the edges are sorted by (cu, cv, weight) with
 *    `std::sort`, the runs of equal pairs are summed in sorted order, and the
 *    graph is built from that edge list. With non-integer weights the order of
 *    the additions can change the last bit of a sum, so each pair is summed
 *    once, in an order fixed by the data: the order is total, so it is the
 *    same with every standard library (std::sort is not stable), and both
 *    directions of the contracted edge get the same weight.
 * The degrees and self-loops are the same additions in the same order on both
 * paths (the members of a community are visited in increasing node order).
 *
 * @param cur        Context of the level just optimised.
 * @param node2com   Compacted labels of that level.
 * @param n_super    Number of communities (super-nodes).
 * @param exact_sums Whether the community-by-community merge is exact.
 */
inline ContractedLevel contract_level(const GraphContext& cur,
                                      const std::vector<std::uint64_t>& node2com,
                                      std::uint64_t n_super, bool exact_sums) {
    ContractedLevel out;
    out.degrees.assign(n_super, 0.0);
    out.self_loops.assign(n_super, 0.0);
    const std::uint64_t n = cur.graph->Size();

    if (!exact_sums) {
        // Collect inter-community edges as RawEdge (u < v by convention).
        // Intra-community edges become self-loops of the super-node.
        std::vector<RawEdge> raw_edges;
        raw_edges.reserve(n * 2);

        for (std::uint64_t u = 0; u < n; ++u) {
            std::uint64_t com_u = node2com[u];
            out.degrees[com_u]    += cur.node_degrees[u];
            out.self_loops[com_u] += cur.self_loops[u];

            for (const auto& [v, wt] : cur.graph->EdgesOf(u)) {
                std::uint64_t com_v = node2com[v];
                if (com_u != com_v) {
                    // Normalise so that u < v to ease the merge.
                    if (com_u < com_v) raw_edges.push_back({com_u, com_v, wt});
                } else {
                    // Intra-community edge: contributes to the super-node's self-loop.
                    if (u < v) out.self_loops[com_u] += wt;
                }
            }
        }

        // Sort and merge the parallel edges in O(E log E) + O(E).
        std::sort(raw_edges.begin(), raw_edges.end());

        EdgeList edges;
        if (!raw_edges.empty()) {
            std::uint64_t curr_u = raw_edges[0].u;
            std::uint64_t curr_v = raw_edges[0].v;
            double        curr_wt = raw_edges[0].wt;

            for (size_t i = 1; i < raw_edges.size(); ++i) {
                if (raw_edges[i].u == curr_u && raw_edges[i].v == curr_v) {
                    curr_wt += raw_edges[i].wt;
                } else {
                    edges.push_back({curr_u, curr_v, curr_wt});
                    curr_u  = raw_edges[i].u;
                    curr_v  = raw_edges[i].v;
                    curr_wt = raw_edges[i].wt;
                }
            }
            edges.push_back({curr_u, curr_v, curr_wt});
        }
        raw_edges = {};
        out.graph = cur.graph->Make(n_super, edges);
        return out;
    }

    // Members of each community, in increasing node order (counting sort).
    std::vector<std::uint64_t> first(n_super + 1, 0);
    for (std::uint64_t u = 0; u < n; ++u) ++first[node2com[u] + 1];
    for (std::uint64_t c = 0; c < n_super; ++c) first[c + 1] += first[c];
    std::vector<std::uint64_t> members(n);
    {
        std::vector<std::uint64_t> cursor(first.begin(), first.end() - 1);
        for (std::uint64_t u = 0; u < n; ++u) members[cursor[node2com[u]]++] = u;
    }

    // Community by community: degree and self-loop of cu, and the weight
    // toward each other community cv, which is row cu of the contracted graph.
    constexpr std::uint64_t NONE = std::numeric_limits<std::uint64_t>::max();
    std::vector<std::uint64_t> stamp(n_super, NONE);   // stamp[cv] == cu: cv already met by cu
    std::vector<double> acc(n_super, 0.0);
    std::vector<std::uint64_t> touched;
    std::vector<std::uint64_t> offsets(n_super + 1, 0);
    std::vector<std::uint32_t> arc_dst;                 // row cu: arc_dst/arc_wt[offsets[cu] ..)
    std::vector<double>        arc_wt;
    arc_dst.reserve(cur.graph->OffsetsData()[n] / 2);
    arc_wt.reserve(cur.graph->OffsetsData()[n] / 2);
    for (std::uint64_t cu = 0; cu < n_super; ++cu) {
        double& degree    = out.degrees[cu];
        double& self_loop = out.self_loops[cu];
        for (std::uint64_t i = first[cu]; i < first[cu + 1]; ++i) {
            const std::uint64_t u = members[i];
            degree    += cur.node_degrees[u];
            self_loop += cur.self_loops[u];
            for (const auto& [v, wt] : cur.graph->EdgesOf(u)) {
                const std::uint64_t cv = node2com[v];
                if (cv == cu) {
                    if (u < v) self_loop += wt;
                } else if (stamp[cv] != cu) {
                    stamp[cv] = cu; acc[cv] = wt; touched.push_back(cv);
                } else {
                    acc[cv] += wt;
                }
            }
        }
        std::sort(touched.begin(), touched.end());
        for (std::uint64_t cv : touched) {
            arc_dst.push_back(static_cast<std::uint32_t>(cv));   // cv < n_super <= n < 2^32
            arc_wt.push_back(acc[cv]);
        }
        offsets[cu + 1] = arc_dst.size();
        touched.clear();
    }
    out.graph = std::make_unique<Graph>(
        Graph::FromSortedRows(std::move(offsets), std::move(arc_dst), std::move(arc_wt)));
    return out;
}

/**
 * @brief One pass of the multi-level scheme from a given partition.
 *
 * @details
 * Level 0 runs `moveNode` on the original graph starting from @p partition;
 * while a level changes something, the graph is contracted (one super-node per
 * community, intra-community edges as self-loops, parallel edges merged, see
 * `contract_level`) and `moveNode` runs on the contracted graph starting from
 * singletons. This is the Louvain-style coarsening of Milano; it is one
 * iteration of the fixed point in `milano_communities`.
 *
 * Every `moveNode` call splits the communities that are no longer connected
 * (see `moveNode`, @p split), so each level ends with connected communities
 * that, without `max_level`, are a local optimum for moving one node of the
 * level; only then is the level contracted. The test is made in the graph of
 * the level: there a set of super-nodes is connected exactly when the union of
 * their original vertices is connected in the original graph, because every
 * super-node is a connected community of the level below and two super-nodes
 * are adjacent exactly when some edge joins their vertices. So every community
 * of every level is connected in the original graph.
 *
 * Memory: only the current contracted graph is alive (the previous one is
 * released as soon as the next is built). The original-domain partition is
 * kept flat (`FlatPartition`) and rebuilt by a counting sort at each level.
 *
 * @param ctx0              Level-0 context (original graph, strengths, zero
 *                          self-loops); built once by the caller and reused.
 * @param partition         In: starting partition (original domain, which at
 *                          level 0 is also the level domain).
 *                          Out: partition at the end of the pass (no empty
 *                          communities).
 * @param prune_level0      Vertex pruning in the level-0 `moveNode` (see
 *                          `moveNode`); the contracted levels prune only after
 *                          a split.
 * @param check_all_level0  The first connectivity check of level 0 visits every
 *                          community (a starting partition given by the caller
 *                          may not be connected).
 * @param exact_sums        See `contract_level`.
 * @param tie_factor        See `moveNode`.
 * @param trace_prefix      Prefix of the level names written by `trace_level`.
 * @param sweeps            Out: the sweeps of every `moveNode` call are appended.
 * @param split_pieces      Out: the communities created by the splits are added.
 *
 * @return `true` if level 0 changed the partition (it moved a vertex or split a
 *         community). When it is `false` no level above runs and @p partition
 *         only loses its empty communities.
 */
template <IsCommunityMeasure MeasureType>
inline bool run_levels(const GraphContext& ctx0,
                       MeasureType& measure,
                       FlatPartition& partition,
                       double threshold,
                       std::uint64_t max_level,
                       core::Random& rng,
                       std::size_t num_threads,
                       std::size_t chunk_size,
                       bool prune_level0,
                       bool check_all_level0,
                       bool exact_sums,
                       double tie_factor,
                       const std::string& trace_prefix,
                       std::vector<std::uint64_t>& sweeps,
                       std::uint64_t& split_pieces)
{
    // -----------------------------------------------------------------
    // Level 0: move-node, with the connectivity splits, on the original
    // graph. The splits need one label per vertex, so the starting
    // partition gets empty communities up to that count (they are
    // dropped again below, with the communities emptied by the moves).
    // -----------------------------------------------------------------
    const std::uint64_t n0 = ctx0.graph->Size();
    if (partition.size() < n0) {
        const std::uint64_t end = partition.offsets.back();
        partition.offsets.resize(n0 + 1, end);
    }
    MoveNodeResult level_result = moveNode(ctx0, measure, partition, threshold, max_level,
                                           rng, num_threads, chunk_size, prune_level0,
                                           /*split=*/true, check_all_level0, exact_sums, tie_factor);
    if (level_result.improvement)
        partition = regroup_identity(level_result.node2com, level_result.num_communities);
    else
        partition.drop_empty();
    sweeps.push_back(level_result.while_iterations);
    split_pieces += level_result.split_pieces;
    const bool moved = level_result.improvement;
    trace_level(trace_prefix + "0", partition);

    // -----------------------------------------------------------------
    // Subsequent levels: coarsening + move-node (with the splits) on the
    // contracted graph.
    // -----------------------------------------------------------------
    std::unique_ptr<Graph> generated_G = nullptr;
    GraphContext ctx(ctx0.graph, {}, {});     // context of the contracted levels
    const GraphContext* cur = &ctx0;          // context of the level just optimised
    bool improvement = moved;
    std::size_t level = 0;

    while (improvement) {
        const std::uint64_t n_super = level_result.num_communities;
        ContractedLevel next = contract_level(*cur, level_result.node2com, n_super, exact_sums);

        // Install the contracted graph and update the context (the previous
        // contracted graph is released here, after its last use above).
        generated_G      = std::move(next.graph);
        ctx.graph        = generated_G.get();
        ctx.node_degrees = std::move(next.degrees);
        ctx.self_loops   = std::move(next.self_loops);
        cur              = &ctx;

        // Each super-node starts as a singleton community at the new level;
        // super-node s is community s of the current partition.
        const FlatPartition singletons = FlatPartition::singletons(n_super);
        level_result = moveNode(ctx, measure, singletons, threshold, max_level,
                                rng, num_threads, chunk_size, /*prune=*/false, /*split=*/true,
                                /*check_all=*/false, exact_sums, tie_factor);
        if (level_result.improvement)
            partition = regroup(level_result.node2com, level_result.num_communities, partition);
        sweeps.push_back(level_result.while_iterations);
        split_pieces += level_result.split_pieces;
        // A new level only if this one merged something (fewer communities
        // than super-nodes): the levels then end after at most n_super of them.
        improvement = level_result.improvement && level_result.num_communities < n_super;
        trace_level(trace_prefix + std::to_string(++level), partition);
    }
    return moved;
}

} // namespace detail

// =========================================================================
// milano_communities — single seed
// =========================================================================

/**
 * @brief Full Milano algorithm: the multi-level scheme repeated from its own
 *        output until the partition no longer changes (fixed point).
 *
 * @details
 * One **iteration** is:
 *
 * 1. **Level 0**: `moveNode` on the original graph, starting from the current
 *    partition (singletons, or @p initial_membership, at the first iteration),
 *    with the connectivity splits: vertex moves until none gains, then every
 *    community that is no longer connected is split into its components, and
 *    the two steps repeat until a check splits nothing (see `moveNode`,
 *    @p split). The level ends with connected communities that are a local
 *    optimum for moving one vertex.
 * 2. **Coarsening**: if level 0 changed something, the graph is contracted (one
 *    super-node per community) and `moveNode`, again with the splits, runs on
 *    the contracted graph, whose moves merge communities; this repeats while a
 *    level changes something. Each level is contracted only once it is a
 *    connected local optimum, so the contraction merges only from one (`max_level` caps
 *    the sweeps of each `moveNode` call, not the number of levels).
 * 3. **Connectivity check**: `split_disconnected` on the original graph. Every
 *    level already leaves its communities connected (see `detail::run_levels`),
 *    so it splits nothing: it is the final check of the guarantee, and it
 *    lists the vertices of each community in DFS order, the order in which the
 *    next iteration reads them.
 *
 * Iterations repeat until one of them changes nothing: level 0 moves no vertex
 * and splits nothing. The first iteration is the multi-level algorithm on its
 * own; the later ones restart it from its output, so a vertex that the
 * coarsening tied to a super-node can move again, and the levels above can
 * again merge communities. Seen as a local search, each level is a variable
 * neighbourhood descent (Hansen et al. 2017) over two neighbourhoods, moving
 * one node of the level and splitting a community into its components.
 *
 * ### Guarantees at the fixed point
 * In the last iteration a full sweep of level 0 visited every vertex and moved
 * none, and no community needed a split. Hence the returned partition is a
 * **local optimum with respect to moving one vertex** into a neighbouring
 * community (no such move gains more than `threshold`, or than the rounding
 * error of its gain when the ties are rejected, see Termination) and **every
 * community is connected**; so are the communities of every level, in every
 * iteration.
 * The local optimum follows from the stopping rule itself and holds for any
 * `max_level` (the stop needs a sweep without moves, not a converged call);
 * connectivity holds for any `max_level` because the check follows the
 * sweeps at every level. Both hold also in the Hogwild! mode (a sweep without
 * moves changes nothing, so no read was stale; the split runs after the
 * threads have joined).
 *
 * ### Termination
 * The default threshold is 0: a vertex moves only if the score strictly
 * increases. Every loop stops in floating-point arithmetic too:
 *  - Sweeps, integer weights (`exact_weight_sums`): the accumulators are exact
 *    and every measure computes a gain as (value of the two communities after)
 *    − (value before). Rounding never inverts an order, so a positive computed
 *    gain means that the exact sum of the computed community values grows:
 *    that sum, a function of the labelled partition, strictly increases at
 *    every move and no partition comes back. The build must not fuse
 *    multiplications and additions (the pragma in core_graph.h and core_math.h, as -ffp-contract=off).
 *  - Sweeps, non-integer weights: the accumulators depend on the order of the
 *    moves, so after the sweeps 2, 4, 8, ... that moved something
 *    the score is recomputed from scratch (`detail::level_score`, a function of
 *    the partition alone) and the sweeps go on only if it strictly increased
 *    since the previous check (Louvain's stopping rule, with no threshold).
 *    The checks then increase strictly, so there are finitely many of them,
 *    and so of sweeps; they cost O(n + m) each, a logarithmic number.
 *  - Moves and splits: a split never lowers the score for alpha in [0,1]
 *    (see `split_disconnected`), but its computed value may by rounding; so
 *    after every split the recomputed score must strictly increase, otherwise
 *    the call stops there (the partition is connected).
 *  - Levels: a new level only if the last one has fewer communities than
 *    super-nodes.
 *  - Iterations: they go on while the global score strictly increases. When
 *    it does not, the iteration made ties, that is moves whose gain is positive
 *    only by rounding. The previous partition is taken back (it may still admit
 *    a true improvement: no sweep without moves has certified it) and the
 *    iterations go on from it with the **ties rejected**: a move must gain more
 *    than the rounding error of its gain (`gain_error` of the measure). With
 *    integer weights such a move raises the exact score, and neither a split
 *    nor a contraction lowers it, so no partition comes back and the score
 *    needs no other check. With non-integer weights the accumulators carry
 *    their own rounding, so the score is still checked, and each time it does
 *    not increase the tolerance is multiplied by 1024: after a few times no
 *    move can exceed it. Either way the last iteration is one that moves
 *    nothing. If the previous partition was already a local optimum, it is
 *    the one returned.
 * In the Hogwild! mode a stale read can accept a move that lowers the score,
 * so the sweeps are checked as with non-integer weights, whatever the weights
 * (the score must strictly increase at the sweeps 2, 4, 8, ...); the splits,
 * levels and iterations are checked as above. When the ties are rejected the
 * sweeps run on one thread, so the last iteration is exact there too.
 *
 * ### Cost (HPC)
 * The first iteration costs the multi-level algorithm plus the connectivity
 * checks: at each level one traversal of the communities that lost a vertex,
 * O(n) plus their arcs, and after a split only sweeps over the vertices of
 * the split communities and their neighbours. In the later iterations level 0
 * uses vertex pruning (see `moveNode`): one full sweep, then only the
 * neighbours of moved vertices, so the cost follows the moves; the contracted
 * levels have one node per community. The last iteration costs one full sweep
 * of the original graph plus the O(n+m) final check: the minimum price of
 * certifying the local optimum. The level-0 context is built once; no global
 * score is computed in the sequential mode.
 *
 * The partitions of the levels are kept flat (`FlatPartition`) and rebuilt by
 * counting sorts, O(n) per level, with no allocation per community; the
 * sequential sweeps read 32-bit labels. The contracted graph merges the
 * parallel edges community by community, O(E) per level, when every weight is
 * an integer (unweighted graphs included); otherwise via `RawEdge` +
 * `std::sort` + a linear scan, O(E log E), which fixes the order of the
 * floating-point additions (see `detail::contract_level`). E is the
 * number of edges of the current graph.
 *
 * @tparam MeasureType  Measure type. Must satisfy `IsCommunityMeasure`.
 *
 * @param G                  Input graph (not modified).
 * @param measure            Quality measure. Initialised via `init_graph(G)`
 *                           before the first level.
 * @param initial_membership Starting membership. If empty, every node starts
 *                           in its own singleton community.
 * @param threshold          Minimum gain to accept a move.
 * @param max_level          Maximum number of sweeps per `moveNode` (0 = unlimited).
 * @param collect_stats      If `true`, computes and returns the per-community scores.
 * @param seed               Seed for the random generator (any value,
 *                           including 0, is deterministic).
 * @param num_threads        Inner threads for `moveNode` (1 = sequential, >1 = Hogwild!).
 * @param chunk_size         Chunk size for the parallel mode (0 = auto).
 *
 * @return MilanoResult  Final communities, optional scores, the sweeps of every
 *                       `moveNode` call in order (`move_node_iterations`) and
 *                       the number of calls of each iteration
 *                       (`levels_per_iteration`, whose size is the number of
 *                       iterations). `winning_seed` is set to the `seed` value
 *                       received as input (useful when this result is used as
 *                       a candidate by a caller that runs several starts, to
 *                       track which seed produced the solution).
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_communities(
                                       const Graph& G,
                                       MeasureType& measure,
                                       std::span<const std::uint64_t> initial_membership = {},
                                       double threshold = 0.0,
                                       std::uint64_t max_level = 0,
                                       bool collect_stats = false,
                                       std::uint64_t seed = 0,
                                       std::size_t num_threads = 1,
                                       std::size_t chunk_size = 0)
{
    if (G.Size() == 0) return {{}, {}, {}};

    std::uint64_t num_nodes = G.Size();

    // Initial partition: singletons, or built from the user-provided membership.
    // The grouping of the membership is materialised here once, flat. It has exactly
    // num_nodes communities: community c (c < num_nodes) lists the nodes u with
    // membership[u] == c in increasing order, the communities beyond the
    // largest label are empty, and labels >= num_nodes are dropped (as the
    // former list-of-lists build, which was resized to num_nodes, did).
    FlatPartition partition;
    if (initial_membership.empty()) {
        partition = FlatPartition::singletons(num_nodes);
    } else {
        partition.offsets.assign(num_nodes + 1, 0);
        for (std::uint64_t c : initial_membership)
            if (c < num_nodes) ++partition.offsets[c + 1];
        for (std::uint64_t c = 0; c < num_nodes; ++c) partition.offsets[c + 1] += partition.offsets[c];
        partition.nodes.resize(partition.offsets[num_nodes]);
        std::vector<std::uint64_t> cursor(partition.offsets.begin(), partition.offsets.end() - 1);
        for (std::uint64_t u = 0; u < initial_membership.size(); ++u) {
            const std::uint64_t c = initial_membership[u];
            if (c < num_nodes) partition.nodes[cursor[c]++] = u;
        }
    }

    // Graph with no edges: nothing to optimise.
    if (G.TotalWeight() == 0.0) {
        std::vector<double> scores;
        if (collect_stats) scores.assign(G.Size(), 0.0);
        // winning_seed is the seed received (also on this early return), so a
        // caller that runs several starts knows which one produced the result.
        return {partition.to_partition(), scores, {0}, seed, {1}};
    }

    // Initialise the measure's global constants (e.g. m, 1/m, 2m).
    measure.init_graph(G);

    core::Random rng(seed);

    // Level-0 context (original strengths, zero self-loops): built once and
    // reused by every iteration.
    std::vector<double> initial_degrees(num_nodes);
    for (std::uint64_t u = 0; u < num_nodes; ++u) {
        initial_degrees[u] = G.Strength(u);
    }
    const GraphContext ctx0(&G, std::move(initial_degrees), std::vector<double>(num_nodes, 0.0));

    // Integer weights (unweighted graphs included): the contraction merges the
    // parallel edges community by community (see detail::contract_level).
    const bool exact_sums = detail::exact_weight_sums(G);

    std::vector<std::uint64_t> iterations_history;     // sweeps of every moveNode call
    std::vector<std::uint64_t> levels_per_iteration;   // moveNode calls of each iteration
    std::uint64_t split_pieces = 0;                    // communities created by the splits

    // Score and partition of the previous iteration, and ties accepted (0) or
    // rejected (> 0, see moveNode); see Termination.
    double last_score = -std::numeric_limits<double>::infinity();
    FlatPartition last_partition;
    double tie_factor = 0.0;

    for (std::size_t iter = 0;; ++iter) {
        const std::size_t calls_before = iterations_history.size();
        // At level 0 the original and the level domains coincide, so the
        // current partition is the starting partition of level 0.
        // The first connectivity check visits every community when the
        // starting partition comes from the caller (it may not be connected).
        const bool moved = detail::run_levels(ctx0, measure, partition, threshold, max_level,
                                              rng, num_threads, chunk_size,
                                              /*prune_level0=*/iter > 0,
                                              /*check_all_level0=*/iter == 0 && !initial_membership.empty(),
                                              exact_sums, tie_factor,
                                              iter == 0 ? std::string{} : "it" + std::to_string(iter + 1) + ".",
                                              iterations_history, split_pieces);
        levels_per_iteration.push_back(iterations_history.size() - calls_before);

        // Connectivity check: every level has already split its disconnected
        // communities (see detail::run_levels), so this finds nothing. O(n+m);
        // it is the final check of the guarantee, and it lists the vertices of
        // each community in DFS order. This realises the "Verify the
        // connectivity of C" step of the algorithm description. The partition
        // has no empty community here, so a split would show up as a larger
        // count.
        const std::size_t communities_before = partition.size();
        partition = split_disconnected(G, partition);
        const bool split = partition.size() != communities_before;

        // Fixed point: this iteration changed nothing.
        if (!moved && !split) break;

        // Termination: if the score did not strictly increase, some moves
        // were ties accepted by rounding. No sweep without moves has certified
        // the previous partition, so it is taken back and the iterations go on
        // from it without ties. With integer weights every move then truly
        // raises the score, whatever the rounding of the sum, and this happens
        // once; otherwise the tolerance grows each time it happens again.
        const double score = measure.globalScore(G, partition);
        if (!(score > last_score) && !(exact_sums && tie_factor > 0.0)) {
            if (iter == 0) break;   // the score is not a number
            partition  = last_partition;
            tie_factor = (tie_factor == 0.0) ? 1.0 : 1024.0 * tie_factor;
            continue;
        }
        last_score     = score;
        last_partition = partition;
    }
    trace_level("final", partition);
    Partition communities = partition.to_partition();

    // Compute the final per-community scores if requested.
    std::vector<double> final_cluster_scores;
    if (collect_stats) {
        final_cluster_scores.reserve(communities.size());
        for (const auto& com : communities) {
            final_cluster_scores.push_back(measure.localScore(G, com));
        }
    }

    // winning_seed is the seed received, so a caller that runs several starts
    // knows which one produced the result.
    return {
        std::move(communities),
        std::move(final_cluster_scores),
        std::move(iterations_history),
        seed,
        std::move(levels_per_iteration),
        split_pieces
    };
}

// =========================================================================
// milano_communities — multiple-seed wrapper
// =========================================================================

/**
 * @brief Multi-restart wrapper: runs `milano_communities` for each seed and
 *        returns the partition with the highest global score.
 *
 * @details
 * Each restart is completely independent of the others: it uses a local copy
 * of the measure and a different seed for `Shuffle`. Restarts are run
 * sequentially (outer parallelism is handled at a higher level in
 * `execute_and_measure` via `std::jthread`).
 *
 * The comparison score across restarts is the sum of the communities' local
 * scores: if `collect_stats == true` it uses the already-computed
 * `cluster_scores`, otherwise it calls `localScore` on each community.
 *
 * @tparam MeasureType  Measure type. Must satisfy `IsCommunityMeasure`.
 *
 * @param G                  Input graph.
 * @param measure            Quality measure (copied locally for each restart).
 * @param initial_membership Initial membership shared by all restarts
 *                           (empty = singletons).
 * @param threshold          Gain threshold for `moveNode`.
 * @param max_level          Maximum number of sweeps per `moveNode` call (0 = unlimited).
 * @param collect_stats      If `true`, collects the per-community scores.
 * @param seeds              Vector of seeds; one restart per element.
 * @param num_threads        Inner threads for `moveNode`.
 *
 * @return MilanoResult  The result of the restart with the highest global
 *                       score. `winning_seed` holds that restart's seed.
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_communities(
                                       const Graph& G,
                                       MeasureType& measure,
                                       std::span<const std::uint64_t> initial_membership = {},
                                       double threshold = 0.0,
                                       std::uint64_t max_level = 0,
                                       bool collect_stats = false,
                                       const std::vector<std::uint64_t>& seeds = {0},
                                       std::size_t num_threads = 1)
{
    if (seeds.empty()) return {{}, {}, {}};

    MilanoResult best_result;
    double best_score = -std::numeric_limits<double>::infinity();

    for (std::uint64_t current_seed : seeds) {
        MilanoResult result = milano_communities(
                                                 G, measure, initial_membership, threshold, max_level,
                                                 collect_stats, current_seed, num_threads);
        
        double score = 0.0;
        if (collect_stats) {
            for (double s : result.cluster_scores) score += s;
        } else {
            for (const auto& com : result.communities)
                score += measure.localScore(G, com);
        }
        
        if (score > best_score) {
            best_score             = score;
            best_result            = std::move(result);
            best_result.winning_seed = current_seed;
        }
    }
    
    return best_result;
}

} // namespace Milano

