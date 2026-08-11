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
 *    (hierarchical coarsening) that calls `moveNode` at every level.
 *
 *  - **milano_communities** (multiple seeds): wrapper that runs several
 *    independent restarts and returns the partition with the highest global score.
 *
 * ### Dependencies
 * Requires C++20 for: `std::atomic`, `std::thread`, `std::span`,
 * concepts (`IsCommunityMeasure`).
 *
 * @note The header still includes `<barrier>`, but `std::barrier` is no longer
 *       used anywhere in this file (a relic of a removed parallel-colouring
 *       scheme); the include is kept only to avoid touching the code.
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
 */

#pragma once

#include <vector>
#include <numeric>
#include <algorithm>
#include <concepts>
#include <thread>
#include <functional>
#include <barrier>
#include <span>
#include <limits>
#include "grafi.h"
#include "community_measure.h"
#include "random.h"
#include "milano_types.h"
#include "grasp_construction.h"
#include <cmath>
#include "grasp_pr_config.h"
#include "path_relinking.h"

namespace Milano {

// =========================================================================
// DATA STRUCTURES
// =========================================================================

/**
 * @brief Result returned by `moveNode` at the end of a single level.
 *
 * Holds the updated partition (in both the original and the contracted
 * domain), the improvement flag, the node→community lookup table and the
 * number of sweeps performed.
 */
struct MoveNodeResult {
    Partition partition;                    ///< Partition in the original-node domain.
    Partition inner_partition;              ///< Partition in the current contracted-graph domain.
    bool improvement;                       ///< `true` if at least one node was moved.
    std::vector<std::uint64_t> node2com;    ///< Lookup table: node2com[u] = community index of u.
    std::uint64_t while_iterations;         ///< Number of full sweeps performed in Phase A.
};


/**
 * @brief Raw edge used during coarsening to build the contracted graph.
 *
 * Edges are ordered lexicographically by (u, v) to allow efficient merging
 * of parallel edges via `std::sort` + a linear scan.
 */
struct RawEdge {
    std::uint64_t u;  ///< Source node (always u < v after normalisation).
    std::uint64_t v;  ///< Destination node.
    double wt;        ///< Edge weight.
    
    /// @brief Lexicographic ordering by (u, v), used by `std::sort`.
    bool operator<(const RawEdge& other) const {
        if (u != other.u) return u < other.u;
        return v < other.v;
    }
};

// =========================================================================
// moveNode
// =========================================================================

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
 * For every sweep, the nodes are visited in random order (`RndShuffle`). For
 * each node `u`, the gains of moving it to every neighbouring community are
 * computed and the node is moved to the one with the maximum gain (if it
 * exceeds `threshold`). The loop repeats until there are no more improvements
 * or the `max_level` number of sweeps is reached.
 *
 * **Mode 1 — Sequential** (`num_threads == 1`):
 *
 * Nodes are processed one at a time in the order produced by `RndShuffle`.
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
 * ### Phase B — O(N) Partition Reconstruction
 *
 * At the end of Phase A, `inner_partition` and `partition` are reconstructed
 * in a single linear pass over the nodes, using the final values of
 * `node2com`. Empty communities are removed by a final compaction that
 * reassigns the indices contiguously.
 *
 * @tparam MeasureType  Quality-measure type. Must satisfy the
 *                      `IsCommunityMeasure` concept. With `num_threads > 1`
 *                      it must expose `is_parallel_safe == true`.
 *
 * @param ctx                  Graph context: pointer to the current graph,
 *                             node degrees and self-loops.
 * @param measure              Quality-measure instance (modified in place via
 *                             `start_level` and `update`).
 * @param partition            Current partition in the original domain (passed
 *                             by value to allow modification and return).
 * @param inner_partition      Partition in the current contracted-graph domain.
 * @param graph_nodes_mapping  Map: contracted node → list of original nodes.
 * @param threshold            Minimum gain to accept a move. A higher value
 *                             reduces the number of moves but speeds up
 *                             convergence.
 * @param max_level            Maximum number of sweeps (0 = unlimited).
 * @param rng                  Random number generator for `RndShuffle`.
 * @param num_threads          Number of inner threads.
 *                             - `1`  → Sequential mode.
 *                             - `>1` → Hogwild! Lock-Free mode.
 * @param chunk_size           Block size of nodes per thread in parallel mode.
 *                             `0` = automatic
 *                             (`max(1, num_nodes / (num_threads * 4))`).
 *
 * @return MoveNodeResult  Updated partitions, improvement flag, node2com
 *                         lookup and sweep counter.
 *
 * @throws std::logic_error  If `num_threads > 1` and `MeasureType::is_parallel_safe == false`.
 */
template <IsCommunityMeasure MeasureType>
inline MoveNodeResult moveNode(
                               const GraphContext& ctx,
                               MeasureType& measure,
                               Partition partition,
                               Partition inner_partition,
                               const Partition& graph_nodes_mapping,
                               double threshold,
                               std::uint64_t max_level,
                               Milano::Random& rng,
                               std::size_t num_threads = 1,
                               std::size_t chunk_size = 0)
{
    // Contract check: the parallel mode requires AtomicDouble.
    if (num_threads > 1 && !MeasureType::is_parallel_safe) {
        throw std::logic_error(
                               "[Milano] moveNode: parallel mode (num_threads > 1) requires "
                               "WeightType = AtomicDouble. Use e.g. ModularityMeasure<AtomicDouble>.");
    }
    
    std::uint64_t num_nodes = ctx.graph->Size();
    
    // ---------------------------------------------------------------------
    // Initialise node2com as a vector of atomics.
    // Atomics are used even in sequential mode for interface uniformity;
    // the cost is negligible (relaxed load/store).
    // ---------------------------------------------------------------------
    std::vector<std::atomic<std::uint64_t>> node2com(num_nodes);
    for (size_t c = 0; c < inner_partition.size(); ++c) {
        for (auto u : inner_partition[c]) {
            if (u < num_nodes) node2com[u].store(c, std::memory_order_relaxed);
        }
    }
    
    // Initialise the measure's internal structures for this level
    // (e.g. Stot_, in_wt_, tot_str_).
    measure.start_level(ctx, inner_partition);
    
    bool improvement = false;
    int nb_moves = 1;           ///< Forces at least a first sweep.
    std::uint64_t while_iterations = 0;
    
    // Vector of node indices: reshuffled at every sweep.
    std::vector<std::uint64_t> shuffled_nodes(num_nodes);
    std::iota(shuffled_nodes.begin(), shuffled_nodes.end(), 0);
    
    // Support structures for the sequential mode, allocated once and reused
    // across sweeps via the "touched-reset" pattern
    // (avoids std::fill O(N) at every node).
    std::vector<double> weights_array(num_nodes, 0.0);
    std::vector<std::uint64_t> touched;
    touched.reserve(1024);
    
    // =====================================================================
    // PHASE A: Local Optimum Search
    // =====================================================================
    while (nb_moves > 0) {
        if (max_level > 0 && while_iterations >= max_level) break;
        while_iterations++;
        nb_moves = 0;
        
        // Random visit order: reduces dependence on the initial order and
        // improves the quality of the final partition.
        rng.RndShuffle(shuffled_nodes);
        
        if (num_threads > 1) {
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
            const std::size_t CHUNK_SIZE = (chunk_size > 0)
            ? chunk_size
            : std::max(std::size_t{1},
                       static_cast<std::size_t>(num_nodes) /
                       (num_threads * std::size_t{4}));
            
            std::atomic<int>  local_nb_moves{0};
            std::atomic<bool> local_improvement{false};
            
            auto worker = [&]() {
                // Each thread has its own weights_array and touched:
                // avoids false sharing and allows the touched-reset pattern
                // without interference between threads.
                std::vector<double> weights_array(num_nodes, 0.0);
                std::vector<std::uint64_t> touched;
                touched.reserve(1024);
                
                while (true) {
                    // Atomically grab the next block of nodes.
                    std::size_t start = current_chunk.fetch_add(CHUNK_SIZE, std::memory_order_relaxed);
                    if (start >= num_nodes) break;
                    std::size_t end = std::min(start + CHUNK_SIZE,
                                               static_cast<std::size_t>(num_nodes));
                    
                    int thread_moves = 0;
                    
                    for (std::size_t i = start; i < end; ++i) {
                        std::uint64_t u       = shuffled_nodes[i];
                        std::uint64_t old_com = node2com[u].load(std::memory_order_relaxed);
                        std::uint64_t best_com = old_com;
                        
                        double best_gain   = 0.0, best_wt_new = 0.0;
                        double degree      = ctx.node_degrees[u];
                        
                        // Accumulate the edge weight toward each neighbouring community.
                        // Touched-reset pattern: update only the used cells,
                        // then zero them without scanning the whole array.
                        for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                            std::uint64_t nbr_com = node2com[nbr].load(std::memory_order_relaxed);
                            if (weights_array[nbr_com] == 0.0) touched.push_back(nbr_com);
                            weights_array[nbr_com] += wt;
                        }
                        
                        double wt_old = weights_array[old_com];
                        
                        // Evaluate the gain of moving to each neighbouring community.
                        for (std::uint64_t nbr_com : touched) {
                            if (nbr_com == old_com) continue;
                            double wt_new = weights_array[nbr_com];
                            double gain   = measure.evaluate_move(
                                                                  u, old_com, nbr_com, degree, wt_old, wt_new, ctx.self_loops[u]);
                            
                            if (gain - best_gain > threshold) {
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
                            node2com[u].store(best_com, std::memory_order_relaxed);
                            measure.update(u, old_com, best_com, degree,
                                           wt_old, best_wt_new, ctx.self_loops[u], best_gain);
                            thread_moves++;
                        }
                    }
                    
                    // Atomic accumulation of the current thread's moves.
                    local_nb_moves.fetch_add(thread_moves, std::memory_order_relaxed);
                    if (thread_moves > 0) local_improvement.store(true, std::memory_order_relaxed);
                }
            };
            
            // Launch the threads and wait for all of them to finish.
            std::vector<std::thread> threads;
            threads.reserve(num_threads);
            for (std::size_t t = 0; t < num_threads; ++t) threads.emplace_back(worker);
            for (auto& t : threads) t.join();
            
            nb_moves = local_nb_moves.load(std::memory_order_relaxed);
            if (local_improvement.load(std::memory_order_relaxed)) improvement = true;
            
        } else {
            // =============================================================
            // MODE 1: SEQUENTIAL
            //
            // Nodes are processed one at a time in the random order produced
            // by RndShuffle. Every update to node2com and to the measure is
            // immediately visible to the subsequent nodes in the same sweep:
            // convergence is strictly monotone.
            //
            // weights_array and touched are allocated once before the outer
            // while loop and reused across sweeps via the touched-reset
            // pattern, eliminating any O(N) reallocation.
            //
            // Using std::atomic<uint64_t> for node2com is formally redundant
            // in this mode (a single thread reads and writes), but keeps the
            // interface uniform with the parallel mode at zero cost (relaxed
            // load/store generate no HW barriers).
            // =============================================================
            for (std::uint64_t u : shuffled_nodes) {
                std::uint64_t old_com  = node2com[u].load(std::memory_order_relaxed);
                std::uint64_t best_com = old_com;
                
                double best_gain   = 0.0, best_wt_new = 0.0;
                double degree      = ctx.node_degrees[u];
                
                // Accumulate the edge weight toward each neighbouring community.
                for (const auto& [nbr, wt] : ctx.graph->EdgesOf(u)) {
                    std::uint64_t nbr_com = node2com[nbr].load(std::memory_order_relaxed);
                    if (weights_array[nbr_com] == 0.0) touched.push_back(nbr_com);
                    weights_array[nbr_com] += wt;
                }
                
                double wt_old = weights_array[old_com];
                
                // Evaluate the gain toward each distinct neighbouring community.
                for (std::uint64_t nbr_com : touched) {
                    if (nbr_com == old_com) continue;
                    double wt_new = weights_array[nbr_com];
                    double gain   = measure.evaluate_move(
                                                          u, old_com, nbr_com, degree, wt_old, wt_new, ctx.self_loops[u]);
                    
                    if (gain - best_gain > threshold) {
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
                    node2com[u].store(best_com, std::memory_order_relaxed);
                    measure.update(u, old_com, best_com, degree,
                                   wt_old, best_wt_new, ctx.self_loops[u], best_gain);
                    improvement = true;
                    nb_moves++;
                }
            }
        }
    } // end of Phase A while loop
    
    // =====================================================================
    // PHASE B: O(N) Partition Reconstruction
    //
    // Reconstructs inner_partition and partition from the final values of
    // node2com in a single linear pass. If there was no improvement in
    // Phase A, the input partitions are returned unchanged.
    //
    // A compaction follows that removes the empty communities (communities
    // that lost all their nodes during Phase A) and reassigns the indices
    // contiguously, updating final_node2com accordingly.
    // =====================================================================
    Partition filtered_partition;
    Partition filtered_inner;
    std::vector<std::uint64_t> final_node2com(num_nodes, 0);
    
    if (improvement) {
        // Clear the existing vectors, reusing the already-allocated memory.
        for (auto& p : partition)       p.clear();
        for (auto& p : inner_partition) p.clear();
        
        // Linear pass: assign every node to its final community.
        for (std::uint64_t u = 0; u < num_nodes; ++u) {
            std::uint64_t c = node2com[u].load(std::memory_order_relaxed);
            
            // Community IDs stay in the range [0, initial_num_coms).
            // The resize is a safeguard for edge cases (e.g. a graph with a
            // single node per community after many merges in Hogwild!).
            if (c >= inner_partition.size()) {
                inner_partition.resize(c + 1);
                partition.resize(c + 1);
            }
            
            inner_partition[c].push_back(u);
            // Expand to the original domain via the coarsening map.
            for (auto orig_u : graph_nodes_mapping[u]) {
                partition[c].push_back(orig_u);
            }
        }
    }
    
    // Compaction: skip the empty communities and renumber the non-empty ones.
    std::uint64_t new_idx = 0;
    for (size_t i = 0; i < inner_partition.size(); ++i) {
        if (!inner_partition[i].empty()) {
            filtered_partition.push_back(std::move(partition[i]));
            filtered_inner.push_back(std::move(inner_partition[i]));
            for (auto u : filtered_inner.back()) {
                final_node2com[u] = new_idx;
            }
            new_idx++;
        }
    }
    
    return {
        std::move(filtered_partition),
        std::move(filtered_inner),
        improvement,
        std::move(final_node2com),
        while_iterations
    };
}

// =========================================================================
// split_disconnected — connectivity-repair post-processing
// =========================================================================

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
 * @param partition  Partition to repair (each inner vector lists original node
 *                   IDs). Assumed to be a valid partition of a subset of
 *                   @c [0, G.Size()).
 * @return Partition Repaired partition: already-connected communities are kept
 *                   as single blocks, disconnected ones are replaced by their
 *                   components (the components of a community appear
 *                   consecutively, in first-seen order).
 */
inline Partition split_disconnected(const Graph& G, const Partition& partition) {
    const std::uint64_t n = G.Size();

    // node2com[u] = index of the community that owns u; NO_COM = unassigned
    // (defensive: keeps the intra-community membership test robust even if the
    // input does not cover every vertex).
    constexpr std::uint64_t NO_COM = std::numeric_limits<std::uint64_t>::max();
    std::vector<std::uint64_t> node2com(n, NO_COM);
    for (std::uint64_t c = 0; c < partition.size(); ++c)
        for (std::uint64_t u : partition[c])
            if (u < n) node2com[u] = c;

    Partition result;
    result.reserve(partition.size());

    std::vector<char> visited(n, 0);
    std::vector<std::uint64_t> stack;   // Explicit DFS stack (no recursion).

    for (const auto& community : partition) {
        // Each still-unvisited node of this community seeds one connected
        // component of the subgraph it induces on G.
        for (std::uint64_t seed : community) {
            if (seed >= n || visited[seed]) continue;

            const std::uint64_t com_id = node2com[seed];
            std::vector<std::uint64_t> component;

            stack.push_back(seed);
            visited[seed] = 1;
            while (!stack.empty()) {
                std::uint64_t u = stack.back();
                stack.pop_back();
                component.push_back(u);
                for (const auto& [v, w] : G.EdgesOf(u)) {
                    (void)w;
                    // Follow intra-community edges only.
                    if (!visited[v] && node2com[v] == com_id) {
                        visited[v] = 1;
                        stack.push_back(v);
                    }
                }
            }
            result.push_back(std::move(component));
        }
    }
    return result;
}

// =========================================================================
// milano_communities — single seed
// =========================================================================

/**
 * @brief Full Milano algorithm with multi-level hierarchical coarsening.
 *
 * @details
 * Implements the multi-level Louvain framework:
 *
 * 1. **Level 0**: runs `moveNode` on the original graph.
 * 2. **Coarsening**: if there was an improvement, builds the contracted graph
 *    by merging the nodes of the same community into super-nodes.
 *    Intra-community edges become self-loops; inter-community edges are
 *    aggregated by weight.
 * 3. **Level N**: runs `moveNode` on the contracted graph. Repeats until
 *    convergence (no improvement) or until `max_level` is reached.
 *
 * The contracted graph is built via `RawEdge` + `std::sort` + a linear scan
 * to merge parallel edges: complexity O(E log E) per level, where E is the
 * number of edges of the current contracted graph.
 *
 * @tparam MeasureType  Measure type. Must satisfy `IsCommunityMeasure`.
 *
 * @param G                  Input graph (not modified).
 * @param measure            Quality measure. Initialised via `init_graph(G)`
 *                           before the first level.
 * @param initial_partition  Starting partition. If empty, every node starts
 *                           in its own singleton community.
 * @param threshold          Minimum gain to accept a move.
 * @param max_level          Maximum number of sweeps per `moveNode` (0 = unlimited).
 * @param collect_stats      If `true`, computes and returns the per-community scores.
 * @param seed               Seed for the random generator (any value,
 *                           including 0, is deterministic).
 * @param num_threads        Inner threads for `moveNode` (1 = sequential, >1 = Hogwild!).
 * @param chunk_size         Chunk size for the parallel mode (0 = auto).
 *
 * @return MilanoResult  Final communities, optional scores, iteration
 *                       history. `winning_seed` is set to the `seed` value
 *                       received as input (useful when this result is used as
 *                       a candidate in later phases, e.g. GRASP or Path
 *                       Relinking, to track which seed produced the solution).
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_communities(
                                       const Graph& G,
                                       MeasureType& measure,
                                       const Partition& initial_partition = {},
                                       double threshold = 0.0000001,
                                       std::uint64_t max_level = 0,
                                       bool collect_stats = false,
                                       std::uint64_t seed = 0,
                                       std::size_t num_threads = 1,
                                       std::size_t chunk_size = 0)
{
    if (G.Size() == 0) return {{}, {}, {}};
    
    std::uint64_t num_nodes = G.Size();
    Partition partition;
    Partition inner_partition;
    
    // The coarsening map tracks which original nodes correspond to each
    // super-node of the current contracted graph.
    Partition graph_nodes_mapping(num_nodes);
    for (std::uint64_t u = 0; u < num_nodes; ++u) {
        graph_nodes_mapping[u].push_back(u);
    }
    
    // Initial partition: singletons or user-provided.
    if (initial_partition.empty()) {
        partition.resize(num_nodes);
        inner_partition.resize(num_nodes);
        for (std::uint64_t u = 0; u < num_nodes; ++u) {
            partition[u].push_back(u);
            inner_partition[u].push_back(u);
        }
    } else {
        partition       = initial_partition;
        partition.resize(num_nodes);
        inner_partition = initial_partition;
        inner_partition.resize(num_nodes);
    }
    
    // Graph with no edges: nothing to optimise.
    if (G.TotalWeight() == 0.0) {
        std::vector<double> scores;
        if (collect_stats) scores.assign(G.Size(), 0.0);
        // FIX: winning_seed was never set in this early return. Left at the
        // default 0, it propagated all the way to elite_set_path_relinking,
        // where every GRASP candidate ended up with winning_seed=0
        // regardless of the seed actually used.
        return {partition, scores, {0}, seed};
    }
    
    // Initialise the measure's global constants (e.g. m, 1/m, 2m).
    measure.init_graph(G);
    
    Milano::Random rng(seed);
    
    // Degrees and self-loops of the original graph for the first level.
    std::vector<double> initial_degrees(num_nodes);
    for (std::uint64_t u = 0; u < num_nodes; ++u) {
        initial_degrees[u] = G.Strength(u);
    }
    std::vector<double> initial_self_loops(num_nodes, 0.0);
    
    GraphContext ctx(&G, std::move(initial_degrees), std::move(initial_self_loops));
    std::unique_ptr<Graph> generated_G = nullptr;
    std::vector<std::uint64_t> iterations_history;
    
    // -----------------------------------------------------------------
    // Level 0: move-node on the original graph.
    // -----------------------------------------------------------------
    auto level_result = moveNode(ctx, measure, partition, inner_partition,
                                 graph_nodes_mapping, threshold, max_level,
                                 rng, num_threads, chunk_size);
    partition = level_result.partition;
    iterations_history.push_back(level_result.while_iterations);
    bool improvement = level_result.improvement;
    
    // -----------------------------------------------------------------
    // Subsequent levels: coarsening + move-node on the contracted graph.
    // -----------------------------------------------------------------
    while (improvement) {
        // Compute degrees and self-loops in the contracted graph.
        std::vector<double> new_node_degrees(level_result.inner_partition.size(), 0.0);
        std::vector<double> new_self_loops(level_result.inner_partition.size(), 0.0);
        
        // Collect inter-community edges as RawEdge (u < v by convention).
        // Intra-community edges become self-loops of the super-node.
        std::vector<RawEdge> raw_edges;
        raw_edges.reserve(ctx.graph->Size() * 2);
        
        for (std::uint64_t u = 0; u < ctx.graph->Size(); ++u) {
            std::uint64_t com_u = level_result.node2com[u];
            new_node_degrees[com_u] += ctx.node_degrees[u];
            new_self_loops[com_u]   += ctx.self_loops[u];
            
            for (const auto& [v, wt] : ctx.graph->EdgesOf(u)) {
                std::uint64_t com_v = level_result.node2com[v];
                if (com_u != com_v) {
                    // Normalise so that u < v to ease the merge.
                    if (com_u < com_v) raw_edges.push_back({com_u, com_v, wt});
                } else {
                    // Intra-community edge: contributes to the super-node's self-loop.
                    if (u < v) new_self_loops[com_u] += wt;
                }
            }
        }
        
        // Sort and merge the parallel edges in O(E log E) + O(E).
        std::sort(raw_edges.begin(), raw_edges.end());
        
        EdgeList new_edges;
        if (!raw_edges.empty()) {
            std::uint64_t curr_u = raw_edges[0].u;
            std::uint64_t curr_v = raw_edges[0].v;
            double        curr_wt = raw_edges[0].wt;
            
            for (size_t i = 1; i < raw_edges.size(); ++i) {
                if (raw_edges[i].u == curr_u && raw_edges[i].v == curr_v) {
                    curr_wt += raw_edges[i].wt;
                } else {
                    new_edges.push_back({curr_u, curr_v, curr_wt});
                    curr_u  = raw_edges[i].u;
                    curr_v  = raw_edges[i].v;
                    curr_wt = raw_edges[i].wt;
                }
            }
            new_edges.push_back({curr_u, curr_v, curr_wt});
        }
        
        // Build the contracted graph and update the context.
        generated_G       = ctx.graph->Make(level_result.inner_partition.size(), new_edges);
        ctx.graph         = generated_G.get();
        ctx.node_degrees  = std::move(new_node_degrees);
        ctx.self_loops    = std::move(new_self_loops);
        graph_nodes_mapping = partition;
        
        // Each super-node starts as a singleton community at the new level.
        Partition next_inner_partition(level_result.inner_partition.size());
        for (std::uint64_t u = 0; u < level_result.inner_partition.size(); ++u) {
            next_inner_partition[u].push_back(u);
        }
        
        // Move-node on the contracted graph.
        level_result = moveNode(ctx, measure, partition, next_inner_partition,
                                graph_nodes_mapping, threshold, max_level,
                                rng, num_threads, chunk_size);
        partition = level_result.partition;
        iterations_history.push_back(level_result.while_iterations);
        improvement = level_result.improvement;
    }

    // Connectivity repair: split any internally-disconnected community into its
    // connected components. O(n+m); for alpha in [0,1] this never lowers the
    // total sNAP score (see split_disconnected). This realises the
    // "Verify the connectivity of C" step of the algorithm description, which
    // the coarsening loop alone does not guarantee.
    partition = split_disconnected(G, partition);

    // Compute the final per-community scores if requested.
    std::vector<double> final_cluster_scores;
    if (collect_stats) {
        final_cluster_scores.reserve(partition.size());
        for (const auto& com : partition) {
            final_cluster_scores.push_back(measure.localScore(G, com));
        }
    }
    
    // FIX: winning_seed was never set in this return. Left at the default 0,
    // the actual seed used to build this partition was lost — propagating to
    // winning_seed=0 for every GRASP candidate seen by
    // elite_set_path_relinking, regardless of the effective seed.
    return {
        std::move(partition),
        std::move(final_cluster_scores),
        std::move(iterations_history),
        seed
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
 * of the measure and a different seed for `RndShuffle`. Restarts are run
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
 * @param initial_partition  Initial partition shared by all restarts.
 * @param threshold          Gain threshold for `moveNode`.
 * @param max_level          Maximum number of sweeps per level (0 = unlimited).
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
                                       const Partition& initial_partition = {},
                                       double threshold = 0.0000001,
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
                                                 G, measure, initial_partition, threshold, max_level,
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

// =========================================================================
// grasp_communities
// =========================================================================

/**
 * @brief GRASP + Milano: multi-start with semi-greedy construction (Level 1).
 *
 * @details
 * Implements the GRASP (Greedy Randomized Adaptive Search Procedure)
 * framework integrated with Milano as the local-search phase.
 *
 * Each iteration consists of two phases:
 *
 * 1. **Semi-greedy construction** — `build_semi_greedy_partition` generates an
 *    initial partition P₀ by visiting the nodes in random order and choosing
 *    each node's assignment from a Restricted Candidate List (RCL) built with
 *    respect to the quality measure. The RCL configuration controls the
 *    randomisation; see RclConfig for the two supported flavours
 *    (cardinality-based top-k and value-based alpha-filter).
 *
 * 2. **Local search** — P₀ is passed to `milano_communities` (single seed) as
 *    `initial_partition`. Milano runs the hierarchical coarsening and the
 *    MoveNode sweep until convergence, optimising the quality measure.
 *
 * Repeated for every seed in `seeds`. The partition with the highest global
 * score across all iterations is returned.
 *
 * ### Difference from `milano_communities` (multi-seed)
 * `milano_communities` passes the same `initial_partition` to every restart,
 * diversifying only via the internal shuffle (`RndShuffle` seed).
 * `grasp_communities` generates a different initial partition for each
 * iteration via the semi-greedy construction, achieving deeper
 * diversification in the solution space.
 *
 * @tparam MeasureType  Measure type. Must satisfy `IsCommunityMeasure`.
 *                      Only `WeightType = double` (sequential mode).
 *
 * @param G              Input graph (not modified).
 * @param measure        Quality measure. Reinitialised internally at every
 *                       iteration via `init_graph`.
 * @param rcl_cfg        RCL configuration (cardinality top-k or value-based
 *                       alpha-filter; see RclConfig). Typical cardinality
 *                       values: 3–10 (Laguna et al., 2025).
 * @param threshold      Minimum gain threshold for `moveNode`.
 * @param max_level      Maximum number of sweeps per level in `moveNode`
 *                       (0 = unlimited).
 * @param collect_stats  If `true`, collects the per-community scores in the
 *                       final result.
 * @param seed           Seed for the random generator (any value,
 *                       including 0, is deterministic).
 * @param num_threads    Inner threads for `moveNode`
 *                       (1 = sequential, >1 = Hogwild!).
 *
 * @return MilanoResult  The partition with the highest global score found
 *                       across all iterations. `winning_seed` holds the seed
 *                       of the winning iteration.
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_communities(
                                             const Graph&     G,
                                             MeasureType&     measure,
                                             const RclConfig& rcl_cfg,
                                             double           threshold     = 0.0000001,
                                             std::uint64_t    max_level     = 0,
                                             bool             collect_stats = false,
                                             std::uint64_t    seed          = 0,
                                             std::size_t      num_threads   = 1)
{
    // Phase 1: semi-greedy construction of the initial partition.
    // init_graph reinitialises the measure's internal structures before
    // build_semi_greedy_partition, which calls start_level in place.
    measure.init_graph(G);
    Milano::Random construction_rng(seed);
    Partition p0 = build_semi_greedy_partition(G, measure, rcl_cfg, construction_rng, threshold);
    
    //std::fprintf(stderr, "[P0] alpha-seed=%llu  k=%zu  P0_size=%zu\n",
    //             (unsigned long long)seed, k, p0.size());   // <-- AGGIUNGI QUESTA
    
    
    // Phase 2: local search with Milano starting from P0.
    // milano_communities (single seed) reinitialises the measure internally
    // via init_graph, so the state left by build_semi_greedy_partition does
    // not interfere.
    return milano_communities(
                              G, measure, p0, threshold, max_level,
                              collect_stats, seed, num_threads);
}

/**
 * @brief Backward-compatible overload: cardinality-based RCL of size @p k.
 *        Delegates to the RclConfig-based primary; identical random stream,
 *        bit-for-bit reproducible against the previous implementation.
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_communities(
                                             const Graph&   G,
                                             MeasureType&   measure,
                                             std::size_t    k             = 5,
                                             double         threshold     = 0.0000001,
                                             std::uint64_t  max_level     = 0,
                                             bool           collect_stats = false,
                                             std::uint64_t  seed          = 0,
                                             std::size_t    num_threads   = 1)
{
    const RclConfig cfg{ .strategy = RclStrategy::cardinality, .k = k };
    return milano_grasp_communities(G, measure, cfg, threshold, max_level,
                                    collect_stats, seed, num_threads);
}

// =========================================================================
// milano_grasp_communities — multiple-seed wrapper
// =========================================================================

/**
 * @brief GRASP multi-restart wrapper: runs `milano_grasp_communities`
 *        (single seed) for each seed and returns the partition with the
 *        highest global score.
 *
 * @details
 * Replicates exactly the structure of the multi-seed wrapper of
 * `milano_communities`: each restart is independent and uses a different
 * seed that governs both the semi-greedy construction (RCL) and the
 * internal shuffle of `moveNode`. The measure is passed by reference and
 * fully reinitialised at every restart via `init_graph`/`start_level`, so
 * no state leaks between restarts.
 *
 * Outer parallelism over the restarts is handled at a higher level in
 * `execute_and_measure` via `std::jthread`; this function runs the restarts
 * sequentially.
 *
 * @tparam MeasureType  Measure type. Must satisfy `IsCommunityMeasure`.
 *                      Only `WeightType = double` (sequential mode).
 *
 * On top of the legacy loop, this configuration-driven primary adds:
 *  - **kappa early stop** — the loop terminates after
 *    `cfg.kappa_no_improve` consecutive iterations that fail to improve
 *    the incumbent (adaptation of the restart strategy of Laguna et al.
 *    2025, Sec. 4.2, to a seed-list budget; 0 = disabled, all seeds run).
 *  - **Reactive k** (Reactive GRASP) — with `cfg.reactive` and a
 *    cardinality RCL, each iteration draws k from `cfg.reactive_k_set`
 *    with probability proportional to
 *    (avg_quality(k) / best_quality)^reactive_delta after one warm-up
 *    round-robin pass. The draw uses a dedicated Random seeded from the
 *    first seed, so runs remain reproducible given the seed list.
 *
 * @param G              Input graph (not modified).
 * @param measure        Quality measure (reinitialised locally for each
 *                       restart via `init_graph`).
 * @param cfg            Exploration configuration: RCL flavour, kappa
 *                       early stop, reactive-k (see GraspConfig).
 * @param threshold      Minimum gain threshold for `moveNode`.
 * @param max_level      Maximum number of sweeps per level (0 = unlimited).
 * @param collect_stats  If `true`, collects the per-community scores.
 * @param seeds          Vector of seeds; one restart per element.
 * @param num_threads    Inner threads for `moveNode`.
 * @param out_candidates Optional sink: when non-null, every produced local
 *                       optimum is appended (used by the GRASP+PR wrapper
 *                       to avoid running the exploration twice).
 *
 * @return MilanoResult  The result of the restart with the highest global
 *                       score. `winning_seed` holds that restart's seed.
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_communities(
                                             const Graph&                       G,
                                             MeasureType&                       measure,
                                             const GraspConfig&                 cfg,
                                             double                             threshold     = 0.0000001,
                                             std::uint64_t                      max_level     = 0,
                                             bool                               collect_stats = false,
                                             const std::vector<std::uint64_t>&  seeds         = {0},
                                             std::size_t                        num_threads   = 1,
                                             std::vector<MilanoResult>*         out_candidates = nullptr)
{
    if (seeds.empty()) return {{}, {}, {}};
    
    MilanoResult best_result;
    double best_score = -std::numeric_limits<double>::infinity();
    
    // ---------------------------------------------------------------------
    // Reactive-k state (Prais-Ribeiro style, adapted to maximisation).
    // avg_quality is tracked per k; sampling weight w_i is proportional to
    // (avg_i / best)^delta. All state is O(|k_set|); the dedicated RNG
    // keeps the main seeds' streams untouched.
    // ---------------------------------------------------------------------
    const bool reactive = cfg.reactive
    && cfg.rcl.strategy == RclStrategy::cardinality
    && !cfg.reactive_k_set.empty();
    std::vector<double>      k_sum(reactive ? cfg.reactive_k_set.size() : 0, 0.0);
    std::vector<std::size_t> k_cnt(reactive ? cfg.reactive_k_set.size() : 0, 0);
    Milano::Random reactive_rng(seeds.front() ^ 0xa5a5a5a5a5a5a5a5ULL);
    
    auto draw_k_index = [&](std::size_t iter) -> std::size_t {
        const std::size_t nk = cfg.reactive_k_set.size();
        if (iter < nk) return iter; // warm-up: round-robin over the set
        double best_avg = 0.0;
        for (std::size_t i = 0; i < nk; ++i)
            if (k_cnt[i] > 0)
                best_avg = std::max(best_avg, k_sum[i] / static_cast<double>(k_cnt[i]));
        if (best_avg <= 0.0) // degenerate scores: fall back to uniform
            return static_cast<std::size_t>(reactive_rng.RndNextInt(0, nk - 1));
        double total = 0.0;
        std::vector<double> w(nk, 0.0); // nk is tiny (<=10): negligible
        for (std::size_t i = 0; i < nk; ++i) {
            const double avg = (k_cnt[i] > 0)
            ? k_sum[i] / static_cast<double>(k_cnt[i]) : best_avg;
            w[i] = std::pow(std::max(avg, 0.0) / best_avg, cfg.reactive_delta);
            total += w[i];
        }
        double r = reactive_rng.RndNext() * total;
        for (std::size_t i = 0; i < nk; ++i) {
            r -= w[i];
            if (r <= 0.0) return i;
        }
        return nk - 1;
    };
    
    std::size_t no_improve = 0;
    std::size_t iter       = 0;
    
    for (std::uint64_t current_seed : seeds) {
        
        RclConfig rcl_iter = cfg.rcl;
        std::size_t k_idx  = 0;
        if (reactive) {
            k_idx      = draw_k_index(iter);
            rcl_iter.k = cfg.reactive_k_set[k_idx];
        }
        ++iter;
        
        MilanoResult result = milano_grasp_communities(
                                                       G, measure, rcl_iter, threshold, max_level,
                                                       collect_stats, current_seed, num_threads);
        
        double score = 0.0;
        if (collect_stats) {
            for (double s : result.cluster_scores) score += s;
        } else {
            for (const auto& com : result.communities)
                score += measure.localScore(G, com);
        }
        
        if (reactive) {
            k_sum[k_idx] += score;
            k_cnt[k_idx] += 1;
        }
        
        const bool improved = (score > best_score);
        if (improved) {
            best_score               = score;
            best_result              = result; // copy: the sink may still need it
            best_result.winning_seed = current_seed;
            no_improve = 0;
        } else {
            ++no_improve;
        }
        
        if (out_candidates != nullptr && !result.communities.empty())
            out_candidates->push_back(std::move(result));
        
        // kappa early stop: budget saved once the incumbent stagnates.
        if (cfg.kappa_no_improve > 0 && no_improve >= cfg.kappa_no_improve)
            break;
    }
    
    return best_result;
}

/**
 * @brief Backward-compatible overload: plain multi-seed loop with a
 *        cardinality RCL of size @p k, no early stop, no reactive k.
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_communities(
                                             const Graph&                       G,
                                             MeasureType&                       measure,
                                             std::size_t                        k             = 5,
                                             double                             threshold     = 0.0000001,
                                             std::uint64_t                      max_level     = 0,
                                             bool                               collect_stats = false,
                                             const std::vector<std::uint64_t>&  seeds         = {0},
                                             std::size_t                        num_threads   = 1)
{
    GraspConfig cfg{};
    cfg.rcl = RclConfig{ .strategy = RclStrategy::cardinality, .k = k };
    return milano_grasp_communities(G, measure, cfg, threshold, max_level,
                                    collect_stats, seeds, num_threads);
}


/**
 * @brief GRASP + Path Relinking: combines multi-seed exploration with
 *        intensification via Path Relinking over the Elite Set.
 *
 * @details
 * The process is organised into two macro-phases:
 *
 *  1. **Exploration (multi-seed GRASP)**: generates a collection of
 *     independent high-quality solutions via `milano_grasp_communities`
 *     (value/cardinality RCL, reactive k, kappa early stop, per
 *     GraspConfig). Every local optimum is collected as an elite candidate
 *     through the sink parameter, so the exploration runs exactly once.
 *
 *  2. **Intensification (Path Relinking)**: `elite_set_path_relinking`
 *     with the given EliteConfig/PrConfig — Aiex admission rule,
 *     most-similar replacement, direction policy, truncated/GRPR walks,
 *     optional Evolutionary PR. Each pair uses a local copy of the
 *     measure, reinitialised independently to guarantee isolation.
 *
 *  3. **"Best only" refinement**: when `ecfg.refine_with_ls` is set, each
 *     PR output is polished by `milano_communities` (initial_partition =
 *     PR result, deterministic seed = pair hash) through a callable
 *     injected here; the injection point is what keeps the include graph
 *     acyclic (path_relinking.h never sees the local search).
 *
 * If a single seed is supplied, PR has no pairs to operate on: the GRASP
 * result is returned directly (degenerate path). The GRPR random stream is
 * seeded from the first seed, so the whole run is reproducible given the
 * seed list.
 *
 * @tparam MeasureType  Must satisfy `IsCommunityMeasure`.
 *
 * @param G              Input graph.
 * @param measure        Quality measure.
 * @param gcfg           Exploration configuration (see GraspConfig).
 * @param ecfg           Elite-set / design configuration (see EliteConfig).
 * @param pcfg           Per-relinking configuration (see PrConfig).
 * @param threshold      Convergence threshold for `moveNode`.
 * @param max_level      Maximum number of coarsening levels (0 = unlimited).
 * @param collect_stats  If true, populates `cluster_scores` in the result.
 * @param seeds          Seeds for the GRASP restarts; one restart per element.
 * @param num_threads    Inner threads for `moveNode` (1 = sequential).
 *
 * @return               Best solution found between GRASP and PR.
 *
 * @see elite_set_path_relinking
 * @see milano_grasp_communities
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_pr_communities(
                                                const Graph&                       G,
                                                MeasureType&                       measure,
                                                const GraspConfig&                 gcfg,
                                                const EliteConfig&                 ecfg,
                                                const PrConfig&                    pcfg,
                                                double                             threshold     = 1e-7,
                                                std::uint64_t                      max_level     = 0,
                                                bool                               collect_stats = false,
                                                const std::vector<std::uint64_t>&  seeds         = {0},
                                                std::size_t                        num_threads   = 1)
{
    if (seeds.empty()) return {{}, {}, {}};
    
    // Degenerate path: a single seed produces no pairs for PR.
    if (seeds.size() == 1) {
        return milano_grasp_communities(G, measure, gcfg, threshold, max_level,
                                        collect_stats, seeds, num_threads);
    }
    
    // 1. EXPLORATION PHASE: multi-seed GRASP → collection of candidates.
    //    The sink parameter collects every local optimum in one pass.
    std::vector<MilanoResult> candidates;
    candidates.reserve(seeds.size());
    (void)milano_grasp_communities(G, measure, gcfg, threshold, max_level,
                                   false, seeds, num_threads, &candidates);
    
    if (candidates.empty()) return {{}, {}, {}};
    
    // 2. INTENSIFICATION PHASE: Elite Set + Path Relinking.
    Milano::Random pr_rng(seeds.front() ^ 0x5bd1e9955bd1e995ULL);
    
    // "Best only" refinement callable: local search on the PR output,
    // starting exactly from that partition, with a deterministic seed
    // derived from the pair hash. A fresh measure copy isolates the state.
    auto refine = [&](const Partition& p0, std::uint64_t pr_seed) -> MilanoResult {
        MeasureType local = measure;
        return milano_communities(G, local, p0, threshold, max_level,
                                  false, pr_seed, num_threads);
    };
    
    MilanoResult best_pr_result =
    ecfg.refine_with_ls
    ? elite_set_path_relinking(G, measure, candidates, ecfg, pcfg,
                               pr_rng, refine)
    : elite_set_path_relinking(G, measure, candidates, ecfg, pcfg,
                               pr_rng);
    
    // Populate cluster_scores if requested.
    if (collect_stats && !best_pr_result.communities.empty()) {
        best_pr_result.cluster_scores.clear();
        best_pr_result.cluster_scores.reserve(best_pr_result.communities.size());
        for (const auto& com : best_pr_result.communities)
            best_pr_result.cluster_scores.push_back(measure.localScore(G, com));
    }
    
    return best_pr_result;
}

/**
 * @brief Backward-compatible overload: cardinality RCL of size @p k,
 *        static design, all ordered pairs, greedy full-length PR, no
 *        refinement. Same admission-rule upgrade as the legacy
 *        elite_set_path_relinking overload (Aiex condition 1 +
 *        most-similar replacement).
 */
template <IsCommunityMeasure MeasureType>
inline MilanoResult milano_grasp_pr_communities(
                                                const Graph&                       G,
                                                MeasureType&                       measure,
                                                std::size_t                        k             = 5,
                                                double                             threshold     = 1e-7,
                                                std::uint64_t                      max_level     = 0,
                                                bool                               collect_stats = false,
                                                const std::vector<std::uint64_t>&  seeds         = {0},
                                                std::size_t                        num_threads   = 1,
                                                std::size_t                        elite_size    = 10,
                                                double                             min_diversity = 0.1)
{
    GraspConfig gcfg{};
    gcfg.rcl = RclConfig{ .strategy = RclStrategy::cardinality, .k = k };
    const EliteConfig ecfg{ .elite_size    = elite_size,
            .min_diversity = min_diversity,
        .direction     = PrDirection::both };
    const PrConfig    pcfg{};
    return milano_grasp_pr_communities(G, measure, gcfg, ecfg, pcfg,
                                       threshold, max_level, collect_stats,
                                       seeds, num_threads);
}


} // namespace Milano
