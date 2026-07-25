/**
 * @file community_measure.h
 * @brief Quality measures (objective functions) for the Milano community-detection framework.
 *
 * @details
 * Adapted for the CSR-based UGraph interface (EdgeSpan / Edge{dst,wt}).
 * Supports both Sequential Execution (Zero-Cost Abstraction) and
 * Lock-Free Asynchronous Execution via AtomicDouble template injection.
 *
 * Each measure is a template on @c WeightType. With @c WeightType = double the
 * accumulators are plain scalars and every atomic helper collapses to a direct
 * operation (no synchronisation overhead). With @c WeightType = AtomicDouble the
 * same code path becomes safe for the lock-free asynchronous local search
 * (Hogwild!-style), at the cost of relaxed atomics. This single-source
 * monomorphisation is the "zero-cost abstraction" referenced throughout.
 *
 * All measures expose the same interface, statically enforced by the
 * @ref IsCommunityMeasure concept: @c init_graph, @c start_level, @c localScore,
 * @c globalScore, @c evaluate_move and @c update. The local-search core
 * (see milano_algorithm.h) accepts any type satisfying that concept.
 *
 * ### Measures
 *  1. @ref ModularityMeasure — classic Newman–Girvan modularity.
 *  2. @ref PersistenceMeasure — persistence quality (Milano method).
 *  3. @ref PersistenceModularityMeasure — persistence with a modularity-style penalty.
 *  4. @ref PersistenceModularityDensityMeasure — adds a tunable density factor.
 *
 * ### References
 *  - [Newman2004] M. E. J. Newman, M. Girvan. "Finding and evaluating community
 *    structure in networks." Physical Review E 69(2), 026113, 2004.
 *    DOI:10.1103/PhysRevE.69.026113.
 *  - [Newman2006] M. E. J. Newman. "Modularity and community structure in
 *    networks." PNAS 103(23), 8577–8582, 2006. DOI:10.1073/pnas.0601602103.
 *  - [Niu2011] F. Niu, B. Recht, C. Ré, S. J. Wright. "HOGWILD!: A Lock-Free
 *    Approach to Parallelizing Stochastic Gradient Descent." NIPS, 693–701, 2011.
 *    arXiv:1106.5730. (Motivates the relaxed-atomic, race-tolerant accumulators.)
 *  - [MilanoPersistence_TODO] Persistence-based quality measure: original to the
 *    Milano method. INSERT the project's own citation here once published.
 */

#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <concepts>
#include <stdexcept>
#include <atomic>
#include <type_traits>
#include "grafi.h"
#include "milano_types.h"

namespace Milano {
    
    
    // =========================================================================
    // HELPER PER LOCK-FREE ASINCRONO
    // =========================================================================
    
    /**
     * @struct AtomicDouble
     * @brief Copyable wrapper around @c std::atomic<double> usable as a vector element.
     *
     * @details
     * @c std::atomic is neither copy-constructible nor copy-assignable, which
     * prevents its direct use inside @c std::vector (whose @c assign / resize
     * require those operations). This wrapper restores value semantics by
     * performing relaxed loads/stores in the copy operations, so that an
     * @c std::vector<AtomicDouble> can be sized and copied like any other vector
     * while each element remains individually atomic for concurrent updates.
     *
     * Used as the @c WeightType of the measures when the local search runs in the
     * lock-free asynchronous (Hogwild!) mode. See [Niu2011] for the rationale of
     * tolerating benign races on sparse updates.
     */
    struct AtomicDouble {
        std::atomic<double> val{0.0};
        
        /// @brief Constructs a zero-initialised atomic.
        AtomicDouble() = default;
        /// @brief Constructs from an initial value @p v.
        explicit AtomicDouble(double v) : val(v) {}
        
        /// @brief Copy-constructs via a relaxed load of @p other (value semantics).
        AtomicDouble(const AtomicDouble& other) : val(other.val.load(std::memory_order_relaxed)) {}
        /// @brief Copy-assigns via relaxed load/store (value semantics).
        AtomicDouble& operator=(const AtomicDouble& other) {
            val.store(other.val.load(std::memory_order_relaxed), std::memory_order_relaxed);
            return *this;
        }
    };
    
    /**
     * @brief Reads a weight accumulator, atomically (relaxed) iff it is an AtomicDouble.
     * @tparam T Either @c double (direct read) or @c AtomicDouble (relaxed atomic load).
     * @param x The accumulator to read.
     * @return The current value as a @c double.
     * @details Compile-time dispatch via @c if @c constexpr; in the @c double case
     *          the call is a no-op wrapper and is fully inlined (zero overhead).
     */
    template <typename T>
    [[nodiscard]] inline double relaxed_load(const T& x) noexcept {
        if constexpr (std::is_same_v<T, AtomicDouble>) {
            return x.val.load(std::memory_order_relaxed);
        } else {
            return x;
        }
    }
    
    /**
     * @brief Adds @p amount to a weight accumulator, atomically (relaxed) iff AtomicDouble.
     * @tparam T Either @c double (direct @c +=) or @c AtomicDouble (relaxed @c fetch_add).
     * @param x Accumulator to update in place.
     * @param amount Quantity to add (may be negative).
     */
    template <typename T>
    inline void relaxed_add(T& x, double amount) noexcept {
        if constexpr (std::is_same_v<T, AtomicDouble>) {
            x.val.fetch_add(amount, std::memory_order_relaxed);
        } else {
            x += amount;
        }
    }
    
    /**
     * @brief Stores @p amount into a weight accumulator, atomically (relaxed) iff AtomicDouble.
     * @tparam T Either @c double (direct assignment) or @c AtomicDouble (relaxed @c store).
     * @param x Accumulator to overwrite.
     * @param amount New value.
     */
    template <typename T>
    inline void relaxed_store(T& x, double amount) noexcept {
        if constexpr (std::is_same_v<T, AtomicDouble>) {
            x.val.store(amount, std::memory_order_relaxed);
        } else {
            x = amount;
        }
    }
    
    // =========================================================================
    // Helper: O(n) build of the node→community lookup table.
    // =========================================================================
    
    /**
     * @brief Builds the node→community lookup table from a partition, in O(V).
     *
     * @param partition Vector of communities; @c partition[c] lists the vertices of community @c c.
     * @param num_nodes Number of vertices (sizes the output table).
     * @return A vector @c node2com of length @p num_nodes with @c node2com[u] = community id of @c u.
     *
     * @details Inverts the partition (community→nodes) into the dense per-node
     *          map (node→community) needed for O(1) community lookups during
     *          score accumulation. Vertices not covered by @p partition keep the
     *          default community id 0.
     */
    [[nodiscard]] inline std::vector<std::uint64_t>
    BuildNode2Com(const Partition& partition, std::uint64_t num_nodes)
    {
        std::vector<std::uint64_t> node2com(num_nodes, 0);
        for (std::uint64_t c = 0; c < static_cast<std::uint64_t>(partition.size()); ++c)
            for (auto u : partition[c])
                node2com[u] = c;
        return node2com;
    }
    
    // =========================================================================
    // GRAPH CONTEXT
    // =========================================================================
    
    /**
     * @struct GraphContext
     * @brief Per-level cache of vertex statistics shared with the measures.
     *
     * @details
     * Carries the graph pointer together with precomputed per-vertex degrees
     * (weighted strengths) and self-loop weights for the current coarsening
     * level. Passing this context to @c start_level lets each measure initialise
     * its community accumulators in a single pass without recomputing vertex
     * statistics from the CSR on every call.
     */
    struct GraphContext {
        const Graph* graph;                  ///< Non-owning pointer to the current (possibly coarsened) graph.
        std::vector<double> node_degrees;    ///< Weighted strength (degree) of each vertex.
        std::vector<double> self_loops;      ///< Self-loop weight of each vertex.
        
        /**
         * @brief Builds the context, taking ownership of the statistic vectors.
         * @param g Pointer to the graph (not owned; must outlive the context).
         * @param nd Per-vertex weighted degrees (moved in).
         * @param sl Per-vertex self-loop weights (moved in).
         */
        GraphContext(const Graph* g, std::vector<double> nd, std::vector<double> sl)
        : graph(g), node_degrees(std::move(nd)), self_loops(std::move(sl)) {}
    };
    
    // =========================================================================
    // C++20 CONCEPT FOR MEASURES
    // =========================================================================
    
    /**
     * @concept IsCommunityMeasure
     * @brief Compile-time contract every quality measure must satisfy.
     *
     * @details
     * Replaces runtime polymorphism (virtual dispatch) with static
     * polymorphism: the local-search core is templated on the measure type and
     * this concept guarantees, at compile time, the presence and signatures of
     * the required operations. A conforming measure exposes:
     *  - @c is_parallel_safe — static @c bool flag, true iff safe under the
     *    lock-free asynchronous local search (i.e. @c WeightType == AtomicDouble).
     *  - @c init_graph(G) — one-shot graph-level initialisation.
     *  - @c start_level(ctx, partition) — per-level accumulator initialisation.
     *  - @c localScore(G, com) — quality of a single community.
     *  - @c globalScore(G, partition) — quality of a whole partition.
     *  - @c evaluate_move(...) — incremental gain of moving a node between communities.
     *  - @c update(...) — commit of an accepted move to the accumulators.
     *
     * Enforcing the interface this way enables full inlining of the measure
     * inside the hot move-evaluation loop (zero-cost abstraction).
     */
    template <typename T>
    concept IsCommunityMeasure = requires(
                                          T measure,
                                          const Graph& G,
                                          const GraphContext& ctx,
                                          const Partition& partition,
                                          const std::vector<std::uint64_t>& com,
                                          std::uint64_t u, std::uint64_t old_com, std::uint64_t new_com,
                                          double degree_u, double wt_old, double wt_new, double self_loop_u, double gain)
    {
        { T::is_parallel_safe }                                                                 -> std::convertible_to<bool>;
        { measure.init_graph(G) }                                                               -> std::same_as<void>;
        { measure.start_level(ctx, partition) }                                                 -> std::same_as<void>;
        { measure.localScore(G, com) }                                                          -> std::convertible_to<double>;
        { measure.globalScore(G, partition) }                                                   -> std::convertible_to<double>;
        { measure.evaluate_move(u, old_com, new_com, degree_u, wt_old, wt_new, self_loop_u) }   -> std::convertible_to<double>;
        { measure.update(u, old_com, new_com, degree_u, wt_old, wt_new, self_loop_u, gain) }    -> std::same_as<void>;
    };
    
    // =========================================================================
    // MEASURE 1: CLASSIC MODULARITY
    // =========================================================================
    
    /**
     * @class ModularityMeasure
     * @brief Newman–Girvan modularity with an optional resolution parameter.
     *
     * @tparam WeightType @c double (sequential) or @c AtomicDouble (lock-free async).
     *
     * @details
     * Implements modularity Q = Σ_c [ e_c / m − γ (a_c / 2m)² ], where @c e_c is the
     * intra-community edge weight, @c a_c the total community strength, @c m the
     * total edge weight, and γ the resolution. With γ = 1 this is the standard
     * modularity of [Newman2004]; the resolution generalisation follows the
     * spectral/quality-function view of [Newman2006]. Incremental move evaluation
     * keeps a running per-community total strength @c Stot_ so that
     * @ref evaluate_move is O(1).
     *
     * @see [Newman2004], [Newman2006]
     */
    template <typename WeightType = double>
    class ModularityMeasure {
    private:
        double resolution_;                          ///< Resolution parameter γ (1.0 = classic modularity).
        double m_{0.0}, inv_m_{0.0}, inv_2m2_res_{0.0}; ///< Cached m, 1/m and γ/(2m²).
        std::vector<WeightType> Stot_;               ///< Per-community total strength (incremental accumulator).
        
    public:
        /// @brief True iff the accumulators are atomic (safe for lock-free async local search).
        static constexpr bool is_parallel_safe = std::is_same_v<WeightType, AtomicDouble>;
        
        /**
         * @brief Constructs the measure.
         * @param resolution Resolution γ; 1.0 reproduces classic Newman–Girvan modularity.
         */
        explicit ModularityMeasure(double resolution = 1.0)
        : resolution_(resolution) {}
        
        /**
         * @brief One-shot graph-level initialisation: caches m, 1/m and γ/(2m²).
         * @param original_G The full graph (provides total edge weight m).
         */
        void init_graph(const Graph& original_G) {
            m_ = original_G.TotalWeight();
            if (m_ > 0.0) {
                inv_m_       = 1.0 / m_;
                inv_2m2_res_ = resolution_ / (2.0 * m_ * m_);
            }
        }
        
        /**
         * @brief Initialises the per-community strength totals for the current level.
         * @param ctx Per-level vertex statistics (degrees, self-loops, graph pointer).
         * @param partition Current partition; @c Stot_[i] is filled with Σ degree over community i.
         */
        void start_level(const GraphContext& ctx, const Partition& partition) {
            std::uint64_t num_coms = partition.size();
            Stot_.assign(num_coms, WeightType(0.0));
            for (std::uint64_t i = 0; i < num_coms; ++i)
                for (auto u : partition[i]) relaxed_add(Stot_[i], ctx.node_degrees[u]);
        }
        
        /**
         * @brief Modularity contribution of a single community.
         * @param original_G The graph (for strengths and adjacency).
         * @param com Vertices forming the community.
         * @return e_c/m − γ(a_c/2m)², or 0 for an empty community / empty graph.
         * @note O(Σ deg(u)) over the community via a membership bitmap; intra-edges
         *       are counted once (each undirected edge contributes wt/2 from both ends).
         */
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const std::vector<std::uint64_t>& com) const {
            if (m_ == 0.0 || com.empty()) return 0.0;
            const std::uint64_t n = original_G.Size();
            
            // Reusable per-thread membership bitmap. thread_local makes it safe
            // even when the measure object is shared across threads in the
            // lock-free parallel local search (each thread owns its own copy),
            // and removes the per-call O(n) allocation of the previous version.
            thread_local std::vector<bool>          in_com;
            thread_local std::vector<std::uint64_t> touched;
            if (in_com.size() < n) in_com.resize(n, false);
            touched.clear();
            for (std::uint64_t u : com)
                if (u < n && !in_com[u]) { in_com[u] = true; touched.push_back(u); }
            
            double e_c = 0.0, a_c = 0.0;
            for (std::uint64_t u : com) {
                if (u >= n) continue;
                a_c += original_G.Strength(u);
                // Each undirected intra-edge is contributed wt/2 from both ends,
                // summing to wt. Valid because UGraph stores every edge
                // symmetrically (u appears in v's row and v in u's row).
                for (const auto& [v, wt] : original_G.EdgesOf(u))
                    if (v < n && in_com[v]) e_c += wt / 2.0;
            }
            
            for (std::uint64_t u : touched) in_com[u] = false;   // touched-reset
            return (e_c * inv_m_) - resolution_ * std::pow(a_c / (2.0 * m_), 2);
        }
        
        /**
         * @brief Modularity of a whole partition (sum of community contributions).
         * @param original_G The graph.
         * @param partition The partition to score.
         * @return Σ_c localScore(c).
         */
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const Partition& partition) const {
            if (m_ == 0.0) return 0.0;
            double q = 0.0;
            for (const auto& com : partition) q += localScore(original_G, com);
            return q;
        }
        
        /**
         * @brief Incremental modularity gain of moving vertex @p u from @p old_com to @p new_com.
         * @param u Vertex being moved (unused; signature is uniform across measures).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree (strength) of @p u.
         * @param wt_old Edge weight from @p u to its current community (excluding @p u).
         * @param wt_new Edge weight from @p u to the destination community.
         * @param self_loop_u Self-loop weight of @p u (unused for modularity).
         * @return ΔQ of the move, computed in O(1) from the cached community strengths.
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new,
                                                  [[maybe_unused]] double self_loop_u) const
        {
            if (m_ == 0.0) return 0.0;
            double stot_old_res = relaxed_load(Stot_[old_com]) - degree_u;
            double remove_cost  = -wt_old * inv_m_ + (stot_old_res * degree_u) * inv_2m2_res_;
            double stot_new_res = relaxed_load(Stot_[new_com]);
            double add_gain     =  wt_new * inv_m_ - (stot_new_res * degree_u) * inv_2m2_res_;
            return remove_cost + add_gain;
        }
        
        /**
         * @brief Commits an accepted move to the incremental accumulators.
         *
         * @details
         * For modularity the per-community state is the single accumulator
         * @c Stot_ (total strength of each community). Moving @p u out of
         * @p old_com and into @p new_com transfers its weighted degree between
         * the two totals; no other quantity needs updating, so the remaining
         * parameters are accepted only to satisfy the uniform measure signature.
         *
         * @param u           Vertex moved (not needed: the update is fully described
         *                    by @p degree_u and the two community ids).
         * @param old_com     Source community id (its total strength decreases).
         * @param new_com     Destination community id (its total strength increases).
         * @param degree_u    Weighted degree (strength) of @p u, moved from
         *                    @p old_com's total to @p new_com's.
         * @param wt_old      Unused for modularity (uniform signature).
         * @param wt_new      Unused for modularity (uniform signature).
         * @param self_loop_u Unused for modularity (uniform signature).
         * @param gain        Unused for modularity (uniform signature).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u,
                           [[maybe_unused]] double wt_old, [[maybe_unused]] double wt_new,
                           [[maybe_unused]] double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(Stot_[old_com], -degree_u);
            relaxed_add(Stot_[new_com], degree_u);
        }
    };
    
    // =========================================================================
    // MEASURE 2: CLASSIC PERSISTENCE
    // =========================================================================
    
    /**
     * @class PersistenceMeasure
     * @brief Persistence quality of a partition (Milano method).
     *
     * @tparam WeightType @c double (sequential) or @c AtomicDouble (lock-free async).
     *
     * @details
     * Scores each community by its persistence ratio @c 2·w_in / s_tot, where
     * @c w_in is the intra-community weight and @c s_tot the total community
     * strength — i.e. the fraction of a community's incident strength that stays
     * inside the community. The partition score is the sum over communities.
     * Maintains incremental per-community accumulators (@c in_wt_, @c tot_str_)
     * so that @ref evaluate_move is O(1).
     *
     * @note This measure is original to the Milano method; no external reference
     *       applies. See [MilanoPersistence_TODO] in the file header and replace
     *       it with the project's own citation once available.
     */
    template <typename WeightType = double>
    class PersistenceMeasure {
    private:
        std::vector<WeightType> in_wt_;     ///< Per-community intra-community weight w_in.
        std::vector<WeightType> tot_str_;   ///< Per-community total strength s_tot.
        
    public:
        /// @brief True iff the accumulators are atomic (safe for lock-free async local search).
        static constexpr bool is_parallel_safe = std::is_same_v<WeightType, AtomicDouble>;
        
        /// @brief Default constructor (no graph-level state to cache).
        PersistenceMeasure() = default;
        
        /**
         * @brief One-shot graph-level initialisation. No-op: persistence needs no global constant.
         * @param original_G Unused.
         */
        void init_graph([[maybe_unused]] const Graph& original_G) {}
        
        /**
         * @brief Initialises per-community accumulators (w_in, s_tot) for the current level.
         * @param ctx Per-level vertex statistics.
         * @param partition Current partition.
         * @details Single pass over the CSR; intra-community edges are counted once
         *          (wt/2 from each endpoint) plus self-loops.
         */
        void start_level(const GraphContext& ctx, const Partition& partition) {
            std::uint64_t num_coms = partition.size();
            in_wt_.assign(num_coms, WeightType(0.0));
            tot_str_.assign(num_coms, WeightType(0.0));
            
            auto node2com = BuildNode2Com(partition, ctx.graph->Size());
            
            for (std::uint64_t i = 0; i < num_coms; ++i) {
                if (partition[i].empty()) continue;
                double e_c = 0.0, s_c = 0.0;
                for (auto u : partition[i]) {
                    s_c += ctx.node_degrees[u];
                    e_c += ctx.self_loops[u];
                    for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
                        if (node2com[v] == i) e_c += wt / 2.0;
                }
                relaxed_store(in_wt_[i], e_c);
                relaxed_store(tot_str_[i], s_c);
            }
        }
        
        /**
         * @brief Persistence of a single community: 2·w_in / s_tot.
         * @param original_G The graph (for strengths and pairwise weights).
         * @param C Vertices forming the community.
         * @return The persistence ratio, or 0 for an empty community / zero strength.
         * @note Computed directly from pairwise weights in O(|C|²) lookups; used for
         *       standalone scoring (the hot loop uses the incremental path instead).
         */
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const std::vector<std::uint64_t>& C) const {
            if (C.empty()) return 0.0;
            const std::uint64_t n = original_G.Size();
            
            // Reusable per-thread membership bitmap (see ModularityMeasure for the
            // rationale of thread_local + touched-reset).
            thread_local std::vector<bool>          in_com;
            thread_local std::vector<std::uint64_t> touched;
            if (in_com.size() < n) in_com.resize(n, false);
            touched.clear();
            for (std::uint64_t u : C)
                if (u < n && !in_com[u]) { in_com[u] = true; touched.push_back(u); }
            
            double inner_weights = 0.0, inner_strength = 0.0;
            for (std::uint64_t u : C) {
                if (u >= n) continue;
                inner_strength += original_G.Strength(u);
                // Walk the CSR adjacency of u and keep only intra-community
                // neighbours, counting each undirected intra-edge ONCE. The
                // u < v guard is valid because UGraph stores every edge
                // symmetrically (u in v's row and v in u's row); the precondition
                // of no parallel edges (enforced in the UGraph constructor) makes
                // this sum equal to the previous O(|C|^2) pairwise version.
                for (const auto& [v, wt] : original_G.EdgesOf(u))
                    if (v < n && in_com[v] && u < v) inner_weights += wt;
            }
            
            for (std::uint64_t u : touched) in_com[u] = false;   // touched-reset
            return (inner_strength > 0) ? (2.0 * inner_weights) / inner_strength : 0.0;
        }
        
        /**
         * @brief Persistence of a whole partition (sum of community contributions).
         * @param original_G The graph.
         * @param partition The partition to score.
         * @return Σ_c localScore(c).
         */
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const Partition& partition) const {
            double q = 0.0;
            for (const auto& com : partition) q += localScore(original_G, com);
            return q;
        }
        
        /**
         * @brief Incremental persistence gain of moving vertex @p u from @p old_com to @p new_com.
         * @param u Vertex being moved (unused; uniform signature).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree (strength) of @p u.
         * @param wt_old Edge weight from @p u to the rest of its current community.
         * @param wt_new Edge weight from @p u to the destination community.
         * @param self_loop_u Self-loop weight of @p u.
         * @return Δ(persistence) of the move, as the change in the two affected
         *         communities' ratios, computed in O(1) from cached accumulators.
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new, double self_loop_u) const
        {
            double in_old  = relaxed_load(in_wt_[old_com]);
            double tot_old = relaxed_load(tot_str_[old_com]);
            double in_new  = relaxed_load(in_wt_[new_com]);
            double tot_new = relaxed_load(tot_str_[new_com]);
            
            double old_A_score = (tot_old > 0) ? (2.0 * in_old) / tot_old : 0.0;
            double old_B_score = (tot_new > 0) ? (2.0 * in_new) / tot_new : 0.0;
            
            double new_W_A    = in_old - wt_old - self_loop_u;
            double new_S_A    = tot_old - degree_u;
            double new_A_score = (new_S_A > 0) ? (2.0 * new_W_A) / new_S_A : 0.0;
            
            double new_W_B    = in_new + wt_new + self_loop_u;
            double new_S_B    = tot_new + degree_u;
            double new_B_score = (new_S_B > 0) ? (2.0 * new_W_B) / new_S_B : 0.0;
            
            return - old_A_score - old_B_score + new_A_score + new_B_score;
        }
        
        /**
         * @brief Commits an accepted move to the incremental accumulators (w_in, s_tot).
         * @param u Vertex moved (unused).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree of @p u.
         * @param wt_old Weight to the old community (removed, with self-loop).
         * @param wt_new Weight to the new community (added, with self-loop).
         * @param self_loop_u Self-loop weight of @p u.
         * @param gain Unused (uniform signature).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u, double wt_old, double wt_new, double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(in_wt_[old_com], -(wt_old + self_loop_u));
            relaxed_add(tot_str_[old_com], -degree_u);
            relaxed_add(in_wt_[new_com], wt_new + self_loop_u);
            relaxed_add(tot_str_[new_com], degree_u);
        }
    };
    
    // =========================================================================
    // MEASURE 3: PERSISTENCE + MODULARITY PENALTY
    // =========================================================================
    
    /**
     * @class PersistenceModularityMeasure
     * @brief Persistence quality with a modularity-style null-model penalty.
     *
     * @tparam WeightType @c double (sequential) or @c AtomicDouble (lock-free async).
     *
     * @details
     * Each community contributes @c (2·w_in / s_tot) − (s_tot / S), where @c S is
     * the total graph strength (2m). The first term is the persistence ratio (as
     * in @ref PersistenceMeasure); the subtracted term penalises oversized
     * communities, analogous to the expected-edges null model of modularity
     * [Newman2004]. Incremental accumulators make @ref evaluate_move O(1).
     *
     * @note The persistence component is original to the Milano method; see
     *       [MilanoPersistence_TODO]. The penalty term follows the modularity
     *       null-model intuition of [Newman2004].
     */
    template <typename WeightType = double>
    class PersistenceModularityMeasure {
    private:
        std::vector<WeightType> in_wt_;             ///< Per-community intra-community weight w_in.
        std::vector<WeightType> tot_str_;           ///< Per-community total strength s_tot.
        double total_graph_strength_{0.0};          ///< S = 2m (total graph strength).
        double inv_total_graph_strength_{0.0};      ///< 1/S, cached.
        
        /**
         * @brief Community score: persistence ratio minus the modularity-style penalty.
         * @param w_in Intra-community weight.
         * @param s_tot Total community strength.
         * @return (2·w_in / s_tot) − (s_tot / S), or 0 if @p s_tot ≤ 0.
         */
        [[nodiscard]] inline double calc_cluster_score(double w_in, double s_tot) const {
            if (s_tot <= 0) return 0.0;
            double p_score   = (2.0 * w_in) / s_tot;
            double m_penalty = s_tot * inv_total_graph_strength_;
            return p_score - m_penalty;
        }
        
    public:
        /// @brief True iff the accumulators are atomic (safe for lock-free async local search).
        static constexpr bool is_parallel_safe = std::is_same_v<WeightType, AtomicDouble>;
        
        /// @brief Default constructor; graph-level constants are set in @ref init_graph.
        PersistenceModularityMeasure()
        : total_graph_strength_(0.0), inv_total_graph_strength_(0.0) {}
        
        /**
         * @brief Caches the total graph strength S = 2m and its inverse.
         * @param original_G The full graph.
         */
        void init_graph(const Graph& original_G) {
            total_graph_strength_ = 2.0 * original_G.TotalWeight();
            if (total_graph_strength_ > 0)
                inv_total_graph_strength_ = 1.0 / total_graph_strength_;
        }
        
        /**
         * @brief Initialises per-community accumulators (w_in, s_tot) for the current level.
         * @param ctx Per-level vertex statistics.
         * @param partition Current partition.
         * @details Single CSR pass; intra-edges counted once (wt/2 per endpoint) plus self-loops.
         */
        void start_level(const GraphContext& ctx, const Partition& partition) {
            std::uint64_t num_coms = partition.size();
            in_wt_.assign(num_coms, WeightType(0.0));
            tot_str_.assign(num_coms, WeightType(0.0));
            
            auto node2com = BuildNode2Com(partition, ctx.graph->Size());
            
            for (std::uint64_t i = 0; i < num_coms; ++i) {
                if (partition[i].empty()) continue;
                double e_c = 0.0, s_c = 0.0;
                for (auto u : partition[i]) {
                    s_c += ctx.node_degrees[u];
                    e_c += ctx.self_loops[u];
                    for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
                        if (node2com[v] == i) e_c += wt / 2.0;
                }
                relaxed_store(in_wt_[i], e_c);
                relaxed_store(tot_str_[i], s_c);
            }
        }
        
        /**
         * @brief Score of a single community (persistence minus penalty).
         * @param original_G The graph.
         * @param C Vertices forming the community.
         * @return calc_cluster_score(w_in, s_tot), or 0 for an empty community.
         * @note Computes w_in, s_tot directly from pairwise weights in O(|C|²) lookups.
         */
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const std::vector<std::uint64_t>& C) const {
            if (C.empty()) return 0.0;
            const std::uint64_t n = original_G.Size();
            
            // Reusable per-thread membership bitmap (see ModularityMeasure).
            thread_local std::vector<bool>          in_com;
            thread_local std::vector<std::uint64_t> touched;
            if (in_com.size() < n) in_com.resize(n, false);
            touched.clear();
            for (std::uint64_t u : C)
                if (u < n && !in_com[u]) { in_com[u] = true; touched.push_back(u); }
            
            double inner_weights = 0.0, inner_strength = 0.0;
            for (std::uint64_t u : C) {
                if (u >= n) continue;
                inner_strength += original_G.Strength(u);
                // Each undirected intra-edge counted ONCE; u < v is valid because
                // UGraph stores edges symmetrically and forbids parallel edges.
                for (const auto& [v, wt] : original_G.EdgesOf(u))
                    if (v < n && in_com[v] && u < v) inner_weights += wt;
            }
            
            for (std::uint64_t u : touched) in_com[u] = false;   // touched-reset
            return calc_cluster_score(inner_weights, inner_strength);
        }
        
        /**
         * @brief Score of a whole partition (sum of community contributions).
         * @param original_G The graph.
         * @param partition The partition to score.
         * @return Σ_c localScore(c).
         */
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const Partition& partition) const {
            double q = 0.0;
            for (const auto& com : partition) q += localScore(original_G, com);
            return q;
        }
        
        /**
         * @brief Incremental gain of moving vertex @p u from @p old_com to @p new_com.
         * @param u Vertex being moved (unused; uniform signature).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree (strength) of @p u.
         * @param wt_old Edge weight from @p u to the rest of its current community.
         * @param wt_new Edge weight from @p u to the destination community.
         * @param self_loop_u Self-loop weight of @p u.
         * @return Change in the summed community scores, via @ref calc_cluster_score, in O(1).
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new, double self_loop_u) const
        {
            double in_old  = relaxed_load(in_wt_[old_com]);
            double tot_old = relaxed_load(tot_str_[old_com]);
            double in_new  = relaxed_load(in_wt_[new_com]);
            double tot_new = relaxed_load(tot_str_[new_com]);
            
            double old_A_score = calc_cluster_score(in_old, tot_old);
            double old_B_score = calc_cluster_score(in_new, tot_new);
            
            double new_W_A    = in_old - wt_old - self_loop_u;
            double new_S_A    = tot_old - degree_u;
            double new_A_score = calc_cluster_score(new_W_A, new_S_A);
            
            double new_W_B    = in_new + wt_new + self_loop_u;
            double new_S_B    = tot_new + degree_u;
            double new_B_score = calc_cluster_score(new_W_B, new_S_B);
            
            return - old_A_score - old_B_score + new_A_score + new_B_score;
        }
        
        /**
         * @brief Commits an accepted move to the incremental accumulators (w_in, s_tot).
         * @param u Vertex moved (unused).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree of @p u.
         * @param wt_old Weight to the old community (removed, with self-loop).
         * @param wt_new Weight to the new community (added, with self-loop).
         * @param self_loop_u Self-loop weight of @p u.
         * @param gain Unused (uniform signature).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u, double wt_old, double wt_new, double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(in_wt_[old_com], -(wt_old + self_loop_u));
            relaxed_add(tot_str_[old_com], -degree_u);
            relaxed_add(in_wt_[new_com], wt_new + self_loop_u);
            relaxed_add(tot_str_[new_com], degree_u);
        }
    };
    
    // =========================================================================
    // MEASURE 4: PERSISTENCE + MODULARITY PENALTY + DENSITY FACTOR
    // =========================================================================
    
    /**
     * @class PersistenceModularityDensityMeasure
     * @brief Persistence-with-penalty quality scaled by a tunable density factor.
     *
     * @tparam WeightType @c double (sequential) or @c AtomicDouble (lock-free async).
     *
     * @details
     * Extends @ref PersistenceModularityMeasure by multiplying the base score
     * @c (2·w_in/s_tot − s_tot/S) by a density factor @c (s_tot/S)^α, with
     * @c α = @c alpha_density ∈ [0,1]. The exponent α interpolates between the
     * pure persistence-minus-penalty objective (α = 0) and a strongly
     * density-weighted one (α = 1), letting the sweep over α trade off the size
     * and cohesion of recovered communities (this is the @c --alpha CLI parameter).
     *
     * @note The persistence component is original to the Milano method
     *       ([MilanoPersistence_TODO]); the penalty term follows the modularity
     *       null-model intuition of [Newman2004].
     */
    template <typename WeightType = double>
    class PersistenceModularityDensityMeasure {
    private:
        double alpha_density_;                       ///< Density exponent α ∈ [0,1].
        std::vector<WeightType> in_wt_;              ///< Per-community intra-community weight w_in.
        std::vector<WeightType> tot_str_;            ///< Per-community total strength s_tot.
        double total_graph_strength_{0.0};           ///< S = 2m (total graph strength).
        double inv_total_graph_strength_{0.0};       ///< 1/S, cached.
        
        /**
         * @brief Community score: (persistence − penalty) · (s_tot/S)^α.
         * @param w_in Intra-community weight.
         * @param s_tot Total community strength.
         * @return The density-weighted score, or 0 if @p s_tot ≤ 0 or S ≤ 0.
         */
        [[nodiscard]] inline double calc_cluster_score(double w_in, double s_tot) const {
            if (s_tot <= 0 || total_graph_strength_ <= 0) return 0.0;
            double p_score    = (2.0 * w_in) / s_tot;
            double m_penalty  = s_tot * inv_total_graph_strength_;
            double base_result = p_score - m_penalty;
            double density    = std::pow(s_tot * inv_total_graph_strength_, alpha_density_);
            return base_result * density;
        }
        
    public:
        /// @brief True iff the accumulators are atomic (safe for lock-free async local search).
        static constexpr bool is_parallel_safe = std::is_same_v<WeightType, AtomicDouble>;
        
        /**
         * @brief Constructs the measure with a density exponent.
         * @param alpha_density Density exponent α ∈ [0,1].
         * @throws std::runtime_error if @p alpha_density is outside [0,1].
         */
        explicit PersistenceModularityDensityMeasure(double alpha_density = 0.5)
        : alpha_density_(alpha_density),
        total_graph_strength_(0.0),
        inv_total_graph_strength_(0.0)
        {
            if (alpha_density_ < 0.0 || alpha_density_ > 1.0)
                throw std::runtime_error(
                                         "alpha_density must be strictly between 0.0 and 1.0");
        }
        
        /**
         * @brief Caches the total graph strength S = 2m and its inverse.
         * @param original_G The full graph.
         */
        void init_graph(const Graph& original_G) {
            total_graph_strength_ = 2.0 * original_G.TotalWeight();
            if (total_graph_strength_ > 0)
                inv_total_graph_strength_ = 1.0 / total_graph_strength_;
        }
        
        /**
         * @brief Initialises per-community accumulators (w_in, s_tot) for the current level.
         * @param ctx Per-level vertex statistics.
         * @param partition Current partition.
         * @details Single CSR pass; intra-edges counted once (wt/2 per endpoint) plus self-loops.
         */
        void start_level(const GraphContext& ctx, const Partition& partition) {
            std::uint64_t num_coms = partition.size();
            in_wt_.assign(num_coms, WeightType(0.0));
            tot_str_.assign(num_coms, WeightType(0.0));
            
            auto node2com = BuildNode2Com(partition, ctx.graph->Size());
            
            for (std::uint64_t i = 0; i < num_coms; ++i) {
                if (partition[i].empty()) continue;
                double e_c = 0.0, s_c = 0.0;
                for (auto u : partition[i]) {
                    s_c += ctx.node_degrees[u];
                    e_c += ctx.self_loops[u];
                    for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
                        if (node2com[v] == i) e_c += wt / 2.0;
                }
                relaxed_store(in_wt_[i], e_c);
                relaxed_store(tot_str_[i], s_c);
            }
        }
        
        /**
         * @brief Density-weighted score of a single community.
         * @param original_G The graph.
         * @param C Vertices forming the community.
         * @return calc_cluster_score(w_in, s_tot), or 0 for an empty community.
         * @note Computes w_in, s_tot directly from pairwise weights in O(|C|²) lookups.
         */
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const std::vector<std::uint64_t>& C) const {
            if (C.empty()) return 0.0;
            const std::uint64_t n = original_G.Size();
            
            // Reusable per-thread membership bitmap (see ModularityMeasure).
            thread_local std::vector<bool>          in_com;
            thread_local std::vector<std::uint64_t> touched;
            if (in_com.size() < n) in_com.resize(n, false);
            touched.clear();
            for (std::uint64_t u : C)
                if (u < n && !in_com[u]) { in_com[u] = true; touched.push_back(u); }
            
            double inner_weights = 0.0, inner_strength = 0.0;
            for (std::uint64_t u : C) {
                if (u >= n) continue;
                inner_strength += original_G.Strength(u);
                // Each undirected intra-edge counted ONCE; u < v is valid because
                // UGraph stores edges symmetrically and forbids parallel edges.
                for (const auto& [v, wt] : original_G.EdgesOf(u))
                    if (v < n && in_com[v] && u < v) inner_weights += wt;
            }
            
            for (std::uint64_t u : touched) in_com[u] = false;   // touched-reset
            return calc_cluster_score(inner_weights, inner_strength);
        }
        
        /**
         * @brief Score of a whole partition (sum of community contributions).
         * @param original_G The graph.
         * @param partition The partition to score.
         * @return Σ_c localScore(c).
         */
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const Partition& partition) const {
            double q = 0.0;
            for (const auto& com : partition) q += localScore(original_G, com);
            return q;
        }
        
        /**
         * @brief Incremental gain of moving vertex @p u from @p old_com to @p new_com.
         * @param u Vertex being moved (unused; uniform signature).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree (strength) of @p u.
         * @param wt_old Edge weight from @p u to the rest of its current community.
         * @param wt_new Edge weight from @p u to the destination community.
         * @param self_loop_u Self-loop weight of @p u.
         * @return Change in the summed density-weighted community scores, in O(1).
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new, double self_loop_u) const
        {
            double in_old  = relaxed_load(in_wt_[old_com]);
            double tot_old = relaxed_load(tot_str_[old_com]);
            double in_new  = relaxed_load(in_wt_[new_com]);
            double tot_new = relaxed_load(tot_str_[new_com]);
            
            double old_A_score = calc_cluster_score(in_old, tot_old);
            double old_B_score = calc_cluster_score(in_new, tot_new);
            
            double new_W_A    = in_old - wt_old - self_loop_u;
            double new_S_A    = tot_old - degree_u;
            double new_A_score = calc_cluster_score(new_W_A, new_S_A);
            
            double new_W_B    = in_new + wt_new + self_loop_u;
            double new_S_B    = tot_new + degree_u;
            double new_B_score = calc_cluster_score(new_W_B, new_S_B);
            
            return - old_A_score - old_B_score + new_A_score + new_B_score;
        }
        
        /**
         * @brief Commits an accepted move to the incremental accumulators (w_in, s_tot).
         * @param u Vertex moved (unused).
         * @param old_com Source community id.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree of @p u.
         * @param wt_old Weight to the old community (removed, with self-loop).
         * @param wt_new Weight to the new community (added, with self-loop).
         * @param self_loop_u Self-loop weight of @p u.
         * @param gain Unused (uniform signature).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u, double wt_old, double wt_new, double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(in_wt_[old_com], -(wt_old + self_loop_u));
            relaxed_add(tot_str_[old_com], -degree_u);
            relaxed_add(in_wt_[new_com], wt_new + self_loop_u);
            relaxed_add(tot_str_[new_com], degree_u);
        }
    };
    
} // namespace Milano
