/**
 * @file community_measure.h
 * @brief Quality measures (objective functions) for the Milano community-detection framework.
 *
 * @details
 * Adapted for the CSR-based UGraph interface (EdgeRange / Edge{dst,wt}).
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
 * A measure may also expose the optional fast path @ref HasMoveSource, used by
 * moveNode through @ref VertexMoveGain: the source-side terms of the gain are
 * computed once per vertex instead of once per candidate. The sNAP measure does,
 * and in sequential mode it also caches the current score of every community, so
 * a candidate costs one power instead of four (results are bit-identical).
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
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <atomic>
#include <type_traits>
#include "grafi.h"
#include "milano_types.h"
#include "snap_kernel.h"   // shared Scaled-NAP kernel (single source of truth)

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
     * @tparam T Either @c double (direct @c +=) or @c AtomicDouble (relaxed atomic addition).
     * @param x Accumulator to update in place.
     * @param amount Quantity to add (may be negative).
     * @details The atomic addition is the compare-and-exchange loop to which
     *          compilers translate @c fetch_add on a @c double. It is written out
     *          because the macOS standard libraries in use on CRAN do not provide
     *          that member for floating-point types.
     */
    template <typename T>
    inline void relaxed_add(T& x, double amount) noexcept {
        if constexpr (std::is_same_v<T, AtomicDouble>) {
            double old = x.val.load(std::memory_order_relaxed);
            while (!x.val.compare_exchange_weak(old, old + amount, std::memory_order_relaxed)) {}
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
     * @param partition Communities: a @c Partition or any type with @c size() and
     *                  @c operator[] (e.g. Milano::FlatPartition); @c partition[c]
     *                  lists the vertices of community @c c.
     * @param num_nodes Number of vertices (sizes the output table).
     * @return A vector @c node2com of length @p num_nodes with @c node2com[u] = community id of @c u.
     *
     * @details Inverts the partition (community→nodes) into the dense per-node
     *          map (node→community) needed for O(1) community lookups during
     *          score accumulation. Vertices not covered by @p partition keep the
     *          default community id 0.
     */
    template <class PartitionLike>
    [[nodiscard]] inline std::vector<std::uint64_t>
    BuildNode2Com(const PartitionLike& partition, std::uint64_t num_nodes)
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
     *  - @c start_level(ctx, partition) — per-level accumulator initialisation;
     *    a template on the partition type, since moveNode passes a
     *    Milano::FlatPartition (the concept checks it with a @c Partition).
     *  - @c localScore(G, com) — quality of a single community.
     *  - @c globalScore(G, partition) — quality of a whole partition.
     *  - @c evaluate_move(...) — incremental gain of moving a node between communities.
     *  - @c gain_error(...) — bound on the rounding error of that gain (see @ref kGainError).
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
        { T::is_parallel_safe }                                                                 -> core::ConvertibleTo<bool>;
        { measure.init_graph(G) }                                                               -> core::SameAs<void>;
        { measure.start_level(ctx, partition) }                                                 -> core::SameAs<void>;
        { measure.localScore(G, com) }                                                          -> core::ConvertibleTo<double>;
        { measure.globalScore(G, partition) }                                                   -> core::ConvertibleTo<double>;
        { measure.evaluate_move(u, old_com, new_com, degree_u, wt_old, wt_new, self_loop_u) }   -> core::ConvertibleTo<double>;
        { measure.gain_error(old_com, new_com, degree_u) }                                      -> core::ConvertibleTo<double>;
        { measure.update(u, old_com, new_com, degree_u, wt_old, wt_new, self_loop_u, gain) }    -> core::SameAs<void>;
    };

    /**
     * @brief Constant of the bound on the rounding error of a computed gain.
     *
     * @details
     * A gain is (value of the two communities after the move) − (value before).
     * With exact weight sums (integer weights), the computed value of a
     * community differs from the exact one by at most 4.5·ε·T, where T bounds its
     * terms (ε = 2^-52): 2w/s ≤ 1 and s/S ≤ 1 carry at most three roundings, the
     * density factor (s/S)^α at most four. T grows with the strength, so the
     * four values and the three additions of a move stay within
     * 11·ε·(T(old community) + T(new community with the vertex)); 16 leaves a
     * margin. Each measure gives its T in @c gain_error.
     */
    inline constexpr double kGainError = 16.0 * std::numeric_limits<double>::epsilon();

    /**
     * @concept HasMoveSource
     * @brief Optional fast path of the move evaluation (HPC).
     *
     * @details
     * The gain of moving @c u from community A to community B has terms that
     * depend only on @c u and A (the score of A before and after @c u leaves) and
     * terms that depend on B. moveNode evaluates every neighbouring community B of
     * the same vertex, so the A terms can be computed once per vertex instead of
     * once per candidate. A measure opts in by exposing
     *  - a type @c MoveSource holding the A terms,
     *  - @c move_source(old_com, degree_u, wt_old, self_loop_u) computing them,
     *  - @c evaluate_move_from(src, new_com, degree_u, wt_new, self_loop_u),
     * which must return, bit for bit, what @c evaluate_move returns for the same move.
     */
    template <typename T>
    concept HasMoveSource = requires(const T& measure, const typename T::MoveSource& src,
                                     std::uint64_t com, double degree_u, double wt, double self_loop_u)
    {
        { measure.move_source(com, degree_u, wt, self_loop_u) }             -> core::SameAs<typename T::MoveSource>;
        { measure.evaluate_move_from(src, com, degree_u, wt, self_loop_u) } -> core::ConvertibleTo<double>;
    };

    namespace detail {
        template <typename T> struct move_source_of { struct type {}; };
        template <HasMoveSource T> struct move_source_of<T> { using type = typename T::MoveSource; };
    }

    /**
     * @class VertexMoveGain
     * @brief Gains of moving one vertex to each of its candidate communities.
     *
     * @details
     * Built once per visited vertex. With a measure exposing @ref HasMoveSource the
     * source-side terms are computed at the first candidate (a vertex with no
     * candidate costs nothing) and reused for the others; otherwise every call
     * forwards to @c evaluate_move. The gains are the same in both cases.
     */
    template <IsCommunityMeasure MeasureType>
    class VertexMoveGain {
    public:
        VertexMoveGain(const MeasureType& measure, std::uint64_t u, std::uint64_t old_com,
                       double degree_u, double wt_old, double self_loop_u) noexcept
        : m_(measure), u_(u), old_com_(old_com), degree_(degree_u), wt_old_(wt_old), self_(self_loop_u) {}

        /// @brief Gain of moving the vertex to @p new_com, with weight @p wt_new toward it.
        [[nodiscard]] inline double operator()(std::uint64_t new_com, double wt_new) {
            if constexpr (HasMoveSource<MeasureType>) {
                if (!ready_) {
                    src_   = m_.move_source(old_com_, degree_, wt_old_, self_);
                    ready_ = true;
                }
                return m_.evaluate_move_from(src_, new_com, degree_, wt_new, self_);
            } else {
                return m_.evaluate_move(u_, old_com_, new_com, degree_, wt_old_, wt_new, self_);
            }
        }

    private:
        const MeasureType& m_;
        std::uint64_t u_, old_com_;
        double degree_, wt_old_, self_;
        typename detail::move_source_of<MeasureType>::type src_{};
        bool ready_ = false;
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
     * keeps the internal weight @c Ein_ and the total strength @c Stot_ of each
     * community, so that @ref evaluate_move is O(1). The gain of a move is the
     * change of the two community values, (after) − (before), as for the other
     * measures (see @ref evaluate_move).
     *
     * @see [Newman2004], [Newman2006]
     */
    template <typename WeightType = double>
    class ModularityMeasure {
    private:
        double resolution_;                          ///< Resolution parameter γ (1.0 = classic modularity).
        double m_{0.0}, inv_m_{0.0};                 ///< Cached m and 1/m.
        std::vector<WeightType> Ein_;                ///< Per-community internal weight e_c (incremental accumulator).
        std::vector<WeightType> Stot_;               ///< Per-community total strength (incremental accumulator).
        
    public:
        /// @brief Value of one community: e_c/m − γ(a_c/2m)², 0 for an empty graph.
        ///        The same expression as @ref localScore.
        [[nodiscard]] inline double community_value(double e_c, double a_c) const {
            if (m_ == 0.0) return 0.0;
            const double q = a_c / (2.0 * m_);
            return (e_c * inv_m_) - resolution_ * (q * q);   // q*q: the correctly rounded square
        }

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
            if (m_ > 0.0) inv_m_ = 1.0 / m_;
        }
        
        /**
         * @brief Initialises the per-community accumulators for the current level.
         * @param ctx Per-level vertex statistics (degrees, self-loops, graph pointer).
         * @param partition Current partition; @c Ein_[i] and @c Stot_[i] get the
         *        internal weight and the total strength of community i.
         */
        template <class PartitionLike>
        void start_level(const GraphContext& ctx, const PartitionLike& partition) {
            start_level(ctx, partition, BuildNode2Com(partition, ctx.graph->Size()));
        }

        /// @brief start_level with the labels of @p partition given by the caller
        ///        (see the density measure). Same result.
        template <class PartitionLike, class Labels>
        void start_level(const GraphContext& ctx, const PartitionLike& partition,
                         const Labels& node2com) {
            std::uint64_t num_coms = partition.size();
            Ein_.assign(num_coms, WeightType(0.0));
            Stot_.assign(num_coms, WeightType(0.0));
            for (std::uint64_t i = 0; i < num_coms; ++i) {
                if (partition[i].empty()) continue;
                double e_c = 0.0, s_c = 0.0;
                for (auto u : partition[i]) {
                    s_c += ctx.node_degrees[u];
                    e_c += ctx.self_loops[u];
                    for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
                        if (node2com[v] == i) e_c += wt / 2.0;
                }
                relaxed_store(Ein_[i], e_c);
                relaxed_store(Stot_[i], s_c);
            }
        }
        
        /**
         * @brief Modularity contribution of a single community.
         * @param original_G The graph (for strengths and adjacency).
         * @param com Vertices forming the community.
         * @return e_c/m − γ(a_c/2m)², or 0 for an empty community / empty graph.
         * @note O(Σ deg(u)) over the community via a membership bitmap; intra-edges
         *       are counted once (each undirected edge contributes wt/2 from both ends).
         */
        template <class Community>
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const Community& com) const {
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
            const double q = a_c / (2.0 * m_);
            return (e_c * inv_m_) - resolution_ * (q * q);   // q*q: the correctly rounded square
        }
        
        /**
         * @brief Modularity of a whole partition (sum of community contributions).
         * @param original_G The graph.
         * @param partition The partition to score.
         * @return Σ_c localScore(c).
         */
        template <class PartitionLike>
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const PartitionLike& partition) const {
            if (m_ == 0.0) return 0.0;
            double q = 0.0;
            for (std::size_t c = 0; c < partition.size(); ++c) q += localScore(original_G, partition[c]);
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
         * @param self_loop_u Self-loop weight of @p u.
         * @return ΔQ of the move, (value of the two communities after) − (before), in O(1).
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new,
                                                  double self_loop_u) const
        {
            if (m_ == 0.0) return 0.0;
            const double e_old = relaxed_load(Ein_[old_com]), s_old = relaxed_load(Stot_[old_com]);
            const double e_new = relaxed_load(Ein_[new_com]), s_new = relaxed_load(Stot_[new_com]);
            const double before = community_value(e_old, s_old) + community_value(e_new, s_new);
            const double after  = community_value(e_old - wt_old - self_loop_u, s_old - degree_u)
                                + community_value(e_new + wt_new + self_loop_u, s_new + degree_u);
            // (after) - (before): the reverse move gets exactly the opposite gain
            // and a tie exactly 0, so a strict threshold cannot cycle.
            return after - before;
        }
        
        /**
         * @brief Bound on the rounding error of @ref evaluate_move (see @ref kGainError):
         *        a computed gain above it is a true gain.
         * @param old_com Community the vertex leaves.
         * @param new_com Community the vertex enters.
         * @param degree_u Strength of the vertex.
         */
        [[nodiscard]] inline double gain_error(std::uint64_t old_com, std::uint64_t new_com, double degree_u) const {
            if (m_ == 0.0) return 0.0;
            // Terms of community_value: e_c/m <= q and gamma·q², with q = a_c/2m.
            const auto terms = [this](double a_c) {
                const double q = a_c / (2.0 * m_);
                return q + resolution_ * (q * q);
            };
            return kGainError * (terms(relaxed_load(Stot_[old_com]))
                                 + terms(relaxed_load(Stot_[new_com]) + degree_u));
        }

        /**
         * @brief Commits an accepted move to the incremental accumulators.
         *
         * @details
         * Moving @p u out of @p old_com and into @p new_com transfers its weighted
         * degree between the two totals and its edges (and self-loop) between
         * the two internal weights.
         *
         * @param u           Vertex moved (not needed: the update is fully described
         *                    by @p degree_u and the two community ids).
         * @param old_com     Source community id (its total strength decreases).
         * @param new_com     Destination community id (its total strength increases).
         * @param degree_u    Weighted degree (strength) of @p u, moved from
         *                    @p old_com's total to @p new_com's.
         * @param wt_old      Weight to the old community (removed, with the self-loop).
         * @param wt_new      Weight to the new community (added, with the self-loop).
         * @param self_loop_u Self-loop weight of @p u.
         * @param gain        Unused (uniform signature).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u, double wt_old, double wt_new,
                           double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(Ein_[old_com], -(wt_old + self_loop_u));
            relaxed_add(Stot_[old_com], -degree_u);
            relaxed_add(Ein_[new_com], wt_new + self_loop_u);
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
        /// @brief Value of one community: 2·w_in/s_tot, 0 if s_tot ≤ 0 (as in @ref localScore).
        [[nodiscard]] inline double community_value(double w_in, double s_tot) const {
            return (s_tot > 0) ? (2.0 * w_in) / s_tot : 0.0;
        }
    private:
        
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
        template <class PartitionLike>
        void start_level(const GraphContext& ctx, const PartitionLike& partition) {
            start_level(ctx, partition, BuildNode2Com(partition, ctx.graph->Size()));
        }

        /// @brief start_level with the labels of @p partition given by the caller
        ///        (node2com[u] = community of u, 0 for a node the partition does
        ///        not cover, as BuildNode2Com builds them): moveNode passes the
        ///        labels it has just built, so they are not built twice. Same result.
        template <class PartitionLike, class Labels>
        void start_level(const GraphContext& ctx, const PartitionLike& partition,
                         const Labels& node2com) {
            std::uint64_t num_coms = partition.size();
            in_wt_.assign(num_coms, WeightType(0.0));
            tot_str_.assign(num_coms, WeightType(0.0));
            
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
        template <class Community>
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const Community& C) const {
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
        template <class PartitionLike>
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const PartitionLike& partition) const {
            double q = 0.0;
            for (std::size_t c = 0; c < partition.size(); ++c) q += localScore(original_G, partition[c]);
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
            
            double old_A_score = community_value(in_old, tot_old);
            double old_B_score = community_value(in_new, tot_new);
            
            double new_A_score = community_value(in_old - wt_old - self_loop_u, tot_old - degree_u);
            double new_B_score = community_value(in_new + wt_new + self_loop_u, tot_new + degree_u);
            
            // (after) - (before): the reverse move gets exactly the opposite gain
            // and a tie exactly 0, so a strict threshold cannot cycle.
            return (new_A_score + new_B_score) - (old_A_score + old_B_score);
        }
        
        /**
         * @brief Bound on the rounding error of @ref evaluate_move (see @ref kGainError):
         *        a computed gain above it is a true gain.
         * @param old_com Community the vertex leaves.
         * @param new_com Community the vertex enters.
         * @param degree_u Strength of the vertex.
         */
        [[nodiscard]] inline double gain_error([[maybe_unused]] std::uint64_t old_com, [[maybe_unused]] std::uint64_t new_com,
                                               [[maybe_unused]] double degree_u) const {
            return 2.0 * kGainError;   // the terms of community_value are at most 1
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
        /// @brief Value of one community (see calc_cluster_score).
        [[nodiscard]] inline double community_value(double w_in, double s_tot) const {
            return calc_cluster_score(w_in, s_tot);
        }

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
        template <class PartitionLike>
        void start_level(const GraphContext& ctx, const PartitionLike& partition) {
            start_level(ctx, partition, BuildNode2Com(partition, ctx.graph->Size()));
        }

        /// @brief start_level with the labels of @p partition given by the caller
        ///        (node2com[u] = community of u, 0 for a node the partition does
        ///        not cover, as BuildNode2Com builds them): moveNode passes the
        ///        labels it has just built, so they are not built twice. Same result.
        template <class PartitionLike, class Labels>
        void start_level(const GraphContext& ctx, const PartitionLike& partition,
                         const Labels& node2com) {
            std::uint64_t num_coms = partition.size();
            in_wt_.assign(num_coms, WeightType(0.0));
            tot_str_.assign(num_coms, WeightType(0.0));
            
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
        template <class Community>
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const Community& C) const {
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
        template <class PartitionLike>
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const PartitionLike& partition) const {
            double q = 0.0;
            for (std::size_t c = 0; c < partition.size(); ++c) q += localScore(original_G, partition[c]);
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
            
            // (after) - (before): the reverse move gets exactly the opposite gain
            // and a tie exactly 0, so a strict threshold cannot cycle.
            return (new_A_score + new_B_score) - (old_A_score + old_B_score);
        }
        
        /**
         * @brief Bound on the rounding error of @ref evaluate_move (see @ref kGainError):
         *        a computed gain above it is a true gain.
         * @param old_com Community the vertex leaves.
         * @param new_com Community the vertex enters.
         * @param degree_u Strength of the vertex.
         */
        [[nodiscard]] inline double gain_error([[maybe_unused]] std::uint64_t old_com, [[maybe_unused]] std::uint64_t new_com,
                                               [[maybe_unused]] double degree_u) const {
            return 2.0 * kGainError;   // the terms of community_value are at most 1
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
        double total_graph_strength_{0.0};           ///< S = 2m (total graph strength).
        double inv_total_graph_strength_{0.0};       ///< 1/S, cached.

        /// @brief Current scores are cached only in sequential mode: under Hogwild!
        ///        a cache could not be kept consistent with the two accumulators
        ///        without locks, so there the score is recomputed from them.
        static constexpr bool cache_scores_ = !std::is_same_v<WeightType, AtomicDouble>;

        /// @brief State of one community, kept together: a move reads w_in, s_tot
        ///        and the cached score of the same community, so one record (one
        ///        cache line in most cases) replaces three separate arrays.
        struct ComState {
            WeightType in{0.0};    ///< Intra-community weight w_in.
            WeightType tot{0.0};   ///< Total strength s_tot.
            double score{0.0};     ///< = calc_cluster_score(w_in, s_tot) (sequential only; unused under Hogwild!).
        };
        std::vector<ComState> com_;                  ///< Per-community state.
        objkernel::DensityTable density_table_;      ///< Exact cache of (s_tot/S)^α for integer strengths.

        /**
         * @brief Community score: (persistence − penalty) · (s_tot/S)^α.
         * @param w_in Intra-community weight.
         * @param s_tot Total community strength.
         * @return The density-weighted score, or 0 if @p s_tot ≤ 0 or S ≤ 0.
         * @details Delegates to the shared Scaled-NAP kernel (single source of
         *          truth), with the density factor read from the table prepared
         *          by @ref init_graph: equal bit for bit to computing it.
         */
        [[nodiscard]] inline double calc_cluster_score(double w_in, double s_tot) const {
            return objkernel::snap_cluster_score(w_in, s_tot, inv_total_graph_strength_,
                                                 alpha_density_, density_table_);
        }

        /**
         * @brief Current score of community @p c, whose accumulators read @p w_in and @p s_tot.
         * @details Sequential: the cached value, equal bit for bit to
         *          calc_cluster_score(w_in, s_tot) because the cache is refreshed from
         *          the stored accumulators whenever they change. Hogwild!: recomputed.
         */
        [[nodiscard]] inline double current_score(std::uint64_t c, double w_in, double s_tot) const {
            if constexpr (cache_scores_) { (void)w_in; (void)s_tot; return com_[c].score; }
            else return calc_cluster_score(w_in, s_tot);
        }

        /// @brief Refreshes the cached score of community @p c from its accumulators (sequential only).
        inline void refresh_score(std::uint64_t c) {
            if constexpr (cache_scores_)
                com_[c].score = calc_cluster_score(relaxed_load(com_[c].in), relaxed_load(com_[c].tot));
        }

    public:
        /// @brief Value of one community (see calc_cluster_score).
        [[nodiscard]] inline double community_value(double w_in, double s_tot) const {
            return calc_cluster_score(w_in, s_tot);
        }

        /// @brief Asks the cache for the state of community @p c, which a move
        ///        evaluation is about to read (used by moveNode's prefetch; no
        ///        effect on the values).
        inline void prefetch_community(std::uint64_t c) const noexcept {
            core::prefetch(com_.data() + c);
        }

        /// @brief Source-side terms of a move (see @ref HasMoveSource): score of the
        ///        current community before and after the vertex leaves it.
        struct MoveSource {
            double old_score{0.0};
            double new_score{0.0};
        };

        /// @brief True iff the accumulators are atomic (safe for lock-free async local search).
        static constexpr bool is_parallel_safe = std::is_same_v<WeightType, AtomicDouble>;
        
        /**
         * @brief Constructs the measure with a density exponent.
         * @param alpha_density Density exponent α ∈ [0,1].
         * @throws std::runtime_error if @p alpha_density is outside [0,1]
         *         or NaN (0 and 1 are accepted).
         */
        explicit PersistenceModularityDensityMeasure(double alpha_density = 0.5)
        : alpha_density_(alpha_density),
        total_graph_strength_(0.0),
        inv_total_graph_strength_(0.0)
        {
            // Written as !(in range) so that NaN, which fails every
            // comparison, is rejected too.
            if (!(alpha_density_ >= 0.0 && alpha_density_ <= 1.0)) {
                std::ostringstream msg;
                msg << "alpha_density must be in [0,1], got "
                    << std::setprecision(17) << alpha_density_;
                throw std::runtime_error(msg.str());
            }
        }
        
        /**
         * @brief Caches the total graph strength S = 2m and its inverse, and
         *        prepares the table of the density factor for that S.
         * @param original_G The full graph.
         */
        void init_graph(const Graph& original_G) {
            total_graph_strength_ = 2.0 * original_G.TotalWeight();
            if (total_graph_strength_ > 0)
                inv_total_graph_strength_ = 1.0 / total_graph_strength_;
            density_table_.reset(total_graph_strength_, inv_total_graph_strength_, alpha_density_);
        }
        
        /**
         * @brief Initialises per-community accumulators (w_in, s_tot) for the current level.
         * @param ctx Per-level vertex statistics.
         * @param partition Current partition.
         * @details Single CSR pass; intra-edges counted once (wt/2 per endpoint) plus self-loops.
         */
        template <class PartitionLike>
        void start_level(const GraphContext& ctx, const PartitionLike& partition) {
            start_level(ctx, partition, BuildNode2Com(partition, ctx.graph->Size()));
        }

        /// @brief start_level with the labels of @p partition given by the caller
        ///        (node2com[u] = community of u, 0 for a node the partition does
        ///        not cover, as BuildNode2Com builds them): moveNode passes the
        ///        labels it has just built, so they are not built twice. Same result.
        template <class PartitionLike, class Labels>
        void start_level(const GraphContext& ctx, const PartitionLike& partition,
                         const Labels& node2com) {
            std::uint64_t num_coms = partition.size();
            com_.assign(num_coms, ComState{});   // empty community: w_in = s_tot = score = 0
            
            for (std::uint64_t i = 0; i < num_coms; ++i) {
                if (partition[i].empty()) continue;
                double e_c = 0.0, s_c = 0.0;
                for (auto u : partition[i]) {
                    s_c += ctx.node_degrees[u];
                    e_c += ctx.self_loops[u];
                    for (const auto& [v, wt] : ctx.graph->EdgesOf(u))
                        if (node2com[v] == i) e_c += wt / 2.0;
                }
                relaxed_store(com_[i].in, e_c);
                relaxed_store(com_[i].tot, s_c);
                refresh_score(i);
            }
        }

        /**
         * @brief Density-weighted score of a single community.
         * @param original_G The graph.
         * @param C Vertices forming the community.
         * @return calc_cluster_score(w_in, s_tot), or 0 for an empty community.
         * @note Computes w_in, s_tot directly from pairwise weights in O(|C|²) lookups.
         */
        template <class Community>
        [[nodiscard]] double localScore(const Graph& original_G,
                                        const Community& C) const {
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
        template <class PartitionLike>
        [[nodiscard]] double globalScore(const Graph& original_G,
                                         const PartitionLike& partition) const {
            double q = 0.0;
            for (std::size_t c = 0; c < partition.size(); ++c) q += localScore(original_G, partition[c]);
            return q;
        }
        
        /**
         * @brief Source-side terms of moving a vertex out of @p old_com (fast path, see @ref HasMoveSource).
         * @param old_com Source community id.
         * @param degree_u Weighted degree (strength) of the vertex.
         * @param wt_old Edge weight from the vertex to the rest of @p old_com.
         * @param self_loop_u Self-loop weight of the vertex.
         * @return Score of @p old_com now and after the vertex leaves it.
         */
        [[nodiscard]] inline MoveSource move_source(std::uint64_t old_com, double degree_u,
                                                    double wt_old, double self_loop_u) const
        {
            const double in_old  = relaxed_load(com_[old_com].in);
            const double tot_old = relaxed_load(com_[old_com].tot);
            return { current_score(old_com, in_old, tot_old),
                     calc_cluster_score(in_old - wt_old - self_loop_u, tot_old - degree_u) };
        }
        
        /**
         * @brief Gain of the move whose source-side terms are @p src (fast path).
         * @param src Result of @ref move_source for the vertex.
         * @param new_com Destination community id.
         * @param degree_u Weighted degree (strength) of the vertex.
         * @param wt_new Edge weight from the vertex to @p new_com.
         * @param self_loop_u Self-loop weight of the vertex.
         * @return The same value as @ref evaluate_move, bit for bit.
         * @details In sequential mode the current scores come from the cache, so a
         *          candidate costs one power (the score of @p new_com after the move)
         *          instead of four.
         */
        [[nodiscard]] inline double evaluate_move_from(const MoveSource& src, std::uint64_t new_com,
                                                       double degree_u, double wt_new, double self_loop_u) const
        {
            const double in_new  = relaxed_load(com_[new_com].in);
            const double tot_new = relaxed_load(com_[new_com].tot);
            const double old_B_score = current_score(new_com, in_new, tot_new);
            const double new_B_score = calc_cluster_score(in_new + wt_new + self_loop_u, tot_new + degree_u);
            // (after) - (before): the reverse move gets exactly the opposite gain
            // and a tie exactly 0, so a strict threshold cannot cycle.
            return (src.new_score + new_B_score) - (src.old_score + old_B_score);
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
         * @return Change in the summed density-weighted community scores, in O(1):
         *         − f(A) − f(B) + f(A∖u) + f(B∪u).
         */
        [[nodiscard]] inline double evaluate_move(
                                                  [[maybe_unused]] std::uint64_t u,
                                                  std::uint64_t old_com, std::uint64_t new_com,
                                                  double degree_u, double wt_old, double wt_new, double self_loop_u) const
        {
            return evaluate_move_from(move_source(old_com, degree_u, wt_old, self_loop_u),
                                      new_com, degree_u, wt_new, self_loop_u);
        }
        
        /**
         * @brief Bound on the rounding error of @ref evaluate_move (see @ref kGainError):
         *        a computed gain above it is a true gain.
         * @param old_com Community the vertex leaves.
         * @param new_com Community the vertex enters.
         * @param degree_u Strength of the vertex.
         */
        [[nodiscard]] inline double gain_error(std::uint64_t old_com, std::uint64_t new_com, double degree_u) const {
            // The terms of community_value are at most the density factor (s_tot/S)^α.
            const auto terms = [this](double s_tot) {
                return (alpha_density_ == 0.0) ? 1.0
                     : density_table_.density(s_tot, inv_total_graph_strength_, alpha_density_);
            };
            return kGainError * (terms(relaxed_load(com_[old_com].tot))
                                 + terms(relaxed_load(com_[new_com].tot) + degree_u));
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
         * @details In sequential mode also refreshes the two cached scores (two powers per move).
         */
        inline void update(
                           [[maybe_unused]] std::uint64_t u,
                           std::uint64_t old_com, std::uint64_t new_com,
                           double degree_u, double wt_old, double wt_new, double self_loop_u, [[maybe_unused]] double gain)
        {
            relaxed_add(com_[old_com].in, -(wt_old + self_loop_u));
            relaxed_add(com_[old_com].tot, -degree_u);
            relaxed_add(com_[new_com].in, wt_new + self_loop_u);
            relaxed_add(com_[new_com].tot, degree_u);
            refresh_score(old_com);
            refresh_score(new_com);
        }
    };
    
} // namespace Milano
