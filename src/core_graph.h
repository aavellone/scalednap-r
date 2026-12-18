#ifndef CORE_GRAPH_H
#define CORE_GRAPH_H
// =============================================================================
// core/graph.h — shared CSR graph of the engines.
//
// core::UGraph is the DE-VIRTUALIZED form of Milano's UGraph: same CSR layout,
// same construction (self-loops skipped, rows sorted by dst, parallel edges
// rejected), so adopting it leaves Milano's results bit-identical (it was the
// only concrete Graph subclass; the abstract base was vestigial). Removing the
// virtual dispatch also removes a per-EdgesOf cost that Milano paid in its hot
// loops, and lets every engine use the same class without a virtual penalty.
//
// Static polymorphism (concept `GraphLike` + templates), not runtime virtual,
// is the extension path: a future directed core::DGraph is a new concrete type
// satisfying the concept — algorithms template on the graph type, zero dispatch.
// (A directed variant also needs a directed objective, not just a directed
// graph; the graph is the easy half.)
//
// Storage. The rows are two parallel arrays: the neighbour ids as 32-bit
// integers and the weights as doubles; the weights are not stored when every
// weight is 1 (an unweighted graph). An arc takes 12 bytes, or 4 without
// weights, instead of the 16 of a {64-bit id, double} pair, and the degrees are
// the row lengths, not a separate array. Iterating a row yields the same
// Edge{dst, wt} values as before (dst widened to 64 bits, wt = 1.0 when the
// weights are not stored), so both engines read the same numbers and their
// results do not change. The 32-bit ids limit a graph to 2^32 - 1 vertices.
//
// Construction. UGraph::Builder receives the edges twice in the same order:
// a first pass counts the degrees, a second one fills the rows. A loader can
// thus read an edge file twice instead of holding an edge list in memory; the
// constructor from an EdgeList runs the same two passes over the list, so both
// build the same graph.
// =============================================================================
// No fused multiply-add from here to the end of the translation unit: a score
// must be the same double wherever it is computed (the termination argument of
// the engines needs it). The same as building with -ffp-contract=off, which the
// Makefile and setup.py also pass; the pragma makes it hold where the flag is
// not given (the R package: CRAN does not accept the flag in Makevars).
#ifndef CORE_FP_CONTRACT_OFF
#define CORE_FP_CONTRACT_OFF
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif
#endif
#include <cstddef>
#include <cstdint>
#include <vector>
#include <tuple>
#include <span>
#include <cmath>
#include <cstdio>
#include <string>
#include <memory>
#include <limits>
#include <utility>
#include <iterator>
#include <type_traits>
#include <functional>
#include <stdexcept>
#include <algorithm>
#if defined(_MSC_VER) && !defined(__clang__)
#  if defined(_M_X64) || defined(_M_IX86)
#    include <xmmintrin.h>   // _mm_prefetch
#  elif defined(_M_ARM64) || defined(_M_ARM64EC)
#    include <intrin.h>      // __prefetch
#  endif
#endif

namespace core {

using Node   = std::uint64_t;
using Weight = double;

/// Largest number of vertices of a graph: the neighbour ids are 32-bit.
inline constexpr std::uint64_t kMaxVertices = std::numeric_limits<std::uint32_t>::max();

/// Asks the cache for the line holding @p p, ahead of a read. A hint only:
/// it never faults and leaves every value, hence every result, unchanged.
/// GCC and Clang (Linux, macOS, Rtools on Windows) use their builtin, MSVC its
/// intrinsics; any other compiler compiles it to nothing.
inline void prefetch(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM64EC))
    __prefetch(p);
#else
    (void)p;
#endif
}

/// (neighbour, weight) pair yielded when a row is iterated. Field names
/// `dst`/`wt` match both engines' prior edge type, so their edge-access code is
/// unchanged.
struct Edge {
    std::uint64_t dst;
    double        wt;
};

using EdgeList = std::vector<std::tuple<std::uint64_t, std::uint64_t, double>>;

/// Throws std::invalid_argument unless @p w, the weight of the edge {u, v}
/// (internal vertex ids), is a finite number > 0. The engines need positive
/// weights: the objective, the connectivity split (two parts with no edge
/// between them are never worth fusing) and the termination arguments assume
/// them. So a zero, negative, infinite or NaN weight is an error in the input.
inline void check_edge_weight(double w, std::uint64_t u, std::uint64_t v) {
    if (!(w > 0.0) || !std::isfinite(w)) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.17g", w);
        throw std::invalid_argument("core::UGraph: edge {" + std::to_string(u) + ", "
            + std::to_string(v) + "} has weight " + buf
            + "; edge weights must be finite numbers > 0.");
    }
}

/// Weight of every arc of a graph whose weights are not stored.
inline constexpr double kUnitWeight = 1.0;

// -----------------------------------------------------------------------------
// EdgeRange — the row of a vertex, iterated as Edge{dst, wt} values. The
// weight pointer advances by 1 per arc, or by 0 on kUnitWeight when the graph
// stores no weights, so the loop has no branch on the kind of graph.
// -----------------------------------------------------------------------------
class EdgeRange {
public:
    class iterator {
    public:
        using iterator_concept  = std::forward_iterator_tag;
        using iterator_category = std::input_iterator_tag;   // yields values, not references
        using value_type        = Edge;
        using difference_type   = std::ptrdiff_t;
        using reference         = Edge;
        using pointer           = void;

        iterator() = default;
        iterator(const std::uint32_t* dst, const double* wt, std::size_t wt_step) noexcept
            : dst_(dst), wt_(wt), wt_step_(wt_step) {}

        Edge operator*() const noexcept { return Edge{*dst_, *wt_}; }
        iterator& operator++() noexcept { ++dst_; wt_ += wt_step_; return *this; }
        iterator operator++(int) noexcept { iterator t = *this; ++*this; return t; }
        friend bool operator==(const iterator& a, const iterator& b) noexcept { return a.dst_ == b.dst_; }

    private:
        const std::uint32_t* dst_     = nullptr;
        const double*        wt_      = &kUnitWeight;
        std::size_t          wt_step_ = 0;
    };

    EdgeRange() = default;
    EdgeRange(const std::uint32_t* dst, const double* wt, std::size_t wt_step, std::size_t count) noexcept
        : dst_(dst), wt_(wt), wt_step_(wt_step), count_(count) {}

    iterator begin() const noexcept { return iterator(dst_, wt_, wt_step_); }
    iterator end()   const noexcept { return iterator(dst_ + count_, wt_, wt_step_); }   // compared by dst only
    std::size_t size()  const noexcept { return count_; }
    bool        empty() const noexcept { return count_ == 0; }
    Edge operator[](std::size_t i) const noexcept { return Edge{dst_[i], wt_[i * wt_step_]}; }

private:
    const std::uint32_t* dst_     = nullptr;
    const double*        wt_      = &kUnitWeight;
    std::size_t          wt_step_ = 0;
    std::size_t          count_   = 0;
};

// -----------------------------------------------------------------------------
// The few concepts used by the engines, written on <type_traits>: the macOS
// machines of CRAN compile with SDKs whose standard library lacks most of
// <concepts> and <ranges>.
// -----------------------------------------------------------------------------
template <class A, class B>
concept SameAs = std::is_same_v<A, B>;

template <class From, class To>
concept ConvertibleTo = std::is_convertible_v<From, To>;

/// A row of a graph: it can be iterated, more than once, as Edge{dst, wt} values.
template <class R>
concept EdgeRow = requires(const R& row, decltype(std::declval<const R&>().begin()) it) {
    { row.begin() }     -> SameAs<decltype(row.end())>;
    { it == row.end() } -> ConvertibleTo<bool>;
    { ++it }            -> SameAs<decltype(row.begin())&>;
    { *it }             -> ConvertibleTo<Edge>;
};
static_assert(EdgeRow<EdgeRange>);

// -----------------------------------------------------------------------------
// Concept: the interface both algorithms require of a graph. A future directed
// graph satisfies the same concept and drops into the templated algorithms.
// -----------------------------------------------------------------------------
template <typename G>
concept GraphLike = requires(const G g, std::uint64_t v) {
    { g.Size() }        -> ConvertibleTo<std::uint64_t>;
    { g.EdgesOf(v) }    -> EdgeRow;
    { g.Strength(v) }   -> ConvertibleTo<double>;
    { g.Degree(v) }     -> ConvertibleTo<std::uint64_t>;
    { g.Strength() }    -> ConvertibleTo<double>;
    { g.TotalWeight() } -> ConvertibleTo<double>;
};

// -----------------------------------------------------------------------------
// core::UGraph — undirected weighted graph, CSR layout, concrete & non-virtual.
// -----------------------------------------------------------------------------
class UGraph {
private:
    std::vector<std::uint64_t> offsets_;     ///< offsets_[v]..offsets_[v+1) = row of v.
    std::vector<std::uint32_t> dst_;         ///< neighbour of each arc, rows sorted.
    std::vector<double>        wt_;          ///< weight of each arc; empty when every weight is 1.
    std::vector<double>        strength_;
    std::uint64_t total_degree_{0};
    double        total_strength_{0.0};
    std::uint64_t edge_count_{0};

    static void CheckVertexCount(std::uint64_t n) {
        if (n > kMaxVertices)
            throw std::length_error("core::UGraph: " + std::to_string(n)
                + " vertices exceed the limit of " + std::to_string(kMaxVertices)
                + " (32-bit neighbour ids).");
    }

    /// Position of the arc v1 -> v2 in the arc arrays, if there is one.
    [[nodiscard]] bool FindArc(std::uint64_t v1, std::uint64_t v2, std::uint64_t& at) const noexcept {
        if (v2 > kMaxVertices) return false;
        const auto key = static_cast<std::uint32_t>(v2);
        const std::uint32_t* first = dst_.data() + offsets_[v1];
        const std::uint32_t* last  = dst_.data() + offsets_[v1 + 1];
        const std::uint32_t* it = std::lower_bound(first, last, key);
        if (it == last || *it != key) return false;
        at = static_cast<std::uint64_t>(it - dst_.data());
        return true;
    }

    [[nodiscard]] double ArcWeight(std::uint64_t i) const noexcept {
        return wt_.empty() ? kUnitWeight : wt_[i];
    }

    /// Sorts every row by neighbour (a row already in order is left as it is:
    /// the neighbours of a simple graph are distinct, so sorting could not
    /// change it) and rejects parallel edges.
    void SortRows() {
        const std::uint64_t n = Size();
        std::vector<std::pair<std::uint32_t, double>> scratch;
        for (std::uint64_t v = 0; v < n; ++v) {
            const std::uint64_t b = offsets_[v];
            const std::uint64_t e = offsets_[v + 1];
            std::uint32_t* first = dst_.data() + b;
            std::uint32_t* last  = dst_.data() + e;
            if (!std::is_sorted(first, last)) {
                if (wt_.empty()) {
                    std::sort(first, last);
                } else {
                    double* w = wt_.data() + b;
                    const auto len = static_cast<std::size_t>(e - b);
                    scratch.resize(len);
                    for (std::size_t i = 0; i < len; ++i) scratch[i] = {first[i], w[i]};
                    std::sort(scratch.begin(), scratch.end(),
                              [](const auto& x, const auto& y) { return x.first < y.first; });
                    for (std::size_t i = 0; i < len; ++i) { first[i] = scratch[i].first; w[i] = scratch[i].second; }
                }
            }
            for (std::uint64_t i = b + 1; i < e; ++i)
                if (dst_[i - 1] == dst_[i])
                    throw std::runtime_error(
                        "core::UGraph: parallel edge at vertex " + std::to_string(v)
                        + "; the input graph must be simple.");
        }
    }

    UGraph() = default;

public:
    class Builder;

    /// Builds a CSR undirected graph from an edge list. Two passes, O(V+E).
    /// Every weight must be a finite number > 0 (see check_edge_weight), or
    /// std::invalid_argument is thrown. Self-loops and edges with an endpoint
    /// >= num_vertices are skipped; parallel edges are rejected (the graph must
    /// be simple). Rows are sorted by dst. The degrees and strengths are
    /// accumulated in the order of the list.
    UGraph(std::uint64_t num_vertices, const EdgeList& edges);

    /// Builds the graph from its CSR arrays: the row of v is
    /// dst[offsets[v] .. offsets[v+1]), sorted, each undirected edge appearing
    /// in the rows of both endpoints, with no self-loop and no repeated
    /// neighbour (the caller guarantees it; nothing is sorted). @p wt holds the
    /// weight of each arc, or is empty when every weight is 1. Degrees and
    /// strengths are the row counts and row sums. Used by Milano's coarsening,
    /// which produces the rows of the contracted graph already in this form.
    [[nodiscard]] static UGraph FromSortedRows(std::vector<std::uint64_t> offsets,
                                               std::vector<std::uint32_t> dst,
                                               std::vector<double> wt) {
        UGraph g;
        const std::uint64_t n = offsets.empty() ? 0 : offsets.size() - 1;
        CheckVertexCount(n);
        g.offsets_ = std::move(offsets);
        if (g.offsets_.empty()) g.offsets_.assign(1, 0);
        g.dst_ = std::move(dst);
        g.wt_  = std::move(wt);
        if (g.dst_.size() != g.offsets_[n] || (!g.wt_.empty() && g.wt_.size() != g.dst_.size()))
            throw std::invalid_argument("core::UGraph::FromSortedRows: arrays of different lengths.");
        g.strength_.resize(n);
        for (std::uint64_t v = 0; v < n; ++v) {
            double s = 0.0;
            for (std::uint64_t i = g.offsets_[v]; i < g.offsets_[v + 1]; ++i) s += g.ArcWeight(i);
            g.strength_[v] = s;
            g.total_strength_ += s;
        }
        g.total_degree_ = g.offsets_[n];
        g.edge_count_   = g.offsets_[n] / 2;
        return g;
    }

    // -- Milano-facing API (identical semantics to Milano::UGraph) -------------
    std::uint64_t Size()       const { return static_cast<std::uint64_t>(strength_.size()); }
    std::uint64_t EdgeCount()  const { return edge_count_; }
    bool          IsDirected() const { return false; }

    bool HasEdge(std::uint64_t v1, std::uint64_t v2) const { std::uint64_t i; return FindArc(v1, v2, i); }
    std::pair<bool, double> Weight(std::uint64_t v1, std::uint64_t v2) const {
        std::uint64_t i;
        return FindArc(v1, v2, i) ? std::pair{true, ArcWeight(i)} : std::pair{false, 0.0};
    }
    double GetWeight(std::uint64_t v1, std::uint64_t v2) const {
        std::uint64_t i;
        if (FindArc(v1, v2, i)) return ArcWeight(i);
        throw std::runtime_error("core::UGraph::GetWeight: edge not found.");
    }
    std::uint64_t Degree()                const { return total_degree_; }
    std::uint64_t Degree(std::uint64_t v) const { return offsets_[v + 1] - offsets_[v]; }
    double        Strength()               const { return total_strength_; }
    double        Strength(std::uint64_t v) const { return strength_[v]; }
    double        TotalWeight()            const { return total_strength_ / 2.0; }
    double        OutStrength(std::uint64_t v) const { return strength_[v]; }
    double        InStrength (std::uint64_t v) const { return strength_[v]; }
    double        EdgeScale()              const { return 2.0; }

    /// Whether the weights are stored (some weight differs from 1). When they
    /// are not, every arc weighs 1.0.
    bool IsWeighted() const noexcept { return !wt_.empty(); }
    /// Bytes of one arc: its neighbour id, plus its weight when stored.
    std::size_t ArcBytes() const noexcept {
        return sizeof(std::uint32_t) + (wt_.empty() ? 0 : sizeof(double));
    }

    /// Raw CSR arrays (the arcs of row v are OffsetsData()[v] ..
    /// OffsetsData()[v+1] in NeighborsData() and WeightsData()), for loops
    /// that look ahead, e.g. to prefetch. WeightsData() is null when the
    /// weights are not stored.
    const std::uint64_t* OffsetsData()   const noexcept { return offsets_.data(); }
    const std::uint32_t* NeighborsData() const noexcept { return dst_.data(); }
    const double*        WeightsData()   const noexcept { return wt_.empty() ? nullptr : wt_.data(); }
    const double*        StrengthData()  const noexcept { return strength_.data(); }

    EdgeRange EdgesOf(std::uint64_t v) const noexcept {
        const std::uint64_t b = offsets_[v];
        const auto len = static_cast<std::size_t>(offsets_[v + 1] - b);
        if (wt_.empty()) return EdgeRange(dst_.data() + b, &kUnitWeight, 0, len);
        return EdgeRange(dst_.data() + b, wt_.data() + b, 1, len);
    }

    bool Traversal() const { return true; }
    void ForEachEdge(const std::function<void(std::uint64_t, std::uint64_t, double)>& f) const {
        const std::uint64_t n = Size();
        for (std::uint64_t u = 0; u < n; ++u)
            for (const auto& [v, w] : EdgesOf(u)) f(u, v, w);
    }
    void ForEachInEdge(std::uint64_t v,
                       const std::function<void(std::uint64_t, double)>& f) const {
        for (const auto& [u, w] : EdgesOf(v)) f(u, w);   // undirected: in == out
    }

    /// Factory used by Milano's coarsening loop (was the virtual polymorphic
    /// Make). Returns a new graph of the same concrete type.
    std::unique_ptr<UGraph> Make(std::uint64_t n, const EdgeList& edges) const {
        return std::make_unique<UGraph>(n, edges);
    }

    // -- Alternative names (self-loops are discarded, so SelfLoop == 0) --
    std::uint64_t size()          const { return Size(); }
    double        TotalStrength() const { return total_strength_; }   // = 2m
    double        SelfLoop(std::uint64_t) const { return 0.0; }
};

// -----------------------------------------------------------------------------
// UGraph::Builder — builds the graph from its edges delivered twice, in the
// same order: every edge to Count, then BeginFill, then every edge to Fill,
// then Finish. The result is the graph that UGraph(n, edges) builds from that
// sequence, bit for bit: the same skipped edges (self-loops, endpoints >= n),
// the same rows, and the degrees and strengths accumulated in the order of
// the sequence. Every weight delivered must be a finite number > 0 (also on a
// skipped edge), or std::invalid_argument is thrown. The weights are stored
// only if some kept edge has a weight other than 1. Between the passes only the degree counts
// are held, so a loader can read an edge file twice instead of keeping an
// edge list. If the second pass does not deliver the edges of the first (a
// file changed while it was read), Fill or Finish throws; no row is overrun.
// -----------------------------------------------------------------------------
class UGraph::Builder {
public:
    /// Vertex count not known before the counting pass (labels discovered
    /// while reading); BeginFill gives it.
    static constexpr std::uint64_t kUnknownVertices = std::numeric_limits<std::uint64_t>::max();

    explicit Builder(std::uint64_t num_vertices = kUnknownVertices) : limit_(num_vertices) {
        if (num_vertices != kUnknownVertices) {
            CheckVertexCount(num_vertices);
            g_.offsets_.assign(num_vertices + 1, 0);
        } else {
            g_.offsets_.assign(1, 0);
        }
    }

    /// First pass: counts the edge {u, v} in the degrees of its endpoints.
    void Count(std::uint64_t u, std::uint64_t v, double w) {
        if (filling_) throw std::logic_error("core::UGraph::Builder: Count after BeginFill.");
        check_edge_weight(w, u, v);
        if (u == v || u >= limit_ || v >= limit_) return;
        const std::uint64_t hi = std::max(u, v);
        if (hi + 2 > g_.offsets_.size()) {          // a vertex count not known yet
            CheckVertexCount(hi + 1);
            g_.offsets_.resize(hi + 2, 0);
        }
        ++g_.offsets_[u + 1];
        ++g_.offsets_[v + 1];
        if (w != 1.0) weighted_ = true;
    }

    /// Ends the first pass: @p num_vertices vertices (the count given to the
    /// constructor, if one was), rows sized from the counts.
    void BeginFill(std::uint64_t num_vertices) {
        if (filling_) throw std::logic_error("core::UGraph::Builder: BeginFill called twice.");
        if (limit_ != kUnknownVertices && num_vertices != limit_)
            throw std::logic_error("core::UGraph::Builder: vertex count differs from the constructor's.");
        CheckVertexCount(num_vertices);
        if (g_.offsets_.size() > num_vertices + 1)
            throw std::logic_error("core::UGraph::Builder: an edge endpoint is beyond the vertex count.");
        g_.offsets_.resize(num_vertices + 1, 0);
        limit_ = num_vertices;
        for (std::uint64_t i = 1; i <= num_vertices; ++i) g_.offsets_[i] += g_.offsets_[i - 1];
        const std::uint64_t nnz = g_.offsets_[num_vertices];
        g_.dst_.resize(nnz);
        if (weighted_) g_.wt_.resize(nnz);
        g_.strength_.assign(num_vertices, 0.0);
        cursor_.assign(g_.offsets_.begin(), g_.offsets_.end() - 1);
        filling_ = true;
    }

    /// Second pass: places the edge {u, v} in the rows of both endpoints.
    void Fill(std::uint64_t u, std::uint64_t v, double w) {
        if (!filling_) throw std::logic_error("core::UGraph::Builder: Fill before BeginFill.");
        check_edge_weight(w, u, v);
        if (u == v || u >= limit_ || v >= limit_) return;
        const double x = w;
        if (cursor_[u] == g_.offsets_[u + 1] || cursor_[v] == g_.offsets_[v + 1] || (!weighted_ && x != 1.0))
            throw std::runtime_error(kChanged);
        const std::uint64_t iu = cursor_[u]++;
        const std::uint64_t iv = cursor_[v]++;
        g_.dst_[iu] = static_cast<std::uint32_t>(v);
        g_.dst_[iv] = static_cast<std::uint32_t>(u);
        if (weighted_) { g_.wt_[iu] = x; g_.wt_[iv] = x; }
        g_.strength_[u] += x;
        g_.strength_[v] += x;
        g_.total_degree_   += 2;
        g_.total_strength_ += 2.0 * x;
        ++g_.edge_count_;
    }

    /// Ends the second pass: checks that every row is full, sorts the rows,
    /// rejects parallel edges and returns the graph (the builder is spent).
    [[nodiscard]] UGraph Finish() {
        if (!filling_) throw std::logic_error("core::UGraph::Builder: Finish before BeginFill.");
        for (std::uint64_t v = 0; v < limit_; ++v)
            if (cursor_[v] != g_.offsets_[v + 1]) throw std::runtime_error(kChanged);
        std::vector<std::uint64_t>().swap(cursor_);
        filling_ = false;
        g_.SortRows();
        return std::move(g_);
    }

    /// Whether the weights will be stored (known after the first pass).
    [[nodiscard]] bool Weighted() const noexcept { return weighted_; }

private:
    static constexpr const char* kChanged =
        "core::UGraph::Builder: the second pass over the edges differs from the first "
        "(was the edge file changed while it was read?).";

    UGraph g_;
    std::vector<std::uint64_t> cursor_;
    std::uint64_t limit_;
    bool weighted_ = false;
    bool filling_  = false;
};

inline UGraph::UGraph(std::uint64_t num_vertices, const EdgeList& edges) {
    Builder b(num_vertices);
    for (const auto& [u, v, w] : edges) b.Count(u, v, w);
    b.BeginFill(num_vertices);
    for (const auto& [u, v, w] : edges) b.Fill(u, v, w);
    *this = b.Finish();
}

static_assert(GraphLike<UGraph>);

/**
 * @brief True iff every edge weight of @p g is an integer and the sum of their
 *        absolute values is below 2^53 (unweighted graphs always qualify).
 *
 * @details Then every sum of edge weights an engine forms (the weight of a
 * community, of the edges between two communities, of a contracted edge) is
 * exact whatever the order of the additions, and so is every accumulator
 * updated move by move. Milano uses it for the contraction and both engines
 * for termination (see "Termination" in milano_algorithm.h). The
 * check is itself exact: the running sum is exact while it stays below 2^53
 * and cannot round back below it once it gets there.
 */
inline bool exact_weight_sums(const UGraph& g) {
    double abs_sum = 0.0;
    for (std::uint64_t u = 0; u < g.Size(); ++u)
        for (const auto& [v, wt] : g.EdgesOf(u)) {
            (void)v;
            if (!(std::floor(wt) == wt)) return false;
            abs_sum += std::fabs(wt);
        }
    return abs_sum < 9007199254740992.0;   // 2^53
}

} // namespace core

#endif // CORE_GRAPH_H
