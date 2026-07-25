/**
 * @file grafi.h
 * @brief Graph abstractions for HPC community-detection (C++20).
 *
 * @details
 * UGraph uses a Compressed Sparse Row (CSR) layout:
 *
 *   offsets_[v]   : index into col_ / val_ where the neighbor list of v begins.
 *   offsets_[v+1] : one-past-the-end of the same list.
 *   col_[k]       : destination vertex of the k-th stored arc.
 *   val_[k]       : weight of the k-th stored arc.
 *
 * All three arrays are allocated in a single contiguous block, which yields
 * predictable prefetching and eliminates per-vertex heap allocations.
 *
 * Interface change from the previous AdjacencyMap version:
 *   EdgesOf(v) now returns std::span<const Edge> (read-only, zero-copy).
 *   The mutable overload has been removed: CSR is a static structure.
 *   ForEachEdge / ForEachInEdge iterate over the CSR directly.
 */

#pragma once

#include <cstdint>
#include <vector>
#include <tuple>
#include <utility>
#include <memory>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <span>
#include <algorithm>
#include <numeric>
#include <string>

#include "my_exception.h"

namespace Milano {
    
    // -------------------------------------------------------------------------
    // Edge primitive
    // -------------------------------------------------------------------------
    
    /**
     * @struct Edge
     * @brief Lightweight (neighbour, weight) pair stored inside the CSR arrays.
     */
    struct Edge {
        std::uint64_t dst;  ///< Destination vertex index.
        double        wt;   ///< Edge weight.
    };
    
    // -------------------------------------------------------------------------
    // Convenience aliases kept for backward compatibility
    // -------------------------------------------------------------------------
    
    using EdgeList         = std::vector<std::tuple<std::uint64_t, std::uint64_t, double>>;
    
    // AdjacencyMap is now a span alias; kept only for documentation purposes.
    using EdgeSpan         = std::span<const Edge>;
    
    // -------------------------------------------------------------------------
    // Abstract Graph interface
    // -------------------------------------------------------------------------
    
    class Graph {
    public:
        virtual ~Graph() = default;
        
        // -- Topology ---------------------------------------------------------
        
        virtual std::uint64_t Size()      const = 0;
        virtual std::uint64_t EdgeCount() const = 0;
        virtual bool          IsDirected() const = 0;
        
        // -- Edge queries -----------------------------------------------------
        
        virtual bool                     HasEdge(std::uint64_t v1, std::uint64_t v2) const = 0;
        virtual std::pair<bool, double>  Weight (std::uint64_t v1, std::uint64_t v2) const = 0;
        virtual double                   GetWeight(std::uint64_t v1, std::uint64_t v2) const = 0;
        
        // -- Degree / Strength ------------------------------------------------
        
        virtual std::uint64_t Degree()               const = 0; ///< Sum of all degrees.
        virtual std::uint64_t Degree(std::uint64_t v) const = 0;
        virtual double        Strength()              const = 0; ///< Sum of all strengths.
        virtual double        Strength(std::uint64_t v) const = 0;
        virtual double        TotalWeight()           const = 0; ///< Sum of edge weights (each edge counted once).
        virtual double        OutStrength(std::uint64_t v) const = 0;
        virtual double        InStrength (std::uint64_t v) const = 0;
        virtual double        EdgeScale()             const = 0;
        
        // -- Adjacency access -------------------------------------------------
        
        /**
         * @brief Returns the CSR neighbour list of vertex v as a read-only span.
         * @note  Zero-copy; the span is valid for the lifetime of the Graph object.
         */
        virtual EdgeSpan EdgesOf(std::uint64_t v) const = 0;
        
        // -- Traversal --------------------------------------------------------
        
        virtual bool Traversal() const = 0;
        
        virtual void ForEachEdge(
                                 const std::function<void(std::uint64_t, std::uint64_t, double)>& f) const = 0;
        
        virtual void ForEachInEdge(
                                   std::uint64_t v,
                                   const std::function<void(std::uint64_t, double)>& f) const = 0;
        
        // -- Factory ----------------------------------------------------------
        
        virtual std::unique_ptr<Graph> Make(
                                            std::uint64_t num_vertices, EdgeList& edges) const = 0;
    };
    
    // -------------------------------------------------------------------------
    // UGraph  –  undirected weighted graph backed by CSR
    // -------------------------------------------------------------------------
    
    /**
     * @class UGraph
     * @brief Undirected weighted graph with a Compressed Sparse Row layout.
     *
     * Construction is O(V + E).  All per-vertex accesses are O(1) pointer
     * arithmetic; iterating the neighbourhood of v is cache-friendly because
     * col_ and val_ are contiguous flat arrays.
     *
     * Self-loops are skipped during construction (same as the previous version).
     */
    class UGraph final : public Graph {
    private:
        // -- CSR storage ------------------------------------------------------
        
        /// offsets_[v] .. offsets_[v+1) is the range of edges for vertex v.
        std::vector<std::uint64_t> offsets_;
        
        /// Packed neighbour indices and weights, sorted by source vertex.
        std::vector<Edge> edges_;
        
        // -- Per-vertex statistics (kept contiguous for vectorisation) ---------
        
        std::vector<std::uint64_t> degree_;    ///< Degree of each vertex.
        std::vector<double>        strength_;  ///< Weighted strength of each vertex.
        
        // -- Graph-level statistics -------------------------------------------
        
        std::uint64_t total_degree_{0};
        double        total_strength_{0.0};
        std::uint64_t edge_count_{0};
        
        // -- Private helpers --------------------------------------------------
        
        /**
         * @brief Binary-search inside the CSR row of v1 to locate v2.
         * @note  Rows are sorted by dst during construction, so this is O(log d).
         *        For the typical sparse case this is faster than linear scan and
         *        has better branch prediction than hashing.
         */
        [[nodiscard]] const Edge* FindEdge(std::uint64_t v1, std::uint64_t v2) const noexcept {
            const Edge* first = edges_.data() + offsets_[v1];
            const Edge* last  = edges_.data() + offsets_[v1 + 1];
            
            // Binary search on dst field.
            const Edge* it = std::lower_bound(first, last, v2,
                                              [](const Edge& e, std::uint64_t dst) { return e.dst < dst; });
            
            if (it != last && it->dst == v2) return it;
            return nullptr;
        }
        
    public:
        // -- Constructor ------------------------------------------------------
        
        /**
         * @brief Builds a CSR undirected graph from an edge list.
         *
         * Algorithm (two-pass, O(V + E)):
         *   Pass 1 – count the degree of every vertex to size the CSR rows.
         *   Pass 2 – fill col_ / val_ and sort each row by destination so that
         *            binary-search lookups are O(log d).
         *
         * @param num_vertices Number of vertices (nodes are 0 … num_vertices-1).
         * @param edges        Edge list as (src, dst, weight) tuples.
         *                     NaN weights are treated as 1.0.
         *                     Self-loops are ignored.
         */
        UGraph(std::uint64_t num_vertices, const EdgeList& edges) {
            // ---- size the CSR offset array ----------------------------------
            
            offsets_.assign(num_vertices + 1, 0);
            degree_.assign(num_vertices, 0);
            strength_.assign(num_vertices, 0.0);
            
            // Pass 1: count degrees, written at offsets_[u+1]/offsets_[v+1].
            // The +1 shift lets the prefix-sum below turn these counts directly
            // into CSR start offsets in place (offsets_[v] = start of row v).
            for (const auto& [u, v, w] : edges) {
                if (u == v || u >= num_vertices || v >= num_vertices) continue;
                ++offsets_[u + 1];
                ++offsets_[v + 1];
            }
            
            // Prefix-sum to build the offset array.
            for (std::uint64_t i = 1; i <= num_vertices; ++i) {
                offsets_[i] += offsets_[i - 1];
            }
            
            // Total arcs stored = offsets_[num_vertices].
            edges_.resize(offsets_[num_vertices]);
            
            // Pass 2: fill the edge arrays.
            // cursor[v] tracks the next free slot in row v. We copy the first
            // num_vertices offsets with std::copy_n (a count-based copy) rather
            // than iterator arithmetic offsets_.begin() + num_vertices: the
            // latter would require casting num_vertices to std::ptrdiff_t, which
            // is undefined behaviour when num_vertices > PTRDIFF_MAX. That cannot
            // happen on LP64/LLP64 (a vector cannot exceed PTRDIFF_MAX elements),
            // but R and Python packages are also built on 32-bit platforms where
            // PTRDIFF_MAX is ~2.1e9 and the cast would be unsafe. copy_n is both
            // portable and a contiguous, vectorisable copy.
            std::vector<std::uint64_t> cursor(num_vertices);
            std::copy_n(offsets_.begin(), num_vertices, cursor.begin());
            
            for (const auto& [u, v, w_raw] : edges) {
                if (u == v || u >= num_vertices || v >= num_vertices) continue;
                double w = std::isnan(w_raw) ? 1.0 : w_raw;
                
                edges_[cursor[u]++] = Edge{v, w};
                edges_[cursor[v]++] = Edge{u, w};
                
                degree_[u]++;
                degree_[v]++;
                strength_[u] += w;
                strength_[v] += w;
                
                total_degree_   += 2;
                total_strength_ += 2.0 * w;
                edge_count_++;
            }
            
            // Sort each CSR row by destination index for O(log d) HasEdge/Weight.
            // After sorting, parallel edges (same dst repeated in a row) become
            // adjacent, so they are detected in the same linear pass. The graph is
            // required to be simple: parallel edges are REJECTED (rather than
            // silently merged) so the no-parallel-edge precondition relied upon by
            // the community measures holds by construction.
            for (std::uint64_t v = 0; v < num_vertices; ++v) {
                Edge* row_begin = edges_.data() + offsets_[v];
                Edge* row_end   = edges_.data() + offsets_[v + 1];
                std::sort(row_begin, row_end,
                          [](const Edge& a, const Edge& b) { return a.dst < b.dst; });
                for (Edge* it = row_begin; it + 1 < row_end; ++it) {
                    if (it->dst == (it + 1)->dst) {
                        throw MyException(
                                          "UGraph: parallel edge between vertices "
                                          + std::to_string(v) + " and " + std::to_string(it->dst)
                                          + "; the input graph must be simple.");
                    }
                }
            }
        }
        
        // -- Graph interface --------------------------------------------------
        
        std::uint64_t Size()      const override { return static_cast<std::uint64_t>(degree_.size()); }
        std::uint64_t EdgeCount() const override { return edge_count_; }
        bool          IsDirected() const override { return false; }
        
        bool HasEdge(std::uint64_t v1, std::uint64_t v2) const override {
            return FindEdge(v1, v2) != nullptr;
        }
        
        std::pair<bool, double> Weight(std::uint64_t v1, std::uint64_t v2) const override {
            const Edge* e = FindEdge(v1, v2);
            if (e) return {true, e->wt};
            return {false, 0.0};
        }
        
        double GetWeight(std::uint64_t v1, std::uint64_t v2) const override {
            const Edge* e = FindEdge(v1, v2);
            if (e) return e->wt;
            throw std::runtime_error("UGraph::GetWeight: edge not found.");
        }
        
        std::uint64_t Degree()               const override { return total_degree_; }
        std::uint64_t Degree(std::uint64_t v) const override { return degree_[v]; }
        double        Strength()              const override { return total_strength_; }
        double        Strength(std::uint64_t v) const override { return strength_[v]; }
        double        TotalWeight()           const override { return total_strength_ / 2.0; }
        double        OutStrength(std::uint64_t v) const override { return strength_[v]; }
        double        InStrength (std::uint64_t v) const override { return strength_[v]; }
        double        EdgeScale()             const override { return 2.0; }
        
        // -- CSR adjacency access ---------------------------------------------
        
        /**
         * @brief Returns the neighbour list of v as a read-only, zero-copy span.
         *
         * Usage:
         * @code
         *   for (const auto& [dst, wt] : graph.EdgesOf(v)) { ... }
         * @endcode
         */
        EdgeSpan EdgesOf(std::uint64_t v) const override {
            return EdgeSpan(
                            edges_.data() + offsets_[v],
                            static_cast<std::size_t>(offsets_[v + 1] - offsets_[v])
                            );
        }
        
        // -- Traversal --------------------------------------------------------
        
        bool Traversal() const override {
            // TODO: implement a proper BFS/DFS connectivity check.
            return true;
        }
        
        void ForEachEdge(
                         const std::function<void(std::uint64_t, std::uint64_t, double)>& f) const override
        {
            const std::uint64_t n = Size();
            for (std::uint64_t u = 0; u < n; ++u) {
                for (const auto& [v, w] : EdgesOf(u)) {
                    f(u, v, w);
                }
            }
        }
        
        void ForEachInEdge(
                           std::uint64_t v,
                           const std::function<void(std::uint64_t, double)>& f) const override
        {
            // Undirected: in-edges == out-edges.
            for (const auto& [u, w] : EdgesOf(v)) {
                f(u, w);
            }
        }
        
        // -- Factory ----------------------------------------------------------
        
        std::unique_ptr<Graph> Make(
                                    std::uint64_t num_vertices, EdgeList& edges) const override
        {
            return std::make_unique<UGraph>(num_vertices, edges);
        }
    };
    
} // namespace Milano
