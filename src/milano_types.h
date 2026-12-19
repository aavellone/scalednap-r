/**
 * @file milano_types.h
 * @brief Definizioni dei tipi core per il framework Milano.
 */
#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <span>
#include "grafi.h"

namespace Milano {
    /**
     * @brief Rappresenta una partizione di comunità come un vettore di vettori di nodi.
     */
    using Partition = std::vector<std::vector<std::uint64_t>>;
    
    /**
     * @brief Risultato finale restituito da `milano_communities`.
     *
     * Aggrega le comunità trovate, gli score opzionali per cluster,
     * gli sweep di ogni chiamata di moveNode, i livelli di ogni iterazione del
     * punto fisso, il seed vincente e il numero di comunita' create dagli
     * spezzamenti.
     */
    struct MilanoResult {
        Partition communities;                          ///< Partizione finale nel dominio dei nodi originali.
        std::vector<double> cluster_scores;             ///< Score per comunità (popolato solo se `collect_stats == true`).
        std::vector<std::uint64_t> move_node_iterations;///< Sweep di ciascuna chiamata di moveNode, in ordine, su tutte le iterazioni del punto fisso.
        std::uint64_t winning_seed{0};                  ///< Seed che ha prodotto questo risultato (rilevante con restart multipli).
        std::vector<std::uint64_t> levels_per_iteration{};///< Chiamate di moveNode (livelli) di ciascuna iterazione del punto fisso; la dimensione e' il numero di iterazioni e la somma e' la lunghezza di move_node_iterations.
        std::uint64_t split_pieces{0};                  ///< Comunita' create dagli spezzamenti delle comunita' sconnesse, a ogni livello e in tutte le iterazioni.
    };

    /**
     * @brief Partition stored flat: community @c c is
     *        `nodes[offsets[c] .. offsets[c+1])`, in order.
     *
     * @details Internal representation of the levels and of the fixed point. It
     * holds the same communities as a `Partition`, in the same order and with the
     * same node order inside each community, in two arrays instead of one vector
     * per community. It exposes the `size()` / `operator[]` interface that the
     * measures' `start_level` reads.
     */
    struct FlatPartition {
        std::vector<std::uint64_t> offsets{0};   ///< size() + 1 entries; offsets[0] = 0.
        std::vector<std::uint64_t> nodes;        ///< The nodes, community after community.

        /// @brief Number of communities (empty ones included).
        [[nodiscard]] std::size_t size() const noexcept { return offsets.size() - 1; }

        /// @brief Nodes of community @p c, in order.
        [[nodiscard]] std::span<const std::uint64_t> operator[](std::size_t c) const noexcept {
            return { nodes.data() + offsets[c], nodes.data() + offsets[c + 1] };
        }

        /// @brief One singleton community {u} per node u < @p n, in node order.
        [[nodiscard]] static FlatPartition singletons(std::uint64_t n) {
            FlatPartition p;
            p.offsets.resize(n + 1);
            std::iota(p.offsets.begin(), p.offsets.end(), std::uint64_t{0});
            p.nodes.resize(n);
            std::iota(p.nodes.begin(), p.nodes.end(), std::uint64_t{0});
            return p;
        }

        /// @brief Same communities as @p p, in the same order.
        [[nodiscard]] static FlatPartition from_partition(const Partition& p) {
            FlatPartition f;
            f.offsets.reserve(p.size() + 1);
            for (const auto& com : p) {
                f.nodes.insert(f.nodes.end(), com.begin(), com.end());
                f.offsets.push_back(f.nodes.size());
            }
            return f;
        }

        /// @brief One community per label 0..max of @p membership (empty ones
        ///        included), with its nodes in increasing order: the communities
        ///        of core::grouping_from_membership, in the same order. Counting
        ///        sort, two arrays instead of one vector per community.
        [[nodiscard]] static FlatPartition from_membership(const std::vector<std::uint64_t>& membership) {
            std::uint64_t max_c = 0;
            for (const std::uint64_t c : membership) max_c = (c > max_c) ? c : max_c;
            FlatPartition f;
            f.offsets.assign(static_cast<std::size_t>(max_c) + 2, 0);
            for (const std::uint64_t c : membership) ++f.offsets[c + 1];
            std::partial_sum(f.offsets.begin(), f.offsets.end(), f.offsets.begin());
            std::vector<std::uint64_t> next(f.offsets.begin(), f.offsets.end() - 1);
            f.nodes.resize(membership.size());
            for (std::uint64_t u = 0; u < membership.size(); ++u) f.nodes[next[membership[u]]++] = u;
            return f;
        }

        /// @brief The same communities as a list-of-lists `Partition`.
        [[nodiscard]] Partition to_partition() const {
            Partition p(size());
            for (std::size_t c = 0; c < size(); ++c) {
                const auto com = (*this)[c];
                p[c].assign(com.begin(), com.end());
            }
            return p;
        }

        /// @brief Removes the empty communities, keeping the order of the others.
        void drop_empty() {
            std::size_t k = 0;
            for (std::size_t c = 0; c < size(); ++c)
                if (offsets[c + 1] != offsets[c]) offsets[++k] = offsets[c + 1];
            offsets.resize(k + 1);
        }
    };
}
