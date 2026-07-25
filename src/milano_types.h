/**
 * @file milano_types.h
 * @brief Definizioni dei tipi core per il framework Milano.
 */
#pragma once

#include <vector>
#include <cstdint>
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
     * la storia delle iterazioni per livello e il seed vincente.
     */
    struct MilanoResult {
        Partition communities;                          ///< Partizione finale nel dominio dei nodi originali.
        std::vector<double> cluster_scores;             ///< Score per comunità (popolato solo se `collect_stats == true`).
        std::vector<std::uint64_t> move_node_iterations;///< Numero di sweep per ciascun livello di coarsening.
        std::uint64_t winning_seed{0};                  ///< Seed che ha prodotto questo risultato (rilevante con restart multipli).
    };
}
