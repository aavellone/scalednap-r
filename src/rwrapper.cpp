#include <limits>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <cstdint>
#include <utility>
#include <cmath>
#include <tuple>
#include <algorithm>
#include <thread>

#ifndef R_NO_REMAP
#define R_NO_REMAP
#endif
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Print.h>
#include <R_ext/Parse.h>

#include "my_exception.h"
#include "rwrapper.h"
#include "core_random.h"
#include "grafi.h"
#include "community_measure.h"
#include "milano_algorithm.h"


[[noreturn]] static void forwardExceptionToR(const char* message) {
    Rf_error("%s", message);
}

// ***********************************************
// Classe helper per gestire i dati del grafo
// ***********************************************

class GraphData {
public:
    std::vector<std::string> position_to_vertex;
    std::unordered_map<std::string, std::uint64_t> vertex_to_position;
    Milano::EdgeList edge_list;
    
    void buildVertexMaps(SEXP vertex_r) {
        const R_xlen_t vertex_size = Rf_xlength(vertex_r);
        position_to_vertex.resize(static_cast<std::size_t>(vertex_size));
        vertex_to_position.reserve(static_cast<std::size_t>(vertex_size));
        
        for (R_xlen_t k = 0; k < vertex_size; ++k) {
            const char* name = R_CHAR(STRING_ELT(vertex_r, k));
            position_to_vertex[static_cast<std::size_t>(k)] = name;
            vertex_to_position.emplace(name, static_cast<std::uint64_t>(k));
        }
    }
    
    
    void loadEdgeList(SEXP edge_list_r, SEXP weights_r) {
        SEXP dim_r = Rf_getAttrib(edge_list_r, R_DimSymbol);
        const R_xlen_t nrow = INTEGER(dim_r)[0];
        const R_xlen_t ncol = INTEGER(dim_r)[1];
        
        if (ncol != 2) {
            throw MyException("Error edge list: expected 2 columns, got " + std::to_string(ncol));
        }
        
        const double* weights_ptr = REAL(weights_r);
        edge_list.clear();
        edge_list.reserve(static_cast<std::size_t>(nrow));
        
        for (R_xlen_t k = 0; k < nrow; ++k) {
            const char* v1_str = R_CHAR(STRING_ELT(edge_list_r, k));
            const char* v2_str = R_CHAR(STRING_ELT(edge_list_r, k + nrow));
            
            auto it1 = vertex_to_position.find(v1_str);
            auto it2 = vertex_to_position.find(v2_str);
            
            if (it1 == vertex_to_position.end() || it2 == vertex_to_position.end()) {
                throw MyException("Vertex not found in vertex list");
            }
            
            edge_list.emplace_back(it1->second, it2->second, weights_ptr[k]);
        }
    }
    
    // Builds the graph and frees the edge list, which is no longer needed.
    Milano::UGraph buildGraph() {
        Milano::UGraph g(position_to_vertex.size(), edge_list);
        Milano::EdgeList().swap(edge_list);
        return g;
    }
    
    std::size_t vertexCount() const {
        return position_to_vertex.size();
    }
};

// ***********************************************
// Helper per estrarre H0 da SEXP
// Ritorna: -1.0 se NULL (persistence probability)
//           0.0 se null-adjusted persistence
//          >0.0 se null-adjusted persistence density
// ***********************************************

static double extractH0(SEXP h0_r) {
    if (Rf_isNull(h0_r) || Rf_xlength(h0_r) == 0) {
        return -1.0;
    }
    return REAL(h0_r)[0];
}

// ***********************************************
// Convertitori Membership R -> C++20 Partition
// ***********************************************

static std::vector<std::uint64_t> loadMembershipVector(SEXP membership_r, std::size_t expected_size) {
    if (Rf_isNull(membership_r) || Rf_xlength(membership_r) == 0) return {};

    if (static_cast<std::size_t>(Rf_xlength(membership_r)) != expected_size) {
        throw MyException("membership length (" +
                          std::to_string(Rf_xlength(membership_r)) +
                          ") does not match vertex count (" +
                          std::to_string(expected_size) + ")");
    }

    std::vector<std::uint64_t> membership(expected_size);
    const int* membership_ptr = INTEGER(membership_r);
    
    for (std::size_t p = 0; p < expected_size; ++p) {
        membership[p] = static_cast<std::uint64_t>(membership_ptr[p]);
    }
    return membership;
}



static Milano::Partition buildInitialPartition(const std::vector<std::uint64_t>& membership) { // Prefissato
    if (membership.empty()) return {};
    
    std::uint64_t max_cluster_id = 0;
    for (auto c : membership) {
        if (c > 0 && (c - 1) > max_cluster_id) {
            max_cluster_id = c - 1; // R è 1-based index
        }
    }
    
    Milano::Partition partition(max_cluster_id + 1);
    for (std::uint64_t k = 0; k < membership.size(); ++k) {
        if (membership[k] > 0) {
            partition[membership[k] - 1].push_back(k);
        }
    }
    return partition;
}

// ***********************************************
// Derivazione dei seed per i restart
// ***********************************************

// Rimescolamento dei bit (SplitMix64), identico a execute_and_measure in
// main_utilities.h: a parita' di master seed i restart sono bit-identici
// tra CLI e binding R.
static std::uint64_t mix_seed(std::uint64_t s) {
    s += 0x9e3779b97f4a7c15;
    s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9;
    s = (s ^ (s >> 27)) * 0x94d049bb133111eb;
    return s ^ (s >> 31);
}

// ***********************************************
// Concept-Based Dispatcher
// ***********************************************

// Con num_threads > 1 moveNode richiede misure con WeightType = AtomicDouble
// (is_parallel_safe); con WeightType = double lancerebbe std::logic_error.
template <typename Callable>
decltype(auto) dispatch_measure(double h0, std::size_t num_threads, Callable&& func) {
    if (num_threads > 1) {
        if (h0 < 0.0) {
            Milano::PersistenceMeasure<Milano::AtomicDouble> m;
            return func(m);
        } else if (h0 == 0.0) {
            Milano::PersistenceModularityMeasure<Milano::AtomicDouble> m;
            return func(m);
        } else {
            Milano::PersistenceModularityDensityMeasure<Milano::AtomicDouble> m(h0);
            return func(m);
        }
    } else {
        // Argomenti template espliciti: alcuni compilatori (MSVC) non deducono
        // via CTAD dal default template argument con costruttore senza argomenti;
        // <double> e' portabile ovunque ed e' esattamente il default.
        if (h0 < 0.0) {
            Milano::PersistenceMeasure<double> m;
            return func(m);
        } else if (h0 == 0.0) {
            Milano::PersistenceModularityMeasure<double> m;
            return func(m);
        } else {
            Milano::PersistenceModularityDensityMeasure<double> m(h0);
            return func(m);
        }
    }
}



// ***********************************************
// MAIN R-EXPORTS (extern "C")
// ***********************************************

extern "C" {
    SEXP global_persistence(SEXP vertex_r, SEXP edge_list_r, SEXP weights_r,
                            SEXP membership_r, SEXP h0_r) {
        RProtectGuard guard;
        try {
            // ==========================================================
            // FASE 1: Costruzione dei dati C++ con i dati R
            // ==========================================================
            GraphData data;
            data.buildVertexMaps(vertex_r);
            data.loadEdgeList(edge_list_r, weights_r);
            
            Milano::UGraph grafo = data.buildGraph(); // Prefissato
            auto membership_vec = loadMembershipVector(membership_r, data.vertexCount());
            Milano::Partition partition = buildInitialPartition(membership_vec); // Prefissato
            const double h0 = extractH0(h0_r);
            
            // ==========================================================
            // FASE 2: Calcolo C++ Puro
            // ==========================================================
            auto [total_value, cluster_values] = dispatch_measure(h0, 1, [&](auto& measure) {
                measure.init_graph(grafo);
                
                std::vector<double> scores(partition.size());
                double tv = 0.0;
                for (std::size_t i = 0; i < partition.size(); ++i) {
                    double s = measure.localScore(grafo, partition[i]);
                    scores[i] = s;
                    if (std::isfinite(s)) tv += s;
                }
                return std::make_pair(tv, std::move(scores));
            });
            
            // ==========================================================
            // FASE 3: Costruzione oggetto R risultato
            // ==========================================================
            SEXP result_cm_r = RHelper::createRealVector(static_cast<R_xlen_t>(cluster_values.size()), guard);
            double* result_cm_ptr = REAL(result_cm_r);
            for (std::size_t i = 0; i < cluster_values.size(); ++i) {
                result_cm_ptr[i] = cluster_values[i];
            }
            
            SEXP result_value_r = RHelper::createScalarReal(total_value, guard);
            SEXP result_r = RHelper::createNamedList(2, guard);
            RHelper::setListElement(result_r, 0, result_value_r, "score");
            RHelper::setListElement(result_r, 1, result_cm_r, "clusters_value");
            
            return result_r;
            
        } catch(std::exception &ex) {
            forwardExceptionToR(ex.what());
        } catch(...) {
            forwardExceptionToR("C++ exception (unknown reason)");
        }
    }
    
    SEXP local_persistence(SEXP vertex_r, SEXP edge_list_r, SEXP weights_r,
                           SEXP cluster_r, SEXP h0_r) {
        RProtectGuard guard;
        
        try {
            // ==========================================================
            // FASE 1: Costruzione dei dati C++ con i dati R
            // ==========================================================
            GraphData data;
            data.buildVertexMaps(vertex_r);
            data.loadEdgeList(edge_list_r, weights_r);
            
            Milano::UGraph grafo = data.buildGraph();
            
            const R_xlen_t cluster_size = Rf_xlength(cluster_r);
            const int* cluster_ptr = INTEGER(cluster_r);
            
            std::vector<std::uint64_t> target_cluster;
            target_cluster.reserve(static_cast<std::size_t>(cluster_size));
            
            for (R_xlen_t p = 0; p < cluster_size; ++p) {
                if (cluster_ptr[p] == 1) {
                    target_cluster.push_back(static_cast<std::uint64_t>(p));
                }
            }
            
            const double h0 = extractH0(h0_r);
            
            // ==========================================================
            // FASE 2: Calcolo C++ Puro
            // ==========================================================
            double s = dispatch_measure(h0, 1, [&](auto& measure) {
                measure.init_graph(grafo);
                return measure.localScore(grafo, target_cluster);
            });
            
            // ==========================================================
            // FASE 3: Costruzione oggetto R risultato
            // ==========================================================
            return RHelper::createScalarReal(s, guard);
            
        } catch (const std::exception& ex) {
            forwardExceptionToR(ex.what());
        } catch (...) {
            forwardExceptionToR("C++ exception (unknown reason)");
        }
    }
    
    SEXP cluster_milano(SEXP vertex_r, SEXP edge_list_r, SEXP weights_r,
                        SEXP membership_r, SEXP h0_r, SEXP seed_r, SEXP n_restarts_r,
                        SEXP tol_r, SEXP max_level_r, SEXP num_threads_r,
                        SEXP collect_stats_r) {
        
        RProtectGuard guard;
        
        try {
            // ── FASE 1: dati C++ ─────────────────────────────────────────
            GraphData data;
            data.buildVertexMaps(vertex_r);
            data.loadEdgeList(edge_list_r, weights_r);
            
            Milano::UGraph grafo = data.buildGraph();
            // Initial partition passed to Milano as the unified membership vector
            // (R 1-based -> 0-based; empty means singletons). No Partition build.
            std::vector<std::uint64_t> start_membership =
                loadMembershipVector(membership_r, data.vertexCount());
            for (auto& c : start_membership) c = (c > 0) ? c - 1 : 0;
            
            // n_restarts: numero di restart indipendenti (default 1).
            std::size_t n_restarts = 1;
            if (!Rf_isNull(n_restarts_r) && Rf_xlength(n_restarts_r) > 0) {
                const int nr = INTEGER(n_restarts_r)[0];
                if (nr < 1) {
                    throw MyException("n_restarts must be a positive integer, got " +
                                      std::to_string(nr));
                }
                n_restarts = static_cast<std::size_t>(nr);
            }

            // Seed: due forme.
            //  - Numerico (MASTER seed): NULL o 0 = casuale; > 0 =
            //    riproducibile. I seed dei restart sono derivati con
            //    mix_seed(master + i), bit-identici alla CLI.
            //  - Stringa di cifre (seed DIRETTO a 64 bit, es. il campo
            //    seed_winning di un run precedente): usato cosi' com'e',
            //    senza derivazione. Identifica un singolo restart esatto,
            //    quindi richiede n_restarts = 1.
            bool direct_seed = false;
            std::uint64_t direct_value = 0;
            std::uint64_t master_seed = 0;
            if (!Rf_isNull(seed_r) && Rf_xlength(seed_r) > 0) {
                if (Rf_xlength(seed_r) != 1) {
                    throw MyException("seed must be a single value "
                                      "(use n_restarts for multiple restarts)");
                }
                if (TYPEOF(seed_r) == STRSXP) {
                    const std::string s = R_CHAR(STRING_ELT(seed_r, 0));
                    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos) {
                        throw MyException("character seed must contain only digits, got '" + s + "'");
                    }
                    try {
                        direct_value = std::stoull(s);
                    } catch (const std::exception&) {
                        throw MyException("character seed out of range for 64-bit unsigned: '" + s + "'");
                    }
                    direct_seed = true;
                } else {
                    const int v = Rf_asInteger(seed_r);
                    if (v == NA_INTEGER || v < 0) {
                        throw MyException("seed must be a non-negative integer or a digit string");
                    }
                    master_seed = static_cast<std::uint64_t>(v);
                }
            }

            std::vector<std::uint64_t> seeds;
            if (direct_seed) {
                if (n_restarts != 1) {
                    throw MyException("a character seed identifies a single exact restart: "
                                      "n_restarts must be 1 (got " + std::to_string(n_restarts) +
                                      "). Use a numeric master seed for multi-restart.");
                }
                seeds.push_back(direct_value);
            } else {
                if (master_seed == 0) {
                    master_seed = core::Random::Shared()
                                  .NextInt(1, 0x7FFFFFFF);
                }
                // Derivazione deterministica dal master seed (stessa logica
                // di execute_and_measure a singola replica).
                seeds.resize(n_restarts);
                for (std::size_t i = 0; i < n_restarts; ++i) {
                    seeds[i] = mix_seed(master_seed + i);
                }
            }
            
            // Threshold: 0 (strict improvement) se NULL, esplicito altrimenti.
            double threshold = 0.0;
            if (!Rf_isNull(tol_r) && Rf_xlength(tol_r) > 0) {
                threshold = REAL(tol_r)[0];
            }
            
            // max_level: 0 = illimitato.
            std::uint64_t max_level = 0;
            if (!Rf_isNull(max_level_r) && Rf_xlength(max_level_r) > 0)
                max_level = static_cast<std::uint64_t>(INTEGER(max_level_r)[0]);
            
            // num_threads: 1 = sequenziale (default), >1 = Hogwild!
            // Clamp a [1, hardware_concurrency] per valori assurdi da R.
            std::size_t num_threads = 1;
            if (!Rf_isNull(num_threads_r) && Rf_xlength(num_threads_r) > 0) {
                const int nt = INTEGER(num_threads_r)[0];
                num_threads = (nt < 1) ? 1 : static_cast<std::size_t>(nt);
                const std::size_t hw = std::thread::hardware_concurrency();
                if (hw > 0 && num_threads > hw) num_threads = hw;
            }

            // collect_stats: se TRUE ritorna anche gli score per cluster.
            bool collect_stats = false;
            if (!Rf_isNull(collect_stats_r) && Rf_xlength(collect_stats_r) > 0) {
                collect_stats = (Rf_asLogical(collect_stats_r) == TRUE);
            }

            const double h0 = extractH0(h0_r);

            // ── FASE 2: algoritmo ────────────────────────────────────────
            auto [milano_res, best_value] = dispatch_measure(h0, num_threads, [&](auto& measure) {
                Milano::MilanoResult res = Milano::milano_communities(
                                                                      grafo, measure,
                                                                      start_membership, threshold, max_level,
                                                                      collect_stats, seeds, num_threads);
                // Con collect_stats gli score per cluster sono già calcolati:
                // il globale è la loro somma (stessa semantica di globalScore).
                double bv = 0.0;
                if (collect_stats) {
                    for (double s : res.cluster_scores) {
                        if (std::isfinite(s)) bv += s;
                    }
                } else {
                    bv = measure.globalScore(grafo, res.communities);
                }
                return std::make_pair(std::move(res), bv);
            });
            
            // ── FASE 3: risultato R ──────────────────────────────────────
            const auto vertex_size = data.vertexCount();
            SEXP membership_result_r = RHelper::createIntVector(static_cast<R_xlen_t>(vertex_size), guard);
            int* mp = INTEGER(membership_result_r);
            int label = 1;
            for (const auto& comm : milano_res.communities) {
                if (comm.empty()) continue;
                for (auto v : comm) mp[v] = label;
                ++label;
            }
            
            // Score per cluster (solo con collect_stats, altrimenti NULL).
            SEXP clusters_value_r = R_NilValue;
            if (collect_stats) {
                clusters_value_r = RHelper::createRealVector(
                                                             static_cast<R_xlen_t>(milano_res.cluster_scores.size()), guard);
                double* cv = REAL(clusters_value_r);
                for (std::size_t i = 0; i < milano_res.cluster_scores.size(); ++i) {
                    cv[i] = milano_res.cluster_scores[i];
                }
            }

            // Sweep di ciascuna chiamata di moveNode, in ordine, su tutte le
            // iterazioni del punto fisso (vedi levels_per_iteration).
            SEXP iterations_r = RHelper::createIntVector(
                                                         static_cast<R_xlen_t>(milano_res.move_node_iterations.size()), guard);
            int* it = INTEGER(iterations_r);
            for (std::size_t i = 0; i < milano_res.move_node_iterations.size(); ++i) {
                it[i] = static_cast<int>(milano_res.move_node_iterations[i]);
            }

            // Indice (1-based) del restart che ha prodotto la partizione vincente.
            int winning_restart = 0;
            for (std::size_t i = 0; i < seeds.size(); ++i) {
                if (seeds[i] == milano_res.winning_seed) {
                    winning_restart = static_cast<int>(i) + 1;
                    break;
                }
            }
            SEXP winning_restart_r = RHelper::createIntVector(1, guard);
            INTEGER(winning_restart_r)[0] = winning_restart;

            // Chiamate di moveNode (livelli) di ciascuna iterazione del punto
            // fisso del restart vincente: la lunghezza e' il numero di
            // iterazioni, la somma e' la lunghezza di "iterations".
            SEXP levels_per_iteration_r = RHelper::createIntVector(
                                                         static_cast<R_xlen_t>(milano_res.levels_per_iteration.size()), guard);
            int* lpi = INTEGER(levels_per_iteration_r);
            for (std::size_t i = 0; i < milano_res.levels_per_iteration.size(); ++i) {
                lpi[i] = static_cast<int>(milano_res.levels_per_iteration[i]);
            }

            // "seed" e' il MASTER seed: e' l'handle di riproducibilita'
            // (stesso seed + n_restarts -> stesso identico risultato).
            // "seed_winning" e' il seed effettivo (64 bit, derivato con
            // mix_seed) usato dal restart vincente: viene restituito come
            // stringa perche' un double R e' esatto solo fino a 2^53, e puo'
            // essere ripassato direttamente come seed per riprodurre quel
            // singolo restart. Con seed diretto non esiste un master:
            // il campo "seed" e' NA.
            SEXP master_seed_out_r = direct_seed
                ? RHelper::createScalarReal(NA_REAL, guard)
                : RHelper::createScalarReal(static_cast<double>(master_seed), guard);

            SEXP result_r = RHelper::createNamedList(8, guard);
            RHelper::setListElement(result_r, 0, membership_result_r,                                    "membership");
            RHelper::setListElement(result_r, 1, RHelper::createScalarReal(best_value, guard),           "score");
            RHelper::setListElement(result_r, 2, clusters_value_r,                                       "clusters_value");
            RHelper::setListElement(result_r, 3, iterations_r,                                           "iterations");
            RHelper::setListElement(result_r, 4, master_seed_out_r,                                      "seed");
            RHelper::setListElement(result_r, 5, winning_restart_r,                                      "winning_restart");
            RHelper::setListElement(result_r, 6, RHelper::createScalarString(
                                                                             std::to_string(milano_res.winning_seed), guard),               "seed_winning");
            RHelper::setListElement(result_r, 7, levels_per_iteration_r,                                 "levels_per_iteration");
            return result_r;
            
        } catch (const std::exception& ex) { forwardExceptionToR(ex.what()); }
        catch (...)                       { forwardExceptionToR("C++ exception (unknown reason)"); }
    }
    
} // extern "C"


// ***********************************************
// Registrazione metodi per R
// ***********************************************

extern "C" {

    static const R_CallMethodDef CallEntries[] = {
        {"cluster_milano",     (DL_FUNC) &cluster_milano,     11},
        {"global_persistence", (DL_FUNC) &global_persistence, 5},
        {"local_persistence",  (DL_FUNC) &local_persistence,  5},
        {NULL, NULL, 0}
    };

    void R_init_scalednap(DllInfo *dll) {
        R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
        R_useDynamicSymbols(dll, FALSE);
        R_forceSymbols(dll, TRUE);
    }

}

