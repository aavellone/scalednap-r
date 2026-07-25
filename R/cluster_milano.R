#' @title Extract components from an igraph object
#' @description Internal utility function to extract vertices, edges, and weights.
#' @noRd
.extract_from_igraph <- function(x) {
  if (!requireNamespace("igraph", quietly = TRUE)) {
    stop("The 'igraph' package is required for this operation. Install it with install.packages('igraph').")
  }
  if (!igraph::is_igraph(x)) {
    stop("'x' must be a valid igraph object.")
  }
  if (igraph::is_directed(x)) {
    stop("The graph 'x' must be undirected.")
  }

  weights <- igraph::E(x)$weight

  if (is.null(igraph::V(x)$name)) {
    vertex <- as.character(as.numeric(igraph::V(x)))
    edge_list <- igraph::as_edgelist(x, names = FALSE)
    mode(edge_list) <- "character"
  } else {
    vertex <- igraph::V(x)$name
    edge_list <- igraph::as_edgelist(x, names = TRUE)
  }

  list(vertex = vertex, edge_list = edge_list, weights = weights)
}

#' @title cluster_milano
#'
#' @description
#' Calculates the vertex partition with maximum global null-adjusted persistence.
#' This function is polymorphic: it automatically detects the input type and accepts
#' either a vertex vector (accompanied by an edge list) or directly an \code{igraph} object.
#'
#' @param x   An integer or character vector representing the graph vertices,
#'            OR an object of class \code{igraph}.
#' @param ... Additional arguments passed to specific methods (e.g., \code{edge_list},
#'            \code{weights}, \code{tol}, \code{max_level}, etc.).
#'
#' @return A list with five elements:
#' \describe{
#'   \item{membership}{The optimal vertex partition.}
#'   \item{score}{The measure value of the optimal partition.}
#'   \item{clusters_value}{Numeric vector with the score of each cluster,
#'         or \code{NULL} unless \code{collect_stats = TRUE}.}
#'   \item{iterations}{Integer vector: number of move-node sweeps performed
#'         at each coarsening level.}
#'   \item{seed}{The master seed actually used (numeric). Re-running with
#'         \code{seed} set to this value and the same \code{n_restarts}
#'         reproduces the result exactly. \code{NA} when the run was launched
#'         with an exact 64-bit seed string (no master exists in that case).}
#'   \item{winning_restart}{1-based index of the restart that produced the
#'         returned partition.}
#'   \item{seed_winning}{Character string: the exact 64-bit seed used by the
#'         winning restart (returned as a string because R doubles are exact
#'         only up to 2^53). Pass it back as \code{seed} to reproduce that
#'         single winning run directly.}
#' }
#'
#' @examples
#' library(persistence)
#'
#' # --- EXAMPLE 1: Standard input (vectors and matrices) ---
#' edg <- c(1, 2, 1, 3, 1, 4, 2, 3, 3, 4, 4, 5, 5, 6, 5, 7, 6, 7)
#' edge_list <- matrix(edg, ncol = 2, byrow = TRUE)
#' vertex <- c(1, 2, 3, 4, 5, 6, 7)
#' cluster_milano(x = vertex, edge_list = edge_list)
#'
#' # --- EXAMPLE 2: igraph input ---
#' if (requireNamespace("igraph", quietly = TRUE)) {
#'   g <- igraph::make_ring(10)
#'   cluster_milano(g)
#' }
#'
#' @export
cluster_milano <- function(x, ...) {
  UseMethod("cluster_milano")
}

#' @rdname cluster_milano
#' @param edge_list  Integer matrix with two columns representing the graph edge list.
#' @param weights    Numeric vector of positive edge weights. If \code{NULL}, all weights default to 1.
#' @param membership Integer vector representing the starting partition: \code{x_i = k} if \code{i in C_k}.
#'                   If \code{NULL}, each vertex starts in its own cluster.
#' @param H0         Selects the quality measure. If \code{NULL}, the persistence
#'                   probability is used. If \code{0} (default), the null-adjusted
#'                   persistence (NAP). If a value in \eqn{(0, 1]}, the
#'                   scaled null-adjusted persistence (Scaled-NAP,
#'                   \eqn{sNAP_{\alpha}}), with scaling exponent \eqn{\alpha}
#'                   equal to \code{H0}.
#' @param seed       Two forms are accepted. A single non-negative integer is
#'                   the \emph{master seed}: if \code{NULL} or \code{0} a random
#'                   master is generated (and reported in the result); if
#'                   positive, the run is fully reproducible — the seeds of the
#'                   individual restarts are derived deterministically from the
#'                   master in C++ (SplitMix64 mixing, identical to the
#'                   command-line tool). Alternatively, a digit string (e.g. the
#'                   \code{seed_winning} field of a previous result) is an
#'                   \emph{exact 64-bit seed} used as-is, with no derivation: it
#'                   reproduces that single restart and requires
#'                   \code{n_restarts = 1}.
#' @param n_restarts Positive integer: number of independent restarts (default
#'                   \code{1}). The best partition across restarts is returned;
#'                   \code{winning_restart} in the result tells which one won.
#' @param tol        Optional numeric tolerance for the stopping criterion.
#'                   If \code{NULL} (default), an adaptive threshold is calculated dynamically in C++.
#' @param max_level  Optional integer representing the maximum number of aggregation levels.
#'                   If \code{0} (default) or \code{NULL}, the algorithm runs until convergence.
#' @param num_threads Number of threads for the move-node phase. \code{1} (default)
#'                   runs the deterministic sequential mode; values greater than 1
#'                   enable the lock-free parallel mode (Hogwild!), which is NOT
#'                   deterministic even for a fixed seed.
#' @param collect_stats Logical. If \code{TRUE}, the per-cluster scores are
#'                   computed and returned in \code{clusters_value}. Default \code{FALSE}.
#' @export
cluster_milano.default <- function(x, edge_list, weights = NULL, membership = NULL, H0 = 0, seed = NULL, n_restarts = 1L, tol = NULL, max_level = 0L, num_threads = 1L, collect_stats = FALSE, ...) {
  vertex <- x
  n <- length(vertex)

  # --- Validate vertex and edge_list ------------------------------------------
  if (!is.vector(vertex)) {
    stop("vertex must be a vector.")
  }
  if (any(duplicated(vertex))) {
    stop("vertex contains duplicated values.")
  }
  if (!is.matrix(edge_list) || ncol(edge_list) != 2L) {
    stop("edge_list must be a two-column integer matrix.")
  }
  if (!all(unique(as.vector(edge_list)) %in% vertex)) {
    stop("edge_list contains values not belonging to vertex.")
  }
  # --- Validate weights -------------------------------------------------------
  if (!is.null(weights)) {
    if (!is.vector(weights)) stop("weights must be a vector.")
    if (length(weights) != nrow(edge_list)) stop(sprintf("weights must have length %d.", nrow(edge_list)))
    if (any(!is.finite(weights)) || any(weights <= 0)) stop("weights must be positive finite values.")
  }
  # --- Validate Membership ----------------------------------------------------
  if (is.null(membership)) {
    membership <- seq_len(n)
  } else {
    if (length(membership) != n) {
      stop("membership and vertex must agree on length.")
    }
    if (min(membership) < 1L || max(membership) > n) {
      stop(sprintf("membership values must be between 1 and %d.", n))
    }
  }
  # --- Validate H0 ------------------------------------------------------------
  # Semantica allineata a extractH0 (rwrapper.cpp):
  #   NULL -> persistence probability
  #   0    -> null-adjusted persistence
  #   > 0  -> scaled null-adjusted persistence Scaled-NAP, sNAP_alpha (alpha = H0)
  # Retrocompatibilita': i vecchi TRUE/FALSE vengono mappati con un warning.
  if (is.logical(H0) && length(H0) == 1L && !is.na(H0)) {
    warning("logical H0 is deprecated: use H0 = 0 instead of TRUE, H0 = NULL instead of FALSE.")
    H0 <- if (H0) 0 else NULL
  }
  if (!is.null(H0)) {
    if (!is.numeric(H0) || length(H0) != 1L || is.na(H0) || H0 < 0 || H0 > 1) {
      stop("H0 must be NULL (persistence probability) or a single numeric value between 0 and 1.")
    }
    H0 <- as.numeric(H0)
  }
  H0_internal <- H0
  # --- Validate Seed ----------------------------------------------------------
  # Due forme:
  #  - numerico: MASTER seed (NULL o 0 = casuale); i seed dei restart sono
  #    derivati deterministicamente in C++ (SplitMix64)
  #  - stringa di cifre: seed DIRETTO a 64 bit (es. il campo seed_winning di
  #    un run precedente), usato cosi' com'e'; richiede n_restarts = 1
  if (!is.null(seed)) {
    if (is.character(seed)) {
      if (length(seed) != 1L || is.na(seed) || !grepl("^[0-9]+$", seed)) {
        stop("character seed must be a single digit string (e.g. the seed_winning field of a previous run).")
      }
    } else if (!is.numeric(seed) || length(seed) != 1L || is.na(seed) ||
               seed < 0 || seed != round(seed)) {
      stop("seed must be a single non-negative integer (master seed) or a digit string (exact 64-bit seed).")
    } else {
      if (seed > .Machine$integer.max) {
        stop("numeric seed exceeds .Machine$integer.max: pass it as a digit string for exact 64-bit seeds.")
      }
      seed <- as.integer(seed)
    }
  }
  # --- Validate n_restarts ------------------------------------------------------
  if (!is.numeric(n_restarts) || length(n_restarts) != 1L || is.na(n_restarts) ||
      n_restarts < 1 || n_restarts != round(n_restarts)) {
    stop("n_restarts must be a single positive integer.")
  }
  n_restarts <- as.integer(n_restarts)
  if (is.character(seed) && n_restarts != 1L) {
    stop("a character seed identifies a single exact restart: n_restarts must be 1 (use a numeric master seed for multi-restart).")
  }
  # --- Validate tol -----------------------------------------------------------
  if (!is.null(tol)) {
    if (!is.numeric(tol) || length(tol) != 1L || tol <= 0) {
      stop("tol must be a single positive numeric value, or NULL.")
    }
  }
  # --- Validate max_level -----------------------------------------------------
  if (is.null(max_level)) {
    max_level <- 0L
  }
  if (!is.numeric(max_level) || length(max_level) != 1L || max_level < 0 || max_level != round(max_level)) {
    stop("max_level must be a single non-negative integer.")
  }
  # --- Validate num_threads ---------------------------------------------------
  if (!is.numeric(num_threads) || length(num_threads) != 1L ||
      is.na(num_threads) || num_threads < 1 || num_threads != round(num_threads)) {
    stop("num_threads must be a single positive integer.")
  }
  num_threads <- as.integer(num_threads)
  # --- Validate collect_stats -------------------------------------------------
  if (!is.logical(collect_stats) || length(collect_stats) != 1L || is.na(collect_stats)) {
    stop("collect_stats must be a single logical value (TRUE or FALSE).")
  }
  if (!is.character(vertex)) vertex <- as.character(vertex)
  if (!is.character(edge_list)) edge_list <- matrix(as.character(edge_list), ncol = 2L)

  if (is.null(weights)) {
    weights <- rep(1.0, nrow(edge_list))
  } else if (!is.numeric(weights)) {
    weights <- as.numeric(weights)
  }

  if (!is.integer(membership)) membership <- as.integer(membership)

  if (!is.null(tol) && !is.double(tol)) tol <- as.numeric(tol)
  if (!is.integer(max_level)) max_level <- as.integer(max_level)

  result <- tryCatch(
    .Call(C_cluster_milano, vertex, edge_list, weights, membership, H0_internal,
          seed, n_restarts, tol, max_level, num_threads, collect_stats),
    error = function(e) stop(e$message)
  )

  return(result)
}

#' @rdname cluster_milano
#' @export
cluster_milano.igraph <- function(x, membership = NULL, H0 = 0, seed = NULL, n_restarts = 1L, tol = NULL, max_level = 0L, num_threads = 1L, collect_stats = FALSE, ...) {
  g_data <- .extract_from_igraph(x)

  cluster_milano.default(
    x = g_data$vertex,
    edge_list = g_data$edge_list,
    weights = g_data$weights,
    membership = membership,
    H0 = H0,
    seed = seed,
    n_restarts = n_restarts,
    tol = tol,
    max_level = max_level,
    num_threads = num_threads,
    collect_stats = collect_stats
  )
}
