#' @title Community detection by persistence maximisation
#'
#' @description
#' Finds a vertex partition of an undirected graph that maximises a
#' persistence-based quality measure, with the Milano local-search algorithm:
#' the persistence probability, the null-adjusted persistence (NAP) or the
#' scaled null-adjusted persistence (Scaled-NAP), as selected by \code{H0}.
#' The algorithm is a heuristic: the partition returned is a local optimum
#' whose communities are connected, not necessarily the global optimum.
#' The graph is given either by a vector of vertices and an edge list, or by an
#' \code{igraph} object.
#'
#' @param x   A vector (numeric or character) with the identifiers of the graph
#'            vertices, without repetitions, OR an undirected object of class
#'            \code{igraph}. For \code{print}, a result of
#'            \code{cluster_milano}.
#' @param ... Arguments passed to the methods. An argument that no method
#'            knows is an error.
#'
#' @details
#' \strong{Quality measures.} For a cluster \eqn{C}, let \eqn{w(C)} be the total
#' weight of the edges with both endpoints in \eqn{C}, \eqn{s(C)} the sum of the
#' strengths (weighted degrees) of its vertices and \eqn{S} the sum of the
#' strengths of all the vertices. The value of \eqn{C} is
#' \itemize{
#'   \item persistence probability (\code{H0 = NULL}): \eqn{2 w(C) / s(C)};
#'   \item null-adjusted persistence, NAP (\code{H0 = 0}):
#'         \eqn{2 w(C) / s(C) - s(C) / S};
#'   \item scaled null-adjusted persistence, Scaled-NAP (\code{H0 =}
#'         \eqn{\alpha}, with \eqn{0 < \alpha \le 1}):
#'         \eqn{(2 w(C) / s(C) - s(C) / S) (s(C) / S)^{\alpha}}.
#' }
#' The value of a cluster with \eqn{s(C) = 0} (empty, or made of isolated
#' vertices) is 0. The value of a partition is the sum of the values of its
#' clusters; with \code{H0 = 1} it is the modularity.
#'
#' \strong{Graph.} The graph is undirected and simple: each edge is listed once,
#' in either direction, and a repeated edge is an error. Self-loops are ignored.
#' The sum of the edge weights must be between 1e-300 and 1e300.
#'
#' \strong{Algorithm.} The move-node phase moves single vertices into neighbouring communities
#' while the gain exceeds the threshold (\code{tol}); then every community
#' that is no longer connected is split into its connected components (this
#' never lowers the measure), and the two steps are repeated until a check
#' splits nothing. Only then is the graph coarsened, and the same procedure is
#' repeated on the aggregated graph until no level changes the partition:
#' every level is aggregated as a local optimum whose communities are
#' connected in the original graph.
#'
#' This multi-level pass is repeated, starting each time from the partition it
#' returned, until the partition no longer changes (fixed point). In the last
#' iteration a full move-node sweep of the original graph moved no vertex and
#' nothing had to be split, so the returned partition is a local optimum with
#' respect to moving a single vertex into a neighbouring community (up to
#' \code{tol} and to the rounding of floating-point arithmetic) and all its
#' communities are connected, whatever \code{num_threads}. The iterations after
#' the first one re-examine only the vertices near the last moves after an
#' initial full sweep. Every restart is run to its fixed point before the best
#' one is selected.
#'
#' @return An object of class \code{cluster_milano}: a list, with a \code{print}
#'         method, that has the following elements:
#' \describe{
#'   \item{membership}{Integer vector with the community of each vertex, in the
#'         order of \code{x} (of \code{igraph::V(x)} for an \code{igraph}
#'         object). Communities are numbered from 1. If the identifiers are
#'         character strings, they are the names of the vector.}
#'   \item{score}{The value of the measure for this partition.}
#'   \item{clusters_value}{Numeric vector with the score of each cluster,
#'         or \code{NULL} unless \code{collect_stats = TRUE}.}
#'   \item{iterations}{Integer vector: number of move-node sweeps performed
#'         by each move-node phase (one per coarsening level), in order,
#'         over all the iterations of the fixed point.}
#'   \item{seed}{The master seed actually used (numeric). Re-running with
#'         \code{seed} set to this value and the same \code{n_restarts}
#'         reproduces the result exactly if \code{num_threads = 1}. \code{NA} when the run was launched
#'         with an exact 64-bit seed string (no master exists in that case).}
#'   \item{winning_restart}{1-based index of the restart that produced the
#'         returned partition.}
#'   \item{seed_winning}{Character string: the exact 64-bit seed used by the
#'         winning restart (returned as a string because R doubles are exact
#'         only up to 2^53). Pass it back as \code{seed} to reproduce that
#'         single winning run directly.}
#'   \item{levels_per_iteration}{Integer vector: number of move-node phases
#'         (coarsening levels) of each iteration of the fixed point of the
#'         winning restart. Its length is the number of iterations and its sum
#'         is the length of \code{iterations}.}
#' }
#'
#' @references
#' Avellone et al. (2023), \doi{10.1007/s10288-023-00559-z}.
#'
#' Avellone et al. (2025), \doi{10.1016/j.ins.2025.123032}.
#'
#' @seealso \code{\link{global_persistence}}, \code{\link{local_persistence}}
#'
#' @examples
#' library(scalednap)
#'
#' # --- EXAMPLE 1: Standard input (vectors and matrices) ---
#' edg <- c(1, 2, 1, 3, 1, 4, 2, 3, 3, 4, 4, 5, 5, 6, 5, 7, 6, 7)
#' edge_list <- matrix(edg, ncol = 2, byrow = TRUE)
#' vertex <- c(1, 2, 3, 4, 5, 6, 7)
#' res <- cluster_milano(x = vertex, edge_list = edge_list, n_restarts = 10)
#' res
#' res$membership
#'
#' # --- EXAMPLE 2: igraph input ---
#' if (requireNamespace("igraph", quietly = TRUE)) {
#'   g <- igraph::make_ring(10)
#'   res <- cluster_milano(g, seed = 1)
#'   # as a "communities" object of igraph, e.g. for plot() and sizes()
#'   igraph::make_clusters(g, res$membership, algorithm = "Milano")
#' }
#'
#' @export
cluster_milano <- function(x, ...) {
  UseMethod("cluster_milano")
}

#' @rdname cluster_milano
#' @param edge_list  Matrix or data frame with two columns: each row is an edge,
#'                   given by the identifiers of its endpoints, which must appear
#'                   in \code{x}. Not used for an \code{igraph} object.
#' @param weights    Numeric vector of edge weights, finite and > 0 (zero, negative,
#'                   infinite or missing weights are an error), in the order of
#'                   the edges. If \code{NULL}, the weights are the edge attribute
#'                   \code{weight} of the \code{igraph} object, if present, and 1
#'                   otherwise.
#' @param membership Integer vector with the starting partition: \code{membership[i] = k}
#'                   if vertex \code{i} belongs to cluster \eqn{C_k}, with
#'                   \code{k} between 1 and the number of vertices.
#'                   If \code{NULL}, each vertex starts in its own cluster.
#' @param H0         Selects the quality measure. If \code{NULL}, the persistence
#'                   probability. If \code{0} (default), the null-adjusted
#'                   persistence (NAP). If a value in \eqn{(0, 1]}, the scaled
#'                   null-adjusted persistence (Scaled-NAP,
#'                   \eqn{sNAP_{\alpha}}), with scaling exponent \eqn{\alpha}
#'                   equal to \code{H0}. See Details.
#' @param seed       Two forms are accepted. A single non-negative integer is
#'                   the \emph{master seed}. If it is positive and
#'                   \code{num_threads = 1}, the run is fully reproducible: the
#'                   seeds of the individual restarts are derived
#'                   deterministically from the master (SplitMix64 mixing). If
#'                   \code{NULL} or \code{0}, the master is drawn from the
#'                   generator of R, so that \code{\link{set.seed}} makes the run
#'                   reproducible, and it is reported in the result.
#'                   Alternatively, a digit string (e.g. the
#'                   \code{seed_winning} field of a previous result) is an
#'                   \emph{exact 64-bit seed} used as it is, with no derivation:
#'                   it reproduces that single restart and requires
#'                   \code{n_restarts = 1}.
#' @param n_restarts Positive integer: number of independent restarts (default
#'                   \code{1}). The best partition across restarts is returned;
#'                   \code{winning_restart} in the result tells which one won.
#' @param tol        Optional minimum gain of a move (>= 0). If \code{NULL}
#'                   (default), 0: a vertex moves only if the score strictly increases.
#' @param max_level  Optional integer: maximum number of move-node sweeps performed in
#'                   each move-node phase (at each coarsening level of each
#'                   iteration). It does not limit the number of levels.
#'                   The fixed point is still reached (it only stops after a
#'                   full sweep that moves no vertex).
#'                   If \code{0} (default) or \code{NULL}, sweeps are repeated until
#'                   no vertex moves.
#' @param num_threads Number of threads for the move-node phase. \code{1} (default)
#'                   runs the deterministic sequential mode; values greater than 1
#'                   enable the lock-free parallel mode (Hogwild!), which is NOT
#'                   deterministic even for a fixed seed. At most the number of
#'                   hardware threads is used.
#' @param collect_stats Logical. If \code{TRUE}, the per-cluster scores are
#'                   computed and returned in \code{clusters_value}. Default \code{FALSE}.
#' @export
cluster_milano.default <- function(x, edge_list, weights = NULL, membership = NULL, H0 = 0, seed = NULL, n_restarts = 1L, tol = NULL, max_level = 0L, num_threads = 1L, collect_stats = FALSE, ...) {
  .check_dots(...)
  graph <- .prepare_graph(x, edge_list, weights)
  n <- length(graph$vertex)

  # --- Validate Membership ----------------------------------------------------
  if (is.null(membership)) {
    membership <- seq_len(n)
  } else {
    membership <- .check_membership(membership, n)
    if (any(membership > n)) {
      stop(sprintf("membership values must be between 1 and %d.", n), call. = FALSE)
    }
  }
  H0 <- .check_H0(H0)

  # --- Validate Seed ----------------------------------------------------------
  # Two forms:
  #  - numeric: MASTER seed; the seeds of the restarts are derived from it in C++
  #    (SplitMix64). NULL or 0: the master is drawn from R's generator, so that
  #    set.seed() makes the run reproducible.
  #  - digit string: exact 64-bit seed (e.g. the seed_winning element of a
  #    previous result), used as it is; it requires n_restarts = 1.
  if (!is.null(seed)) {
    if (is.character(seed)) {
      if (length(seed) != 1L || is.na(seed) || !grepl("^[0-9]+$", seed)) {
        stop("character seed must be a single digit string (e.g. the seed_winning field of a previous run).", call. = FALSE)
      }
    } else if (!is.numeric(seed) || length(seed) != 1L || is.na(seed) ||
               seed < 0 || seed != round(seed)) {
      stop("seed must be a single non-negative integer (master seed) or a digit string (exact 64-bit seed).", call. = FALSE)
    } else {
      if (seed > .Machine$integer.max) {
        stop("numeric seed exceeds .Machine$integer.max: pass it as a digit string for exact 64-bit seeds.", call. = FALSE)
      }
      seed <- as.integer(seed)
    }
  }
  if (is.null(seed) || identical(seed, 0L)) seed <- sample.int(.Machine$integer.max, 1L)
  # --- Validate n_restarts ------------------------------------------------------
  if (!is.numeric(n_restarts) || length(n_restarts) != 1L || is.na(n_restarts) ||
      n_restarts < 1 || n_restarts > .Machine$integer.max || n_restarts != round(n_restarts)) {
    stop("n_restarts must be a single positive integer.", call. = FALSE)
  }
  n_restarts <- as.integer(n_restarts)
  if (is.character(seed) && n_restarts != 1L) {
    stop("a character seed identifies a single exact restart: n_restarts must be 1 (use a numeric master seed for multi-restart).", call. = FALSE)
  }
  # --- Validate tol -----------------------------------------------------------
  if (!is.null(tol)) {
    if (!is.numeric(tol) || length(tol) != 1L || !is.finite(tol) || tol < 0) {
      stop("tol must be a single finite numeric value >= 0, or NULL.", call. = FALSE)
    }
  }
  # --- Validate max_level -----------------------------------------------------
  if (is.null(max_level)) {
    max_level <- 0L
  }
  if (!is.numeric(max_level) || length(max_level) != 1L || is.na(max_level) ||
      max_level < 0 || max_level > .Machine$integer.max || max_level != round(max_level)) {
    stop("max_level must be a single non-negative integer.", call. = FALSE)
  }
  # --- Validate num_threads ---------------------------------------------------
  if (!is.numeric(num_threads) || length(num_threads) != 1L ||
      is.na(num_threads) || num_threads < 1 || num_threads > .Machine$integer.max ||
      num_threads != round(num_threads)) {
    stop("num_threads must be a single positive integer.", call. = FALSE)
  }
  num_threads <- as.integer(num_threads)
  # --- Validate collect_stats -------------------------------------------------
  if (!is.logical(collect_stats) || length(collect_stats) != 1L || is.na(collect_stats)) {
    stop("collect_stats must be a single logical value (TRUE or FALSE).", call. = FALSE)
  }
  if (!is.null(tol) && !is.double(tol)) tol <- as.numeric(tol)
  if (!is.integer(max_level)) max_level <- as.integer(max_level)

  result <- .run_core(
    .Call(C_cluster_milano, graph$vertex, graph$edge_list, graph$weights, membership, H0,
          seed, n_restarts, tol, max_level, num_threads, collect_stats),
    graph$vertex
  )
  if (is.character(x)) names(result$membership) <- graph$vertex
  class(result) <- "cluster_milano"
  result
}

#' @rdname cluster_milano
#' @export
cluster_milano.igraph <- function(x, membership = NULL, H0 = 0, seed = NULL, n_restarts = 1L, tol = NULL, max_level = 0L, num_threads = 1L, collect_stats = FALSE, weights = NULL, ...) {
  .check_dots(...)
  g_data <- .extract_from_igraph(x)

  cluster_milano.default(
    x = g_data$vertex,
    edge_list = g_data$edge_list,
    weights = if (is.null(weights)) g_data$weights else weights,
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

#' @rdname cluster_milano
#' @export
print.cluster_milano <- function(x, ...) {
  k <- max(0L, x$membership)
  sizes <- tabulate(x$membership, nbins = k)
  cat(sprintf("Partition of %d vertices into %d communities, score %s\n",
              length(x$membership), k, format(x$score)))
  if (k > 0L) {
    shown <- sort(sizes, decreasing = TRUE)[seq_len(min(k, 10L))]
    cat("Community sizes: ", paste(shown, collapse = " "),
        if (k > 10L) sprintf(" ... (%d more)", k - 10L), "\n", sep = "")
  }
  cat("Elements: ", paste(names(x), collapse = ", "), "\n", sep = "")
  invisible(x)
}
