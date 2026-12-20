#' @title Persistence of a single cluster
#'
#' @description
#' Value of a single cluster of vertices of an undirected graph. The measure is
#' the persistence probability, the null-adjusted persistence (NAP) or the
#' scaled null-adjusted persistence (Scaled-NAP), as selected by \code{H0}.
#' The graph is given either by a vector of vertices and an edge list, or by an
#' \code{igraph} object.
#'
#' @param x   A vector (numeric or character) with the identifiers of the graph
#'            vertices, without repetitions, OR an undirected object of class
#'            \code{igraph}.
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
#' @return Numeric scalar: the persistence probability when \code{H0 = NULL},
#'         the null-adjusted persistence (NAP) when \code{H0 = 0},
#'         or the scaled null-adjusted persistence (Scaled-NAP,
#'         \eqn{sNAP_{\alpha}}, with \eqn{\alpha} = \code{H0}) when \code{H0}
#'         is in \eqn{(0, 1]}.
#'
#' @references
#' Avellone et al. (2023), \doi{10.1007/s10288-023-00559-z}.
#'
#' Avellone et al. (2025), \doi{10.1016/j.ins.2025.123032}.
#'
#' @seealso \code{\link{cluster_milano}}, \code{\link{global_persistence}}
#'
#' @examples
#' library(scalednap)
#'
#' # --- EXAMPLE 1: Standard input (vectors and matrices) ---
#' edg <- c(1, 2, 1, 3, 1, 4, 2, 3, 3, 4, 4, 5, 5, 6, 5, 7, 6, 7)
#' edge_list <- matrix(edg, ncol = 2, byrow = TRUE)
#' vertex <- c(1, 2, 3, 4, 5, 6, 7)
#' cluster_bin <- c(1, 1, 1, 1, 0, 0, 0)
#' local_persistence(x = vertex, edge_list = edge_list, cluster = cluster_bin)
#'
#' # --- EXAMPLE 2: igraph input ---
#' if (requireNamespace("igraph", quietly = TRUE)) {
#'   g <- igraph::make_ring(10)
#'   cluster_bin <- c(rep(1, 5), rep(0, 5))
#'   local_persistence(g, cluster = cluster_bin)
#' }
#'
#' @export
local_persistence <- function(x, ...) {
  UseMethod("local_persistence")
}

#' @rdname local_persistence
#' @param edge_list  Matrix or data frame with two columns: each row is an edge,
#'                   given by the identifiers of its endpoints, which must appear
#'                   in \code{x}. Not used for an \code{igraph} object.
#' @param weights    Numeric vector of edge weights, finite and > 0 (zero, negative,
#'                   infinite or missing weights are an error), in the order of
#'                   the edges. If \code{NULL}, the weights are the edge attribute
#'                   \code{weight} of the \code{igraph} object, if present, and 1
#'                   otherwise.
#' @param cluster    Incidence vector of the cluster (0/1 or logical), in the order
#'                   of \code{x} (of \code{igraph::V(x)} for an \code{igraph}
#'                   object): \code{cluster[i] = 1} if vertex \code{i} belongs to
#'                   the cluster, 0 otherwise.
#' @param H0         Selects the quality measure. If \code{NULL}, the persistence
#'                   probability. If \code{0} (default), the null-adjusted
#'                   persistence (NAP). If a value in \eqn{(0, 1]}, the scaled
#'                   null-adjusted persistence (Scaled-NAP,
#'                   \eqn{sNAP_{\alpha}}), with scaling exponent \eqn{\alpha}
#'                   equal to \code{H0}. See Details.
#' @export
local_persistence.default <- function(x, edge_list, weights = NULL, cluster, H0 = 0, ...) {
  .check_dots(...)
  graph <- .prepare_graph(x, edge_list, weights)

  H0 <- .check_H0(H0)

  # --- Validate Cluster -------------------------------------------------------
  if (is.logical(cluster)) {
    cluster <- as.integer(cluster)
  }
  if (!is.numeric(cluster)) {
    stop("cluster must be a binary (0/1) vector.", call. = FALSE)
  }
  if (length(cluster) != length(graph$vertex)) {
    stop(sprintf("cluster must have length %d.", length(graph$vertex)), call. = FALSE)
  }
  if (!all(cluster %in% c(0, 1))) {
    stop("cluster must contain only 0 and 1.", call. = FALSE)
  }

  if (!is.integer(cluster)) {
    cluster <- as.integer(cluster)
  }

  .run_core(
    .Call(C_local_persistence, graph$vertex, graph$edge_list, graph$weights, cluster, H0),
    graph$vertex
  )
}

#' @rdname local_persistence
#' @export
local_persistence.igraph <- function(x, cluster, H0 = 0, weights = NULL, ...) {
  .check_dots(...)
  g_data <- .extract_from_igraph(x)

  local_persistence.default(
    x = g_data$vertex,
    edge_list = g_data$edge_list,
    weights = if (is.null(weights)) g_data$weights else weights,
    cluster = cluster,
    H0 = H0
  )
}
