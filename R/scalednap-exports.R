#' @title scalednap: community detection by scaled null-adjusted persistence
#'
#' @description
#' Finds the vertex partition of an undirected graph that maximises a
#' persistence-based measure, with the Milano local-search algorithm
#' (\code{\link{cluster_milano}}), and computes the value of a given partition
#' (\code{\link{global_persistence}}) or of a single cluster
#' (\code{\link{local_persistence}}).
#'
#' @docType package
#' @useDynLib scalednap, .registration=TRUE, .fixes="C_"
"_PACKAGE"
