# Internal helpers shared by the exported functions: input extraction from
# igraph objects and validation of the arguments.

# Vertices, edges and weights of an undirected igraph object.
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
    vertex <- seq_len(igraph::vcount(x))
    edge_list <- igraph::as_edgelist(x, names = FALSE)
  } else {
    vertex <- igraph::V(x)$name
    edge_list <- igraph::as_edgelist(x, names = TRUE)
  }

  list(vertex = vertex, edge_list = edge_list, weights = weights)
}

# `...` is there only for the generics: whatever lands in it is a misspelled or
# unsupported argument, which must not be ignored silently.
.check_dots <- function(...) {
  if (...length() == 0L) return(invisible(NULL))
  nms <- names(list(...))
  if (is.null(nms)) nms <- rep("", ...length())
  nms[nms == ""] <- "<unnamed>"
  stop("unused argument(s): ", paste(nms, collapse = ", "), ".", call. = FALSE)
}

# Vertex identifiers as character strings. Whole numbers are written in full:
# as.character(1e5) is "1e+05" while as.character(100000L) is "100000", so the
# same vertex would get two names. Strings are converted to UTF-8, because the C++
# code compares their bytes: the same name may come in two encodings.
.as_label <- function(x) {
  if (is.character(x)) return(enc2utf8(x))
  if (is.numeric(x) && !is.object(x)) {
    out <- as.character(x)
    whole <- is.finite(x) & x == round(x) & abs(x) < 2^53
    out[whole] <- sprintf("%.0f", x[whole] + 0)
    return(out)
  }
  enc2utf8(as.character(x))
}

# Validates vertices, edges and weights and returns them in the form the C++
# code expects.
.prepare_graph <- function(vertex, edge_list, weights) {
  if (!is.vector(vertex) || is.list(vertex)) {
    stop("vertex must be a vector.", call. = FALSE)
  }
  if (anyNA(vertex)) {
    stop("vertex contains missing values.", call. = FALSE)
  }
  vertex <- .as_label(vertex)
  if (anyDuplicated(vertex)) {
    stop("vertex contains duplicated values.", call. = FALSE)
  }

  if (!(is.matrix(edge_list) || is.data.frame(edge_list)) || ncol(edge_list) != 2L) {
    stop("edge_list must be a matrix or a data frame with two columns.", call. = FALSE)
  }
  if (anyNA(edge_list)) {
    stop("edge_list contains missing values.", call. = FALSE)
  }
  n_edges <- nrow(edge_list)
  ends <- if (is.data.frame(edge_list)) {
    c(.as_label(edge_list[[1L]]), .as_label(edge_list[[2L]]))
  } else {
    .as_label(as.vector(edge_list))
  }
  if (!all(ends %in% vertex)) {
    stop("edge_list contains values not belonging to vertex.", call. = FALSE)
  }

  if (is.null(weights)) {
    weights <- rep(1.0, n_edges)
  } else {
    if (!is.vector(weights) || is.list(weights)) {
      stop("weights must be a vector.", call. = FALSE)
    }
    if (length(weights) != n_edges) {
      stop(sprintf("weights must have length %d.", n_edges), call. = FALSE)
    }
    if (!is.numeric(weights) || any(!is.finite(weights)) || any(weights <= 0)) {
      stop("weights must be positive finite values.", call. = FALSE)
    }
    # Beyond these bounds the strengths, their sum or its inverse leave the range
    # of double precision.
    if (n_edges > 0L && !(sum(weights) >= 1e-300 && sum(weights) <= 1e300)) {
      stop("the sum of the weights must be between 1e-300 and 1e300: rescale them.", call. = FALSE)
    }
  }

  list(vertex = vertex,
       edge_list = matrix(ends, ncol = 2L),
       weights = as.double(weights))
}

# Cluster labels: whole numbers >= 1, one per vertex.
.check_membership <- function(membership, n) {
  if (length(membership) != n) {
    stop("membership and vertex must agree on length.", call. = FALSE)
  }
  if (!is.numeric(membership) || anyNA(membership) || any(membership < 1) ||
      any(membership != round(membership)) || any(membership > .Machine$integer.max)) {
    stop("membership must contain positive integer cluster labels (>= 1).", call. = FALSE)
  }
  as.integer(membership)
}

# Quality measure: NULL (persistence probability) or a number in [0, 1].
.check_H0 <- function(H0) {
  if (is.null(H0)) return(NULL)
  if (!is.numeric(H0) || length(H0) != 1L || is.na(H0) || H0 < 0 || H0 > 1) {
    stop("H0 must be NULL (persistence probability) or a single numeric value between 0 and 1.",
         call. = FALSE)
  }
  as.numeric(H0)
}

# Evaluates a call to the C++ code and reports its errors in terms of the
# arguments of the user: no source file, and the repeated edge by vertex name.
.run_core <- function(expr, vertex) {
  tryCatch(expr, error = function(e) {
    msg <- sub("^[^ ]*\\.(cpp|h):[0-9]+: ", "", conditionMessage(e))
    at <- regmatches(msg, regexec("parallel edge at vertex ([0-9]+)", msg))[[1L]]
    if (length(at) == 2L) {
      msg <- sprintf("edge_list contains a repeated edge at vertex %s: the graph must be simple.",
                     vertex[as.numeric(at[2L]) + 1])
    }
    stop(msg, call. = FALSE)
  })
}
