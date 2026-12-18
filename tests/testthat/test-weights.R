# Edge weights must be finite numbers > 0: zero, negative, infinite and missing
# weights are errors, both in the R functions and in the compiled engine.

w_edges <- function() {
  matrix(c(1, 2, 1, 3, 2, 3, 4, 5, 4, 6, 5, 6, 3, 4), ncol = 2, byrow = TRUE)
}
w_vertex <- 1:6
bad_values <- list(0, -1, Inf, NaN, NA_real_)

test_that("invalid weights are rejected by every function", {
  el <- w_edges()
  for (bad in bad_values) {
    w <- c(bad, rep(1, 6))
    expect_error(cluster_milano(w_vertex, edge_list = el, weights = w, seed = 1),
                 "positive finite")
    expect_error(global_persistence(w_vertex, edge_list = el, weights = w,
                                    membership = c(1, 1, 1, 2, 2, 2)),
                 "positive finite")
    expect_error(local_persistence(w_vertex, edge_list = el, weights = w,
                                   cluster = c(1, 1, 1, 0, 0, 0)),
                 "positive finite")
  }
})

test_that("the compiled engine rejects invalid weights too", {
  el <- matrix(as.character(w_edges()), ncol = 2L)
  for (bad in bad_values) {
    expect_error(.Call(scalednap:::C_global_persistence, as.character(w_vertex), el,
                       c(as.numeric(bad), rep(1, 6)), c(1L, 1L, 1L, 2L, 2L, 2L), 0),
                 "finite numbers > 0")
  }
})
