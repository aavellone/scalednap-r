# Correctness of the objective family (persistence probability, NAP, Scaled-NAP,
# modularity) against values computed by hand from the definitions in the paper.
#
# Reference graph: two triangles {1,2,3} and {4,5,6} joined by the bridge 3-4.
#   m = 7 edges, 2S = 14, vol(C1) = vol(C2) = 7, internal weight per cluster = 6.
#   P*_C   = 6/7 - 7/14           = 0.3571429      (local NAP)
#   NAP    = 2 * P*_C             = 0.7142857
#   sNAP_a = 2 * (0.5)^a * P*_C   (pi_C = vol/2S = 0.5)
#     a=1 : 0.3571429  (= modularity)   a=0.5 : 0.5050763
#   Ppers  = 2 * 6/7              = 1.7142857      (persistence probability)

g_edges <- function() {
  matrix(c(1, 2, 1, 3, 2, 3, 4, 5, 4, 6, 5, 6, 3, 4), ncol = 2, byrow = TRUE)
}
g_vertex <- 1:6
g_true   <- c(1, 1, 1, 2, 2, 2)
Pstar    <- 6 / 7 - 0.5

test_that("global_persistence matches the paper's formulas", {
  el <- g_edges()
  expect_equal(global_persistence(g_vertex, edge_list = el, membership = g_true, H0 = 0)$score,
               2 * Pstar, tolerance = 1e-6)                                   # NAP
  expect_equal(global_persistence(g_vertex, edge_list = el, membership = g_true, H0 = 1)$score,
               2 * 0.5 * Pstar, tolerance = 1e-6)                            # sNAP_1
  expect_equal(global_persistence(g_vertex, edge_list = el, membership = g_true, H0 = 0.5)$score,
               2 * sqrt(0.5) * Pstar, tolerance = 1e-6)                      # sNAP_0.5
  expect_equal(global_persistence(g_vertex, edge_list = el, membership = g_true, H0 = NULL)$score,
               2 * (6 / 7), tolerance = 1e-6)                               # persistence prob.
})

test_that("Scaled-NAP at alpha = 1 equals modularity (the paper's bridge)", {
  skip_if_not_installed("igraph")
  el <- g_edges()
  g  <- igraph::graph_from_edgelist(el, directed = FALSE)
  expect_equal(global_persistence(g_vertex, edge_list = el, membership = g_true, H0 = 1)$score,
               igraph::modularity(g, g_true), tolerance = 1e-8)
})

test_that("local_persistence returns the single-cluster NAP", {
  el <- g_edges()
  lp <- local_persistence(g_vertex, edge_list = el, cluster = c(1, 1, 1, 0, 0, 0), H0 = 0)
  expect_equal(as.numeric(lp), Pstar, tolerance = 1e-6)
})

test_that("weighted NAP matches the hand-computed value", {
  el <- g_edges()
  w  <- c(1, 1, 1, 1, 1, 1, 5)        # heavy bridge
  # vol(C) = 11, internal = 6, 2S = 22 -> P*_C = 6/11 - 11/22 = 0.0454545
  expect_equal(global_persistence(g_vertex, edge_list = el, weights = w,
                                  membership = g_true, H0 = 0)$score,
               2 * (6 / 11 - 11 / 22), tolerance = 1e-6)
})
