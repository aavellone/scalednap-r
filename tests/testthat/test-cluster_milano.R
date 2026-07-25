# Behaviour of the optimiser: community recovery, internal consistency between
# the reported score and the objective, genuine use of edge weights, and
# reproducibility for a fixed seed.

g_edges <- function() {
  matrix(c(1, 2, 1, 3, 2, 3, 4, 5, 4, 6, 5, 6, 3, 4), ncol = 2, byrow = TRUE)
}
g_vertex <- 1:6

test_that("cluster_milano recovers the planted communities", {
  el  <- g_edges()
  res <- cluster_milano(g_vertex, edge_list = el, H0 = 0, seed = 1, n_restarts = 5)
  expect_length(unique(res$membership), 2)
  # {1,2,3} together, {4,5,6} together, and the two apart
  expect_true(res$membership[1] == res$membership[2] &&
              res$membership[2] == res$membership[3])
  expect_true(res$membership[4] == res$membership[5] &&
              res$membership[5] == res$membership[6])
  expect_true(res$membership[3] != res$membership[4])
})

test_that("reported score equals the objective on the returned partition", {
  el <- g_edges()
  for (h0 in list(NULL, 0, 0.5, 1)) {
    res <- cluster_milano(g_vertex, edge_list = el, H0 = h0, seed = 1, n_restarts = 5)
    gp  <- global_persistence(g_vertex, edge_list = el, membership = res$membership, H0 = h0)
    expect_equal(res$score, gp$score, tolerance = 1e-6)
  }
})

test_that("edge weights change the optimal partition", {
  el      <- g_edges()
  w_bridge <- c(0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 10)   # weak triangles, strong bridge
  m_unw <- cluster_milano(g_vertex, edge_list = el, H0 = 0, seed = 1, n_restarts = 8)$membership
  m_wgt <- cluster_milano(g_vertex, edge_list = el, weights = w_bridge,
                          H0 = 0, seed = 1, n_restarts = 8)$membership
  expect_false(isTRUE(all.equal(m_unw, m_wgt)))
  # the strongly bridged nodes 3 and 4 must end up together
  expect_equal(m_wgt[3], m_wgt[4])
})

test_that("a fixed master seed is fully reproducible", {
  el <- g_edges()
  a  <- cluster_milano(g_vertex, edge_list = el, H0 = 0, seed = 42, n_restarts = 3)$membership
  b  <- cluster_milano(g_vertex, edge_list = el, H0 = 0, seed = 42, n_restarts = 3)$membership
  expect_identical(a, b)
})
