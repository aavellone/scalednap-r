# cluster_milano runs the multi-level pass to its fixed point: the result is a
# local optimum for single-vertex moves into a neighbouring community, its
# communities are connected, the iteration bookkeeping is consistent, the run is
# reproducible, and the removed final_pass / max_final_rounds are rejected.

# Planted partition: 4 groups of 20 vertices, p_in = 0.3, p_out = 0.08.
# The RNG state of the caller is restored on exit.
fp_graph <- function() {
  genv <- globalenv()
  old <- if (exists(".Random.seed", envir = genv, inherits = FALSE)) get(".Random.seed", envir = genv) else NULL
  on.exit(if (is.null(old)) rm(".Random.seed", envir = genv) else assign(".Random.seed", old, envir = genv))
  set.seed(1, kind = "Mersenne-Twister")
  k <- 4L; s <- 20L; n <- k * s
  grp <- rep(seq_len(k), each = s)
  e <- which(upper.tri(matrix(0, n, n)), arr.ind = TRUE)
  p <- ifelse(grp[e[, 1]] == grp[e[, 2]], 0.3, 0.08)
  el <- e[runif(nrow(e)) < p, , drop = FALSE]
  dimnames(el) <- NULL
  list(v = seq_len(n), el = el)
}

# Single-vertex moves into a neighbouring community whose gain, computed with
# global_persistence (independent of the optimiser), exceeds tol.
fp_improving_moves <- function(v, el, m, h0, tol) {
  base <- global_persistence(v, edge_list = el, membership = m, H0 = h0)$score
  cnt <- 0L
  for (i in seq_along(v)) {
    nb <- unique(c(el[el[, 1] == v[i], 2], el[el[, 2] == v[i], 1]))
    for (c in setdiff(unique(m[match(nb, v)]), m[i])) {
      m2 <- m; m2[i] <- c
      gain <- global_persistence(v, edge_list = el, membership = m2, H0 = h0)$score - base
      if (gain > tol) cnt <- cnt + 1L
    }
  }
  cnt
}

# TRUE if every community induces a connected subgraph.
fp_connected <- function(v, el, m) {
  for (c in unique(m)) {
    members <- v[m == c]
    sub <- el[el[, 1] %in% members & el[, 2] %in% members, , drop = FALSE]
    seen <- members[1]
    repeat {
      nxt <- unique(c(sub[sub[, 1] %in% seen, 2], sub[sub[, 2] %in% seen, 1]))
      nxt <- setdiff(nxt, seen)
      if (length(nxt) == 0L) break
      seen <- c(seen, nxt)
    }
    if (length(seen) != length(members)) return(FALSE)
  }
  TRUE
}

test_that("the fixed point is a connected local optimum for single-vertex moves", {
  g <- fp_graph()
  tol <- 1e-6
  for (h0 in list(NULL, 0, 0.5, 0.9, 1)) {
    for (ml in c(0L, 1L)) {
      r <- cluster_milano(g$v, edge_list = g$el, H0 = h0, seed = 3L, tol = tol, max_level = ml)
      expect_identical(fp_improving_moves(g$v, g$el, r$membership, h0, tol), 0L)
      expect_true(fp_connected(g$v, g$el, r$membership))
      gp <- global_persistence(g$v, edge_list = g$el, membership = r$membership, H0 = h0)
      expect_equal(r$score, gp$score, tolerance = 1e-9)
      # bookkeeping: one entry per iteration, summing to the move-node phases
      expect_gte(length(r$levels_per_iteration), 1L)
      expect_identical(sum(r$levels_per_iteration), length(r$iterations))
      # the last iteration certifies: one level, one sweep that moves nothing
      expect_identical(tail(r$levels_per_iteration, 1L), 1L)
      expect_identical(tail(r$iterations, 1L), 1L)
    }
  }
})

test_that("the correction is not vacuous: some runs need more than one iteration of work", {
  g <- fp_graph()
  n_iter <- vapply(1:10, function(s)
    length(cluster_milano(g$v, edge_list = g$el, H0 = 0.5, seed = s)$levels_per_iteration), 1L)
  expect_true(any(n_iter >= 3L))
})

test_that("every restart reaches its fixed point", {
  g <- fp_graph()
  for (h0 in list(0, 0.5, 1)) {
    r <- cluster_milano(g$v, edge_list = g$el, H0 = h0, seed = 11L, n_restarts = 4L, tol = 1e-6)
    expect_identical(fp_improving_moves(g$v, g$el, r$membership, h0, 1e-6), 0L)
    expect_true(fp_connected(g$v, g$el, r$membership))
  }
})

test_that("the fixed point is reproducible for a fixed seed", {
  g  <- fp_graph()
  r1 <- cluster_milano(g$v, edge_list = g$el, H0 = 0.9, seed = 5L, n_restarts = 3L)
  r2 <- cluster_milano(g$v, edge_list = g$el, H0 = 0.9, seed = 5L, n_restarts = 3L)
  expect_identical(r1, r2)
  # the exact 64-bit seed of the winning restart reproduces it
  r3 <- cluster_milano(g$v, edge_list = g$el, H0 = 0.9, seed = r1$seed_winning)
  expect_identical(r3$membership, r1$membership)
  expect_identical(r3$score, r1$score)
  expect_identical(r3$levels_per_iteration, r1$levels_per_iteration)
})

test_that("the removed final_pass and max_final_rounds are rejected", {
  g <- fp_graph()
  expect_error(cluster_milano(g$v, edge_list = g$el, H0 = 0.9, seed = 1L, final_pass = TRUE),
               "final_pass")
  expect_error(cluster_milano(g$v, edge_list = g$el, H0 = 0.9, seed = 1L, max_final_rounds = 2L),
               "max_final_rounds")
})
