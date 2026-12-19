# What the documentation states about the arguments, the measures and the input.
i_el <- matrix(c(1, 2, 1, 3, 1, 4, 2, 3, 3, 4, 4, 5, 5, 6, 5, 7, 6, 7),
               ncol = 2, byrow = TRUE)
i_vertex <- 1:7
i_mem <- c(1, 1, 1, 1, 2, 2, 2)
i_clu <- c(1, 1, 1, 1, 0, 0, 0)
i_w <- c(100, rep(1, 8))

test_that("the measures follow the documented formulas", {
  s <- tabulate(as.vector(i_el), 7)
  S <- sum(s)
  for (h0 in list(NULL, 0, 0.5, 1)) {
    expected <- vapply(1:2, function(k) {
      w <- sum(i_mem[i_el[, 1]] == k & i_mem[i_el[, 2]] == k)
      sc <- sum(s[i_mem == k])
      if (is.null(h0)) 2 * w / sc else (2 * w / sc - sc / S) * (sc / S)^h0
    }, numeric(1))
    r <- global_persistence(i_vertex, edge_list = i_el, membership = i_mem, H0 = h0)
    expect_equal(r$clusters_value, expected)
    expect_equal(r$score, sum(expected))
  }
})

test_that("the value of an empty cluster is 0", {
  for (h0 in list(NULL, 0, 0.5, 1)) {
    r <- global_persistence(i_vertex, edge_list = i_el,
                            membership = c(1, 1, 1, 1, 3, 3, 3), H0 = h0)
    expect_identical(r$clusters_value[2], 0)
    expect_identical(local_persistence(i_vertex, edge_list = i_el,
                                       cluster = rep(0, 7), H0 = h0), 0)
  }
})

test_that("unknown arguments are an error", {
  expect_error(cluster_milano(i_vertex, edge_list = i_el, nrestarts = 10), "nrestarts")
  expect_error(global_persistence(i_vertex, edge_list = i_el, membership = i_mem, alpha = 1),
               "alpha")
  expect_error(local_persistence(i_vertex, edge_list = i_el, cluster = i_clu, alpha = 1),
               "alpha")
})

test_that("the igraph methods use the weights", {
  skip_if_not_installed("igraph")
  g <- igraph::graph_from_edgelist(i_el, directed = FALSE)
  gw <- g
  igraph::E(gw)$weight <- i_w
  expect_error(cluster_milano(g, nrestarts = 10), "nrestarts")
  expect_error(global_persistence(g, membership = i_mem, alpha = 1), "alpha")
  expect_error(local_persistence(g, cluster = i_clu, alpha = 1), "alpha")

  ref <- cluster_milano(i_vertex, edge_list = i_el, weights = i_w, seed = 1)
  expect_identical(cluster_milano(g, weights = i_w, seed = 1), ref)
  expect_identical(cluster_milano(gw, seed = 1), ref)
  ref <- global_persistence(i_vertex, edge_list = i_el, weights = i_w, membership = i_mem)
  expect_identical(global_persistence(g, membership = i_mem, weights = i_w), ref)
  expect_identical(global_persistence(gw, membership = i_mem), ref)
  ref <- local_persistence(i_vertex, edge_list = i_el, weights = i_w, cluster = i_clu)
  expect_identical(local_persistence(g, cluster = i_clu, weights = i_w), ref)
  expect_identical(local_persistence(gw, cluster = i_clu), ref)
  # the argument prevails over the attribute
  expect_identical(local_persistence(gw, cluster = i_clu, weights = rep(1, 9)),
                   local_persistence(g, cluster = i_clu))
})

test_that("integer and double identifiers name the same vertices", {
  v <- 99998:100002
  el <- cbind(99998:100001, 99999:100002)
  ref <- cluster_milano(1:5, edge_list = cbind(1:4, 2:5), seed = 1)
  el_dbl <- el
  storage.mode(el_dbl) <- "double"
  expect_identical(cluster_milano(v, edge_list = el_dbl, seed = 1), ref)
  expect_identical(cluster_milano(as.numeric(v), edge_list = el, seed = 1), ref)
  chr <- cluster_milano(as.character(v), edge_list = el_dbl, seed = 1)
  expect_identical(unname(chr$membership), ref$membership)
})

test_that("the same name in two encodings is the same vertex", {
  utf8 <- c("\u00e9", "b", "c")
  latin1 <- iconv(utf8, "UTF-8", "latin1")
  ref <- cluster_milano(utf8, edge_list = cbind(utf8[1:2], utf8[2:3]), seed = 1)
  expect_identical(cluster_milano(utf8, edge_list = cbind(latin1[1:2], latin1[2:3]), seed = 1),
                   ref)
  expect_identical(cluster_milano(latin1, edge_list = cbind(utf8[1:2], utf8[2:3]), seed = 1),
                   ref)
})

test_that("numbers too large for an integer are an error", {
  expect_error(cluster_milano(i_vertex, edge_list = i_el, n_restarts = Inf), "n_restarts")
  expect_error(cluster_milano(i_vertex, edge_list = i_el, max_level = Inf), "max_level")
  expect_error(cluster_milano(i_vertex, edge_list = i_el, num_threads = 3e9), "num_threads")
})

test_that("a two-column data frame is accepted as edge list", {
  ref <- cluster_milano(letters[1:7], edge_list = matrix(letters[i_el], ncol = 2), seed = 1)
  df <- data.frame(from = letters[i_el[, 1]], to = factor(letters[i_el[, 2]]))
  expect_identical(cluster_milano(letters[1:7], edge_list = df, seed = 1), ref)
})

test_that("invalid labels and missing values give a clear error", {
  for (m in list(c(1.7, 1, 1, 1, 2, 2, 2), c(NA, 1, 1, 1, 2, 2, 2), letters[1:7])) {
    expect_error(cluster_milano(i_vertex, edge_list = i_el, membership = m), "integer cluster labels")
    expect_error(global_persistence(i_vertex, edge_list = i_el, membership = m),
                 "integer cluster labels")
  }
  expect_error(cluster_milano(i_vertex, edge_list = i_el, membership = c(8, 1, 1, 1, 2, 2, 2)),
               "between 1 and 7")
  expect_error(cluster_milano(i_vertex, edge_list = i_el, max_level = NA_real_), "max_level")
  expect_error(cluster_milano(c(NA, 2:7), edge_list = i_el), "missing values")
})

test_that("self-loops are ignored and repeated edges are an error", {
  expect_identical(
    global_persistence(i_vertex, edge_list = rbind(i_el, c(1, 1)), membership = i_mem),
    global_persistence(i_vertex, edge_list = i_el, membership = i_mem))
  expect_error(cluster_milano(i_vertex, edge_list = rbind(i_el, c(2, 1))),
               "repeated edge at vertex 1")
  expect_error(cluster_milano(letters[1:7], edge_list = matrix(letters[rbind(i_el, c(6, 5))], ncol = 2)),
               "repeated edge at vertex e")
})

test_that("set.seed makes a run without seed reproducible", {
  g_el <- t(combn(12, 2))[seq(1, 66, by = 2), ]
  set.seed(5)
  a <- cluster_milano(1:12, edge_list = g_el, n_restarts = 3)
  b <- cluster_milano(1:12, edge_list = g_el, n_restarts = 3)
  set.seed(5)
  expect_identical(cluster_milano(1:12, edge_list = g_el, n_restarts = 3), a)
  expect_false(a$seed == b$seed)
  set.seed(5)
  expect_identical(cluster_milano(1:12, edge_list = g_el, n_restarts = 3, seed = 0), a)
  expect_identical(cluster_milano(1:12, edge_list = g_el, n_restarts = 3, seed = a$seed), a)
  # a given seed does not touch the generator of R
  set.seed(5); state <- .Random.seed
  cluster_milano(1:12, edge_list = g_el, seed = 1)
  expect_identical(.Random.seed, state)
})

test_that("the result is a list with a class and a print method", {
  res <- cluster_milano(i_vertex, edge_list = i_el, seed = 1)
  expect_s3_class(res, "cluster_milano")
  expect_type(res, "list")
  expect_named(res, c("membership", "score", "clusters_value", "iterations", "seed",
                      "winning_restart", "seed_winning", "levels_per_iteration"))
  expect_output(print(res), "7 vertices into 2 communities")
  expect_output(print(res), "Community sizes: 4 3")
  expect_invisible(print(res))
  expect_output(print(cluster_milano(1:20, edge_list = cbind(1, 2))), "9 more")
  expect_output(print(cluster_milano(integer(0), edge_list = matrix(0, 0, 2))), "0 communities")
})

test_that("character identifiers name the membership", {
  res <- cluster_milano(letters[1:7], edge_list = matrix(letters[i_el], ncol = 2), seed = 1)
  expect_named(res$membership, letters[1:7])
  expect_null(names(cluster_milano(i_vertex, edge_list = i_el, seed = 1)$membership))
  skip_if_not_installed("igraph")
  g <- igraph::graph_from_edgelist(matrix(letters[i_el], ncol = 2), directed = FALSE)
  r <- cluster_milano(g, seed = 1)
  expect_named(r$membership, igraph::V(g)$name)
  com <- igraph::make_clusters(g, r$membership, algorithm = "Milano")
  expect_equal(as.vector(igraph::sizes(com)), tabulate(r$membership))
  # with H0 = 1 the score is the modularity
  r <- cluster_milano(g, H0 = 1, seed = 1)
  expect_equal(r$score, igraph::modularity(g, r$membership))
})

test_that("labels index the cluster values", {
  for (h0 in list(NULL, 0, 0.5, 1)) {
    r <- cluster_milano(1:8, edge_list = i_el, H0 = h0, seed = 1, collect_stats = TRUE)
    expect_setequal(r$membership, seq_along(r$clusters_value))
    for (k in seq_along(r$clusters_value)) {
      expect_equal(r$clusters_value[k],
                   local_persistence(1:8, edge_list = i_el, cluster = r$membership == k, H0 = h0))
    }
  }
})

test_that("H0 is validated in the same way by every function", {
  for (h0 in list(TRUE, -0.1, 1.1, NA_real_, c(0, 1), "0")) {
    expect_error(cluster_milano(i_vertex, edge_list = i_el, H0 = h0), "H0 must be")
    expect_error(global_persistence(i_vertex, edge_list = i_el, membership = i_mem, H0 = h0),
                 "H0 must be")
    expect_error(local_persistence(i_vertex, edge_list = i_el, cluster = i_clu, H0 = h0),
                 "H0 must be")
  }
})
