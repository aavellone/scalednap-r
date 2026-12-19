# scalednap 2.0.0

* `cluster_milano()` now returns connected communities. At every level, a
  community that is no longer connected is split into its connected
  components before the graph is aggregated.
* `cluster_milano()` is repeated from its own result until the partition no
  longer changes. The partition returned is a local optimum with respect to
  moving a single vertex into a neighbouring community.
* The result has a new element, `levels_per_iteration`.
* Results change with respect to version 1.0.0, also for the same `seed`: the
  algorithm and the random number generator are different. With
  `num_threads = 1`, a given `seed` is now meant to give the same partition on
  every platform.
* `tol` now defaults to 0: a vertex moves only if the score strictly
  increases. `tol = 0` is accepted.
* `max_level` is the maximum number of sweeps of each move-node phase. The
  documentation of version 1.0.0 wrongly described it as the maximum number of
  aggregation levels.
* Edge weights must be finite and positive: zero, negative, infinite and
  missing weights are an error. Their sum must be between 1e-300 and 1e300.
* The `igraph` methods have the argument `weights`, which prevails over the edge
  attribute `weight`. In version 1.0.0 it was silently ignored.
* An unknown argument is an error; it was silently ignored.
* The result of `cluster_milano()` is still a list, and now it has the class
  `cluster_milano` and a `print` method. If the vertices have character
  identifiers, they are the names of `membership`.
* When `seed` is not given, the master seed is drawn from the generator of R, so
  that `set.seed()` makes the run reproducible.
* `TRUE` and `FALSE`, deprecated, are no longer accepted for `H0`: use `0` and
  `NULL`.
* Vertices such as 100000 are recognised when the vertices are integer and the
  edge list is double, or the reverse.
* Vertex names are recognised also when the vertices and the edge list have
  different encodings.
* `edge_list` can be a data frame with two columns.
* The documentation gives the formulas of the three measures, and states that
  the value of an empty cluster is 0.
* Lower memory use on large graphs.
* The package no longer needs the parts of the C++20 standard library missing
  from older macOS SDKs, with which version 1.0.0 did not compile.

# scalednap 1.0.0

* First public release.
* `cluster_milano()`: community detection by maximising a persistence-based
  objective with the Milano local-search algorithm and multi-restart search.
  The objective is selected by `H0`: persistence probability (`H0 = NULL`),
  null-adjusted persistence / NAP (`H0 = 0`), or scaled null-adjusted
  persistence / Scaled-NAP (`H0` in `(0, 1]`).
* `global_persistence()` and `local_persistence()`: score a whole partition or
  a single community under the three measures.
* Methods for base graphs (vertex/edge lists) and for 'igraph' objects.
* Reproducible results from a master seed (SplitMix64-derived restart seeds),
  identical to the Python package and the command-line tool.
