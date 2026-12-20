<!-- README.md is generated from README.Rmd. Please edit that file -->

# scalednap

scalednap finds the communities of an undirected graph, weighted or not, by
maximising a persistence-based measure with the Milano local-search algorithm.
The communities returned are connected.

The measure is selected by the argument `H0`:

| `H0`          | measure                                                      |
|---------------|--------------------------------------------------------------|
| `NULL`        | persistence probability                                      |
| `0` (default) | null-adjusted persistence (NAP)                              |
| in `(0, 1]`   | scaled null-adjusted persistence (Scaled-NAP), alpha = `H0`  |

## Installation

Install the released version from [CRAN](https://CRAN.R-project.org):

``` r
install.packages("scalednap")
```

or the development version from GitHub:

``` r
# install.packages("pak")
pak::pak("aavellone/scalednap-r")
```

Building from source requires a recent C++20 compiler and standard library.

## Example

``` r
library(scalednap)

# A graph given by its vertices and its edges
edg <- c(1, 2, 1, 3, 1, 4, 2, 3, 3, 4, 4, 5, 5, 6, 5, 7, 6, 7)
edge_list <- matrix(edg, ncol = 2, byrow = TRUE)
vertex <- c(1, 2, 3, 4, 5, 6, 7)

res <- cluster_milano(x = vertex, edge_list = edge_list, seed = 42, n_restarts = 10)
res
#> Partition of 7 vertices into 2 communities, score 0.7662338
#> Community sizes: 4 3
#> Elements: membership, score, clusters_value, iterations, seed, winning_restart, seed_winning, levels_per_iteration
res$membership
#> [1] 1 1 1 1 2 2 2

# The score of a given partition
global_persistence(x = vertex, edge_list = edge_list, membership = res$membership)
#> $score
#> [1] 0.7662338
#> 
#> $clusters_value
#> [1] 0.2979798 0.4682540
```

An 'igraph' object can be given in place of the vertices and the edges:

``` r
g <- igraph::make_ring(10)
cluster_milano(g, H0 = 0.9, seed = 42)$membership
#>  [1] 1 1 2 2 2 3 3 3 1 1
```

## References

- Avellone et al. (2023), <https://doi.org/10.1007/s10288-023-00559-z>
- Avellone et al. (2025), <https://doi.org/10.1016/j.ins.2025.123032>
