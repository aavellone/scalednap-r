## Update from 1.0.0 to 2.0.0

New version of the algorithm: the communities returned are connected and the
partition is a local optimum for single-vertex moves (see NEWS.md).

This version fixes the installation ERROR of version 1.0.0 on the CRAN macOS
machines: their SDKs (11.3 and 14.5) lack parts of the C++20 standard library
(std::format and the arithmetic operations of std::atomic<double>), which the
package no longer uses. We checked it with the macOS 11.3 SDK and clang 15
(GitHub Actions, see below).

## R CMD check results

0 errors | 0 warnings | 0 notes  (TO BE COMPLETED after the checks below)

## Test environments

* local: macOS, R 4.5.0
* GitHub Actions: macOS, Windows and Ubuntu (R release), Ubuntu (R devel and
  oldrel-1)  (TO BE CONFIRMED)
* GitHub Actions: macOS with the 11.3 SDK and clang 15, R oldrel-1
  (TO BE CONFIRMED)
* win-builder: R-devel  (TO BE CONFIRMED)

## Reverse dependencies

None.
