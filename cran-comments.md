## Update from 1.0.0 to 2.0.0

New version of the algorithm: the communities returned are connected and the
partition is a local optimum for single-vertex moves (see NEWS.md).

Version 1.0.0 does not install on the CRAN macOS machines: their SDKs (11.3
and 14.5) lack parts of the C++20 standard library that the package uses
(std::format and the arithmetic operations of std::atomic<double>). Version
2.0.0 still needs them; it installs from source with a current Xcode.

## R CMD check results

0 errors | 0 warnings | 0 notes  (TO BE COMPLETED after the checks below)

## Test environments

* local: macOS, R 4.5.0
* GitHub Actions: macOS, Windows and Ubuntu (R release), Ubuntu (R devel and
  oldrel-1)  (TO BE CONFIRMED)
* win-builder: R-devel  (TO BE CONFIRMED)

## Reverse dependencies

None.
