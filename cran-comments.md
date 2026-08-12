## R CMD check results

0 errors | 0 warnings | 1 note

* checking CRAN incoming feasibility ... NOTE
  Maintainer: 'Alessandro Avellone <alessandro.avellone@unimib.it>'
  New submission

This is a new submission.

The "possibly misspelled words" flagged in the DESCRIPTION are not
misspellings: 'Avellone' and 'Milano' are proper nouns (an author and the
algorithm name), 'et'/'al' are the Latin abbreviation "et al.", and
'modularity' is a standard technical term in network science.

## Test environments

* local: macOS, R 4.6.0
* win-builder: R-devel (Windows Server 2022, GCC 14.3)
* GitHub Actions (r-lib/actions/check-standard):
    - macOS, R release
    - Windows, R release (Rtools44)
    - Ubuntu, R devel / release / oldrel-1

All of the above produced 0 errors and 0 warnings. The only NOTE is the
"new submission" note (together with the false-positive misspelled words
noted above); it does not appear on the platforms that lack a spell checker.

## Compilation

The package contains a C++20 core (`SystemRequirements: C++20`). It builds with
GCC >= 13, a recent clang, and Rtools44 on Windows.

## Reverse dependencies

None (new submission).
