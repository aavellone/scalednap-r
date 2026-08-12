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

* local: macOS, R 4.6.0 (0 errors | 0 warnings | 1 note = new submission)
* TODO before submitting: win-builder (release + devel) and R-hub
  (`rhub::rhub_check()`), then paste their results here.

## Compilation

The package contains a C++20 core (`SystemRequirements: C++20`). It builds with
GCC >= 13, a recent clang, and Rtools44 on Windows.

## Reverse dependencies

None (new submission).
