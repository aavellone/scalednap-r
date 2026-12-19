#pragma once
// =============================================================================
// grafi.h — SHIM. Milano now uses the shared core::UGraph (identical CSR
// construction: self-loops skipped, rows sorted by dst, parallel edges rejected)
// so Milano's results are bit-identical. UGraph was the only concrete subclass,
// so the abstract Graph base is collapsed to the concrete type and the virtual
// dispatch on EdgesOf disappears. These aliases keep all Milano code unchanged.
//
// The graph itself (core::UGraph) is the single source of truth in core/; this
// shim only projects it onto Milano's local names.
// =============================================================================
#include "core_graph.h"      // shared graph, found via -I../core
#include "my_exception.h"    // preserve transitive include relied on by Milano code

namespace Milano {
    using Node     = core::Node;
    using Edge     = core::Edge;
    using EdgeList = core::EdgeList;
    using EdgeRange = core::EdgeRange;
    using Graph    = core::UGraph;   // abstract base collapsed to the concrete type
    using UGraph   = core::UGraph;
}
