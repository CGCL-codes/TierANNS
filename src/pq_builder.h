#pragma once

#include "tieranns/config.h"

namespace tieranns {
// Generate missing PQ files or validate an existing pair before building the graph.
template <class T>
void prepare_pq(const Config& config);
}  // namespace tieranns
