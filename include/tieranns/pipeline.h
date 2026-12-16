#pragma once
#include "tieranns/config.h"

namespace tieranns {
void build_index(const Config& config);
void build_reordered_index(const Config& config);
void search_index(const Config& config, bool use_gpu = false);
}  // namespace tieranns
