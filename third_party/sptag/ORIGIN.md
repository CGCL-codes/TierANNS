# SPTAG

The CPU index backend derives from [Microsoft SPTAG](https://github.com/microsoft/SPTAG)
through ANNS-with-CPU-GPU-SSD at revision `f1a86bd60cc065d1fa4c44e9fd5935b5c446ac77`.
It is distributed under the [MIT license](LICENSE).

TierANNS uses the BKT tree and neighborhood graph for routing. Local changes
include replicated posting ID serialization, the Fusion layout writer, packed
graph rows with BKT marker preservation, and FP16 routing for 96-dimensional
float vectors. The query engine and SSD reader live in the main source tree.
