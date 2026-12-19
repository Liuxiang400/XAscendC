# UB capacity and queue lifetime
Revision: 20261004.1; CANN commercial 8.0.RC2 TQue; verify installed Atlas A2 API/header and capacity.

Pair AllocTensor/FreeTensor and EnQue/DeQue. These operations define lifetime and pipeline handoff; buffers cannot be reused before their producer/consumer work finishes. Budget the simultaneous byte allocation for all queues, buffer depth, scratch and dtype conversions, with required alignment. Queue depth describes outstanding enqueue/dequeue operations; it is not a capacity estimate in bytes.
Symptoms: tile-dependent corruption, deadlock, allocation failure. Verify the actual maximum live allocation and pipeline transitions for full tiles and tails. Select a public case triggering multiple tiles and a boundary regression. Do not increase tile size beyond resource bounds to reduce DMA count.

[Official TQue reference](https://www.hiascend.com/document/detail/zh/canncommercial/80RC2/apiref/opdevgapi/atlasascendc_api_07_0133.html)
