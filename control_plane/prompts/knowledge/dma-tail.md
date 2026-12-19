# Alignment and tails
Revision: 20261004.1; official CANN nonaligned-transfer article (2025-06-27), Atlas A2 where DataCopyPad is supported. Validate overloads in installed headers.

Ordinary DataCopy and UB vector operands require the documented 32-byte alignment. DataCopyPad supplies a nonaligned path; its block length/stride units differ from ordinary transfer parameters. Padding is not valid input. Compute a mask/logical length and avoid writing beyond the allocated GM output. Recheck each dtype and each tail; do not round a GM transfer upward without proving the extra allocation and ownership.
Symptoms: boundary-only corruption, missing tail elements, failures when dtype changes alignment. Verify byte sizes, strides, UB allocation, valid count and output ownership in source, then choose a public nondivisible case and a separate aligned regression. Read Add/Sqrt source beside this directory for queue organization; those examples are not arbitrary strided kernels.

[Official nonaligned-transfer guide](https://www.hiascend.com/developer/techArticles/20250627-1)
