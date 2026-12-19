# Non-last-axis partitioning
Revision: 20261004.1; maintainer-derived address analysis, using the official 64-byte scalar writeback constraint; CANN 8.1 / Atlas A2. This is a general method, not a task solution.

For a contiguous tensor decomposed into outer, axis, inner, element address is ((outer * axis_length + step) * inner + lane) * sizeof(dtype). Assigning separate lanes to cores can still assign the same physical writeback line to multiple cores. Check all steps, both value/index outputs, tails, and base alignment. A logically disjoint partition is insufficient evidence of physical disjointness.
Symptoms: failures on non-last axes or narrow lanes. Verify by enumerating address intervals in the actual kernel partition and selecting a public case exercising that path. A different data path or ownership partition is justified by discriminating evidence; repeated failures alone establish no cause.

[Official ownership constraint](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/apiref/ascendcopapi/atlasascendc_api_07_00028.html)
