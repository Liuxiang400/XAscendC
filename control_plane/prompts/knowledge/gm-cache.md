# Scalar GM writes and ownership
Revision: 20261004.1; source: CANN Community 8.1.RC1.alpha002 SetValue; Atlas A2 / 910B scope. Recheck installed headers and actual runtime.

Constraint: GlobalTensor scalar writes use per-core DCache; writeback operates on 64-byte lines. Distinct element indices do not establish exclusive physical ownership. Immediate visibility requires the documented cache maintenance. Cache cleaning does not repair overlapping multi-core ownership.
Symptoms: nondeterministic overwritten values or corruption near core boundaries. Applicability: scalar GM stores, including output indices. Check the byte addresses for every core and every output, align ownership boundaries, and compare a registered public case after changing ownership. This is a hypothesis until measured; mismatch counts do not prove a cache cause.

[Official SetValue documentation](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1alpha002/apiref/ascendcopapi/atlasascendc_api_07_00028.html)
