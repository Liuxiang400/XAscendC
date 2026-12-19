# Dtype and API scope
Revision: 20261004.1; CANN Community 8.3.RC1.alpha002 API catalog, Atlas A2/910B only after local declaration/build verification.

An API name in a catalog does not prove that a particular dtype, overload or architecture is supported. Check `c220-api-cheatsheet.md` in this directory as the primary lookup for exact `dav_c220` signatures and `SupportType` constraints before grepping SDK headers. Read the exact installed declaration and product table when an API or overload is absent from the cheatsheet. Distinguish data movement of bits from arithmetic support; conversion must preserve the task's semantics and check tolerances. Do not infer int64 arithmetic support from an int64 indices output.
Symptoms: overload/compiler failures or dtype-specific correctness errors. Verify ABI types, byte sizes, promotion, valid masks and conversion limits. The supplied generic Add/Sqrt examples demonstrate concrete data paths; compile them on the configured Direct Launch runtime before generalizing. Their presence does not certify a new dtype/path.

[Official API catalog](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/83RC1alpha002/API/ascendcopapi/atlasascendc_api_07_00112.html)
