/* 相容用的入口：架構相關的程式在 src/archs/，圖的積木在 src/lib/graph/ */
export { toSpec, buildGraph, ARCHS, archOf } from "../archs/index.js";
export { paramsOf, expectedTensors, op, grp, res, par } from "./graph/ir.js";
export { actName, ACT } from "./graph/blocks.js";
export { ngramVocab } from "../archs/qwen4.js";
export { withDefaults } from "../archs/common.js";
