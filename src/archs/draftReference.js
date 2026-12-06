import { grp, op, par, root } from "../lib/graph/ir.js";
import { speculativeGraphs } from "../lib/speculativeGraphs.js";
import { gemmaMtp, qwenNextMtp } from "./mtpReference.js";

export default {
  id: "draft-reference",
  modelTypes: ["draft_reference"],
  spec(c) {
    const draft = speculativeGraphs[c.draft_method];
    if (!Object.hasOwn(speculativeGraphs, c.draft_method) || c.draft_method === "speculative")
      throw new Error("找不到這個草稿模型架構。");
    return { draft, draftMethod: c.draft_method };
  },
  build({ draft, draftMethod }) {
    if (draftMethod === "mtp-gemma4") return gemmaMtp();
    if (draftMethod === "mtp-qwen3-next") return qwenNextMtp();
    const { rows } = draft;
    const inputs = rows[0].map(label => op(label, { kind: "io" }));
    const stages = rows.slice(1, -1).map((row, i) => {
      const nodes = row.map((label, j) => {
        const from = draft.links?.[i]?.filter(([, to]) => to === j).map(([src]) => rows[i][src]);
        return op(label, { kind: "attn", from });
      });
      return nodes.length === 1 ? nodes[0] : par(nodes.map(node => ({ c: [node] })));
    });
    return root(inputs.length === 1 ? inputs[0] : par(inputs.map(node => ({ c: [node] }))),
      grp("草稿模型", { kind: "layer" }, stages),
      op(rows.at(-1)[0], { kind: "io" }));
  },
};
