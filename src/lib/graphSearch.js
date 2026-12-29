import { paramsOf } from "./graph/ir.js";

/* 在圖上找到第一個 label 符合的節點，回傳它的 id 和需要展開的上層。圖片分支只有 vision = true 時才找。 */
export function findInGraph(graph, re, vision=false){
  if (!graph || !re) return null;
  const walk=(n,id,anc)=>{
    if ((n.t==="op"||n.t==="grp") && !n.root && re.test(n.label)) return {id,anc};
    let kids=[];
    if (n.t==="grp") kids=n.c.map((c,i)=>[c,id+"."+i,n.root?anc:[...anc,id]]);
    else if (n.t==="res") kids=n.c.map((c,i)=>[c,id+"."+i,anc]);
    else if (n.t==="par") n.b.forEach((b,bi)=>{ if (b.label==="圖片" && !vision) return; b.c.forEach((c,i)=>kids.push([c,id+".b"+bi+"."+i,anc])); });
    for (const [c,cid,a] of kids){ const r=walk(c,cid,a); if (r) return r; }
    return null;
  };
  return walk(graph,"r",[]);
}
export function findNode(graph, re, vision=false){
  const hit=findInGraph(graph,re,vision); if (!hit) return null;
  let n=graph;
  for (const part of hit.id.split(".").slice(1)){
    if (part.startsWith("b")){ n={c:n.b[+part.slice(1)].c}; continue; }
    n=n.c[+part];
  }
  return n;
}
/** 找到的節點本身一份（不乘 repeat）的參數量 */
export const pOf = (graph, re, vision=false) => { const n=findNode(graph,re,vision); return n ? paramsOf({...n,repeat:1}) : 0; };

/**
 * 圖內搜尋：找出 label、說明文字或權重名稱含有關鍵字（不分大小寫）的所有方塊，照圖上由上到下的順序。
 * 回傳 [{id, anc, label}]；anc 是要展開的上層群組。圖片分支也一起找。
 */
export function searchGraph(graph, q){
  const k = (q || "").trim().toLowerCase();
  if (!graph || !k) return [];
  const out = [];
  const walk = (n, id, anc) => {
    if ((n.t === "op" || n.t === "grp") && !n.root){
      const hay = [n.label, n.sub, ...(n.w || []).map(w => w[0])].filter(x => typeof x === "string").join(" ").toLowerCase();
      if (hay.includes(k)) out.push({ id, anc, label: n.label });
    }
    if (n.t === "grp") n.c.forEach((c, i) => walk(c, id + "." + i, n.root ? anc : [...anc, id]));
    else if (n.t === "res") n.c.forEach((c, i) => walk(c, id + "." + i, anc));
    else if (n.t === "par") n.b.forEach((b, bi) => b.c.forEach((c, i) => walk(c, id + ".b" + bi + "." + i, anc)));
  };
  walk(graph, "r", []);
  return out;
}
