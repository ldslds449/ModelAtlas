import { paramsOf } from "./model.js";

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
