/* D：實際 trace 的計算圖（public/graphs/*.json，由 tools/trace_model.py 產生） */
import { prod, fmtP, fmtShape, esc } from "./format.js";

export const TR = {g:null, id:null, err:null, expanded:new Set(), folds:new Set(), hideShape:true, hideAux:true, zoom:1, p:null};
let index = null;
/** graphs/index.json：哪些模型有 trace（含參數量、commit）。同時呼叫多次只讀一次 */
export function traceIndex(){
  return index ??= fetch("graphs/index.json",{cache:"no-cache"})
    .then(r => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .catch(e => { index = null; throw e; });
}
export const MM_OPS = new Set(["linear","matmul","bmm","einsum","mm","baddbmm","addmm","conv1d","embedding","scaled_dot_product_attention","grouped_mm","_grouped_mm"]);
export function modKind(cls,path){
  const s=(cls+" "+path).toLowerCase();
  if (/rotary|rope/.test(s)) return "rope";
  if (/norm|gatedresidual|hyper_connection/.test(s)) return "norm";
  if (/attn|attention|deltanet|indexer/.test(s)) return "attn";
  if (/mlp|moe|expert|feedforward|ffn|intermediate|router|gate$/.test(s)) return "mlp";
  if (/embed|lm_head|wte|wpe|ple/.test(s)) return "emb";
  return "ew";
}
export function opKind(n){ if (n.kind==="shape") return "sh"; if (MM_OPS.has(n.op)) return "mm"; if (/softmax|topk/.test(n.op)) return "sm"; if (n.op==="input") return "io"; return "ew"; }
/** trace 的索引資料（{file, params, revision, traced_at…}）；回傳 {info, err}。err：notlisted（沒有這個模型）、nofetch（讀不到 graphs/） */
export async function traceInfo(id){
  try { const idx = await traceIndex(); return idx[id] ? {info:idx[id], err:null} : {info:null, err:"notlisted"}; }
  catch(e){ return {info:null, err:"nofetch"}; }
}
/** 讀取完整的 trace（大模型約 2 MB）；回傳 {g, err} */
export async function fetchTrace(info){
  try { const r = await fetch("graphs/"+info.file); if (!r.ok) throw new Error(r.status); return {g: await r.json(), err:null}; }
  catch(e){ return {g:null, err:"nofetch"}; }
}
export function setTrace(id, g, err){
  TR.id=id; TR.g=g; TR.err=err; TR.p=null;
  if (g){ TR.p=prepTrace(g); resetTrace(); }
}
export function prepTrace(g){
  const N=g.nodes, n=N.length;
  // aux：不依賴 input_ids 的計算（位置編碼的 cos/sin、causal mask…）
  const reach=new Uint8Array(n);
  N.forEach((nd,i)=>{ if (nd.op==="input") reach[i]=nd.aux?0:1; else for (const p of nd.in) if (reach[p]) { reach[i]=1; break; } });
  // 模組樹
  const kids=new Map(), addKid=(par,ch)=>{ if(!kids.has(par)) kids.set(par,new Set()); kids.get(par).add(ch); };
  const allMods=new Set(Object.keys(g.modules||{}));
  N.forEach(nd=>{ if (nd.module) allMods.add(nd.module); });
  for (const m of allMods){ if (!m) continue; const parts=m.split("."); for (let k=1;k<=parts.length;k++){ const c=parts.slice(0,k).join("."), p=parts.slice(0,k-1).join("."); addKid(p,c); } }
  const params=new Map();
  for (const [pn,sh] of Object.entries(g.params||{})){ const parts=pn.split("."), c=prod(sh); for (let k=0;k<parts.length;k++){ const m=parts.slice(0,k).join("."); params.set(m,(params.get(m)||0)+c); } }
  // 每個模組最後一個有用的輸出（拿來當收合時顯示的 shape）
  const lastOut=new Map(), nodeCount=new Map();
  N.forEach((nd,i)=>{ if (!reach[i]) return; const parts=nd.module?nd.module.split("."):[]; for (let k=1;k<=parts.length;k++){ const m=parts.slice(0,k).join("."); lastOut.set(m,i); nodeCount.set(m,(nodeCount.get(m)||0)+1); } });
  // 結構相同的連續層 → fold
  const foldOf=new Map(), folds=new Map();
  for (const [par,set] of kids){
    const ch=[...set].filter(c=>/^\d+$/.test(c.split(".").pop())).sort((a,b)=>+a.split(".").pop() - +b.split(".").pop());
    if (ch.length<2) continue;
    const sig=new Map(ch.map(c=>[c,[]]));
    N.forEach(nd=>{ if (!nd.module) return; const m=nd.module; if (!m.startsWith(par+".")) return;
      const rest=m.slice(par.length+1), seg=rest.split(".")[0], c=par+"."+seg; if (!sig.has(c)) return;
      sig.get(c).push(nd.op+"|"+rest.slice(seg.length)+"|"+nd.shape.join("x")); });
    // 外層模組直接用到某一層輸出的運算（例如 DeepStack 只加在前幾層）也算進結構，這些層就不會被併在一起
    const up=par.includes(".")?par.slice(0,par.lastIndexOf(".")):"";
    N.forEach((nd,i)=>{ if (nd.module!==up) return;
      for (const q of nd.in){ const m=N[q].module; if (!m.startsWith(par+".")) continue;
        const c=par+"."+m.slice(par.length+1).split(".")[0]; if (sig.has(c)) sig.get(c).push("ext:"+nd.op+"@"+i); } });
    const s=ch.map(c=>sig.get(c).join(";"));
    for (let i=0;i<ch.length;){ let j=i; while (j+1<ch.length && s[j+1]===s[i]) j++;
      if (j>i){ const id=`${ch[i]}~${ch[j].split(".").pop()}`; folds.set(id,{id,parent:par,members:ch.slice(i,j+1)}); for (let k=i;k<=j;k++) foldOf.set(ch[k],folds.get(id)); }
      i=j+1; }
  }
  // 預設展開：到「層的容器」為止（子模組大多是數字的模組；多模態模型有視覺和語言兩個）
  const counts=[...kids].map(([par,set])=>[par,[...set].filter(c=>/^\d+$/.test(c.split(".").pop())).length]);
  const best=Math.max(0,...counts.map(c=>c[1]));
  const containers=counts.filter(([,k])=>k>=Math.min(best,4) && k>0).map(([par])=>par);
  return {reach,kids,params,lastOut,nodeCount,foldOf,folds,containers};
}
export function resetTrace(){
  TR.expanded=new Set(); TR.folds=new Set();
  const cs=TR.p.containers;
  if (cs.length) for (const c of cs){ const parts=c.split("."); for (let k=1;k<=parts.length;k++) TR.expanded.add(parts.slice(0,k).join(".")); }
  else for (const k of (TR.p.kids.get("")||[])) TR.expanded.add(k);
}
export function repOf(mod){
  if (!mod) return null;
  const parts=mod.split("."); let cur="";
  for (let i=0;i<parts.length;i++){
    cur = i ? cur+"."+parts[i] : parts[i];
    const f=TR.p.foldOf.get(cur);
    if (f && !TR.folds.has(f.id)) return "f:"+f.id;
    if (!TR.expanded.has(cur)) return "m:"+cur;
  }
  return null;
}
export function buildVisible(){
  const g=TR.g, N=g.nodes, P=TR.p, reps=new Array(N.length), drop=new Uint8Array(N.length), bypass=new Uint8Array(N.length);
  N.forEach((nd,i)=>{
    const r=repOf(nd.module); reps[i]= r ?? "n:"+i;
    if (TR.hideAux && !P.reach[i]) drop[i]=1;
    else if (!r && TR.hideShape && nd.kind==="shape") bypass[i]=1;
  });
  const effMemo=new Map();
  const eff = i => { // 經過被略過的形狀運算，找到真正的來源
    if (effMemo.has(i)) return effMemo.get(i);
    const out=new Set();
    for (const p of N[i].in){ if (drop[p]) continue; if (bypass[p]) eff(p).forEach(x=>out.add(x)); else out.add(reps[p]); }
    effMemo.set(i,out); return out;
  };
  const vis=new Map(), edges=new Set();
  N.forEach((nd,i)=>{
    if (drop[i] || bypass[i]) return;
    const R=reps[i];
    if (!vis.has(R)) vis.set(R,{id:R,first:i});
    for (const s of eff(i)) if (s!==R) edges.add(s+"\u0001"+R);
  });
  return {vis,edges:[...edges].map(e=>e.split("\u0001")),reps};
}
export function parentCluster(mod){ // 已展開的上層模組 → cluster
  if (!mod) return null;
  return TR.expanded.has(mod) ? "c:"+mod : null;
}
export function nodeInfo(id){
  const g=TR.g, P=TR.p;
  if (id.startsWith("n:")){
    const nd=g.nodes[+id.slice(2)];
    const lines=[nd.op==="input"?nd.name:nd.op, fmtShape(nd.shape)];
    if (nd.w && nd.w.length) lines.push(nd.w.map(w=>{ const sh=g.params[w]; return w.split(".").pop()+(sh?" "+sh.join("×"):""); }).join(" · "));
    return {lines,kind:opKind(nd),parent:parentCluster(nd.module),title:(nd.module||"(top)")+"\n"+(nd.w||[]).join("\n"),click:null};
  }
  if (id.startsWith("m:")){
    const m=id.slice(2), cls=(g.modules[m]||{}).cls||"", name=m.split(".").pop(), lo=P.lastOut.get(m);
    const pc=P.params.get(m)||0, parent=m.includes(".")?m.slice(0,m.lastIndexOf(".")):"";
    const lines=[`▸ ${name}`, cls, (lo!=null?"→ "+fmtShape(g.nodes[lo].shape):"")+(pc?` · ${fmtP(pc)}`:"")].filter(Boolean);
    return {lines,kind:modKind(cls,m),parent:parentCluster(parent),title:m+`\n${P.nodeCount.get(m)||0} ops`,click:()=>TR.expanded.add(m),mod:true};
  }
  const f=P.folds.get(id.slice(2)), first=f.members[0], last=f.members[f.members.length-1];
  const cls=(g.modules[first]||{}).cls||"", lo=P.lastOut.get(last), pc=f.members.reduce((a,m)=>a+(P.params.get(m)||0),0);
  return {lines:[`▸ ${first.split(".").pop()}–${last.split(".").pop()}  × ${f.members.length}`, `${cls} · 結構相同`, (lo!=null?"→ "+fmtShape(g.nodes[lo].shape):"")+` · ${fmtP(pc)}`],
    kind:"layer",parent:parentCluster(f.parent),title:`${first} … ${last}`,click:()=>TR.folds.add(f.id),mod:true};
}

/* ELK 很大（約 1.5 MB），第一次打開 Trace 分頁時才載入。排版放在 Web Worker 裡跑，展開很多節點時畫面不會卡住；
   不能開 worker 的環境（Node、單一檔案版的 data: 網址被擋）改在主執行緒跑。 */
async function makeElk(){
  if (typeof Worker !== "undefined") try {
    const [{ default: ELK }, { default: workerUrl }] = await Promise.all([import("elkjs/lib/elk-api.js"), import("elkjs/lib/elk-worker.min.js?url")]);
    const e = new ELK({ workerUrl });
    // worker 載入失敗時 layout 不會 reject，用逾時判斷
    await Promise.race([e.layout({ id: "probe", children: [] }), new Promise((_, no) => setTimeout(() => no(new Error("timeout")), 5000))]);
    return e;
  } catch (_) {}
  const { default: ELK } = await import("elkjs/lib/elk.bundled.js");
  return new ELK();
}
const textW = t => [...t].reduce((a,ch)=>a+(ch.charCodeAt(0)>255?12.5:6.6),0);
let elk = null;
/** 用 ELK 排版目前可見的節點，回傳 {svg, W, H, infos} 或 {error} */
export async function layoutTrace(){
  const g=TR.g;
  const {vis,edges}=buildVisible();
  if (vis.size>1200) return {error:`目前要顯示 ${vis.size} 個節點，太多了。請先收合一些模組。`};
  const elkNodes=new Map(), infos=new Map(), parentOf=new Map();
  const root={id:"root",layoutOptions:{"elk.algorithm":"layered","elk.direction":"DOWN","elk.hierarchyHandling":"INCLUDE_CHILDREN",
    "elk.layered.spacing.nodeNodeBetweenLayers":"22","elk.spacing.nodeNode":"14","elk.edgeRouting":"ORTHOGONAL",
    "elk.layered.nodePlacement.strategy":"BRANDES_KOEPF","elk.padding":"[top=12,left=12,bottom=12,right=12]"},children:[],edges:[]};
  elkNodes.set("root",root);
  const ensureCluster = c => {
    if (!c) return root;
    if (elkNodes.has(c)) return elkNodes.get(c);
    const m=c.slice(2), cls=(g.modules[m]||{}).cls||"", label=`▾ ${m.split(".").pop()} · ${cls}`;
    const node={id:c,children:[],edges:[],label,mod:m,cls,
      layoutOptions:{"elk.padding":"[top=28,left=12,bottom=12,right=12]","elk.nodeSize.constraints":"MINIMUM_SIZE","elk.nodeSize.minimum":`(${textW(label)+24}, 40)`}};
    elkNodes.set(c,node);
    const parent=m.includes(".")?m.slice(0,m.lastIndexOf(".")):"";
    const pn=ensureCluster(parentCluster(parent)); pn.children.push(node); parentOf.set(c,pn.id);
    return node;
  };
  for (const id of vis.keys()){
    const inf=nodeInfo(id); infos.set(id,inf);
    const w=Math.min(340,Math.max(100,Math.max(...inf.lines.map(textW))+22));
    const n={id,width:w,height:inf.lines.length*15+12};
    const pn=ensureCluster(inf.parent); pn.children.push(n); parentOf.set(id,pn.id); elkNodes.set(id,n);
  }
  // 邊放在兩端共同的上層容器裡（ELK 的座標以容器為準）
  const chain = id => { const c=[]; let x=parentOf.get(id); while (x){ c.push(x); x=x==="root"?null:parentOf.get(x); } return c; };
  let k=0;
  for (const [a,b] of edges){
    if (!vis.has(a)||!vis.has(b)) continue;
    const ca=chain(a), cb=new Set(chain(b)), lca=ca.find(x=>cb.has(x))||"root";
    elkNodes.get(lca).edges.push({id:"e"+(k++),sources:[a],targets:[b]});
  }
  let laid;
  try {
    if (!elk) elk = await makeElk();
    laid = await elk.layout(root);
  }
  catch(e){ return {error:`排版失敗：${e.message||e}`}; }
  const abs=new Map(); const walk=(n,ox,oy)=>{ const x=ox+(n.x||0), y=oy+(n.y||0); abs.set(n.id,{x,y,w:n.width,h:n.height,n}); (n.children||[]).forEach(c=>walk(c,x,y)); };
  walk(laid,0,0);
  let html=`<defs><marker id="tah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path class="tah" d="M0 0L10 5L0 10z"/></marker></defs>`;
  const clusters=[...abs.values()].filter(v=>v.n.mod!==undefined).sort((a,b)=>a.n.id.split(".").length-b.n.id.split(".").length);
  for (const {x,y,w,h,n} of clusters)
    html+=`<g class="tc" data-c="${esc(n.mod)}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="8" class="tc-${modKind(n.cls,n.mod)}"/><text x="${x+10}" y="${y+17}" class="tc-l">${esc(n.label)}</text></g>`;
  const drawEdges=(n)=>{
    const o=abs.get(n.id);
    for (const e of (n.edges||[])) for (const s of (e.sections||[])){
      const pts=[s.startPoint,...(s.bendPoints||[]),s.endPoint].map(p=>[o.x+p.x,o.y+p.y]);
      html+=`<path class="te" d="M${pts.map(p=>p.join(" ")).join(" L")}" marker-end="url(#tah)"/>`;
    }
    (n.children||[]).forEach(drawEdges);
  };
  drawEdges(laid);
  for (const [id,inf] of infos){
    const {x,y,w,h}=abs.get(id), cx=x+w/2;
    html+=`<g class="tn tn-${inf.kind}${inf.mod?" tn-mod":""}" data-id="${esc(id)}"><title>${esc(inf.title)}</title><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6"/>`;
    inf.lines.forEach((l,i)=>{ html+=`<text x="${cx}" y="${y+18+i*15}" text-anchor="middle" class="${i===0?"tn-l":"tn-s"}">${esc(l)}</text>`; });
    html+=`</g>`;
  }
  return {svg:html, W:laid.width, H:laid.height, infos};
}
/** 點虛線框標題：收合這個模組（如果它是某個 fold 的成員，fold 也一起收回） */
export function collapseModule(m){
  TR.expanded.delete(m);
  for (const f of TR.p.folds.values()) if (f.members.includes(m)) TR.folds.delete(f.id);
}
