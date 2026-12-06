import { prod } from "./format.js";

/* dtype：safetensors header 用 BF16 / F16 / F32…；config.json 用 bfloat16 / float16… */
const DTYPE = { bfloat16:"BF16", float16:"F16", half:"F16", float32:"F32", float:"F32", float64:"F64", float8_e4m3fn:"F8_E4M3", int8:"I8", uint8:"U8" };
export const DTYPE_BYTES = { BF16:2, F16:2, F32:4, F64:8, F8_E4M3:1, F8_E5M2:1, I8:1, U8:1, I32:4, I64:8, BOOL:1 };

/** 從 config 推定權重的 dtype（多模態模型可能寫在 text_config 裡）。找不到回傳 null。 */
export function configDtype(cfg){
  if (!cfg) return null;
  const raw = cfg.torch_dtype ?? cfg.dtype ?? cfg.text_config?.torch_dtype ?? cfg.text_config?.dtype;
  if (!raw || typeof raw !== "string") return null;
  const k = raw.replace(/^torch\./,"").toLowerCase();
  return DTYPE[k] || raw.toUpperCase();
}

export function bytesOf(list, fallbackDtype){
  return list.reduce((a,t)=>a + prod(t.shape)*(DTYPE_BYTES[t.dtype || fallbackDtype] ?? 2), 0);
}

export function buildTree(list){
  const root = {kids:new Map(), tensors:[]};
  for (const t of list){
    const parts = t.name.split(".");
    let cur = root;
    for (let i=0;i<parts.length-1;i++){ const p=parts[i]; if(!cur.kids.has(p)) cur.kids.set(p,{kids:new Map(),tensors:[]}); cur=cur.kids.get(p); }
    cur.tensors.push({...t, leaf:parts[parts.length-1]});
  }
  return root;
}
export function treeBytes(n){ let b=0; for(const t of n.tensors) b+=t.bytes||0; for(const k of n.kids.values()) b+=treeBytes(k); return b; }
export function treeParams(n){ let p=0; for(const t of n.tensors) p+=prod(t.shape); for(const k of n.kids.values()) p+=treeParams(k); return p; }
export function treeSig(n){ return [...n.tensors.map(t=>t.leaf+":"+t.shape.join("x")+":"+t.dtype), ...[...n.kids].map(([k,v])=>(/^\d+$/.test(k)?"#":k)+"{"+treeSig(v)+"}")].sort().join(","); }

/**
 * 子節點清單。fold = true 時，結構完全相同的連續編號（0, 1, 2…）會併成一列「… 相同」。
 * 回傳 [{kind:"node", key, node} | {kind:"same", from, to, base, count, params}]
 */
export function childEntries(n, fold){
  const entries = [...n.kids];
  const numeric = entries.length>=2 && entries.every(([k])=>/^\d+$/.test(k));
  if (numeric) entries.sort((a,b)=>a[0]-b[0]);
  if (!fold || !numeric) return entries.map(([key,node])=>({kind:"node", key, node}));
  const out = [];
  for (let i=0;i<entries.length;){
    const sig = treeSig(entries[i][1]); let j=i;
    while (j+1<entries.length && treeSig(entries[j+1][1])===sig) j++;
    out.push({kind:"node", key:entries[i][0], node:entries[i][1]});
    if (j>i) out.push({kind:"same", from:entries[i+1][0], to:entries[j][0], base:entries[i][0], count:j-i, params:treeParams(entries[i][1])*(j-i), bytes:treeBytes(entries[i][1])*(j-i)});
    i = j+1;
  }
  return out;
}
