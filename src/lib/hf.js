/* Hugging Face 讀取：config.json、safetensors / GGUF header（只用 HTTP Range 讀開頭），以及模型搜尋 API */
import { readGguf, ggufHeader } from "./gguf.js";
const HF = "https://huggingface.co";
let token = "";
export function setToken(t){ token = (t||"").trim(); }
function hfHeaders(extra={}){ return token ? {...extra, Authorization:"Bearer "+token} : extra; }
export function fileUrl(id,path,rev="main"){ return `${HF}/${id}/resolve/${rev}/${path}`; }
export const commitUrl = (id,rev) => `${HF}/${id}/tree/${rev}`;
export async function hfFetch(id,path,init={},rev="main"){
  let r;
  try { r = await fetch(fileUrl(id,path,rev),{...init,headers:hfHeaders(init.headers||{})}); }
  catch(e){ const err=new Error("network"); err.network=true; throw err; }
  if (!r.ok && r.status!==206){ const err=new Error(String(r.status)); err.status=r.status; throw err; }
  return r;
}
/**
 * repo 的資訊：目前 main 指向的 commit 和檔案清單（一次 API 呼叫）。
 * 之後的 config / header 都固定讀這個 commit，避免讀到一半 repo 被更新而前後不一致。
 */
export async function repoInfo(id){
  let r;
  try { r = await fetch(`${HF}/api/models/${id}`,{headers:hfHeaders()}); }
  catch(e){ const err=new Error("network"); err.network=true; throw err; }
  if (!r.ok){ const err=new Error(String(r.status)); err.status=r.status; throw err; }
  const j = await r.json();
  const bm = j.cardData?.base_model;
  return {sha:j.sha||null, files:(j.siblings||[]).map(s=>s.rfilename), lastModified:j.lastModified||null,
    baseModel:(Array.isArray(bm) ? bm[0] : bm) || null};
}

/**
 * repo 裡有哪些「權重版本」：含有 model.safetensors.index.json 或 model.safetensors 的資料夾
 * （"" 是根目錄）。同一個 repo 常把不同量化版本放在不同子資料夾。根目錄排第一。
 */
export function weightSets(files){
  if (!files) return null;
  const dirs = new Set();
  for (const f of files){ const m = f.match(/^(?:(.*)\/)?(?:model\.safetensors(?:\.index\.json)?|consolidated\.safetensors\.index\.json)$/); if (m) dirs.add(m[1] || ""); }
  return [...dirs].sort((a,b) => a === "" ? -1 : b === "" ? 1 : a.localeCompare(b));
}

/**
 * 使用者輸入的模型 → {id, path}。可以是 org/name、org/name/子資料夾或檔案，
 * 或 Hugging Face 網址（.../tree/main/子資料夾、.../blob/main/檔案.gguf、.../resolve/...）。
 * 網址裡的分支一律忽略（都讀 main 目前的 commit）。
 */
export function parseRef(raw){
  let s = (raw || "").trim().replace(/^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//, "").replace(/[?#].*$/, "").replace(/\/+$/, "");
  try { s = decodeURIComponent(s); } catch (_) {}
  const m = s.match(/^([^/]+\/[^/]+)\/(?:tree|blob|resolve)\/[^/]+(?:\/(.*))?$/);
  if (m) return { id: m[1], path: m[2] || "" };
  const p = s.split("/");
  return { id: p.slice(0, 2).join("/"), path: p.slice(2).join("/") };
}

/**
 * repo 裡的路徑 → 權重版本的 key（sets 是 [{key, files?, quant?}]，有 files 的是 GGUF）。
 * 依序：key 完全相同 > 這個 GGUF 檔所在的那組 > 資料夾底下的 safetensors 版本 > 資料夾底下的 GGUF（照 defaultGguf 挑）。
 * 指到其他檔案（例如 sub/config.json）就看它所在的資料夾。都沒有就回傳 null。
 */
export function weightForPath(sets, path, pickGguf){
  path = (path || "").replace(/^\/+|\/+$/g, "");
  if (!sets?.length) return null;
  const find = p => {
    if (sets.some(w => w.key === p)) return p;
    const hit = sets.find(w => w.files?.includes(p));
    if (hit) return hit.key;
    const under = sets.filter(w => !p || (w.key.startsWith(p + "/")));
    return under.find(w => !w.files)?.key ?? pickGguf(under.filter(w => w.files)) ?? null;
  };
  const r = find(path);
  if (r != null || !/\.[a-z0-9]+$/i.test(path)) return r;
  return find(path.includes("/") ? path.replace(/\/[^/]*$/, "") : "");
}

/**
 * 依檔案清單決定 dir 資料夾裡要讀哪些 safetensors（Transformers 的標準檔名）。
 * 沒有的話丟出 kind:"format" 的錯誤，說明 repo 裡有什麼（例如只有 GGUF）。
 */
export function pickWeights(files, dir=""){
  if (!files) return null;              // 不知道清單：照舊直接試
  const p = dir ? dir + "/" : "";
  if (files.includes(p + "model.safetensors.index.json")) return "index";
  if (files.includes(p + "model.safetensors")) return [p + "model.safetensors"];
  if (files.includes(p + "consolidated.safetensors.index.json")) return "consolidated";
  const gguf = files.filter(f=>f.endsWith(".gguf"));
  const st = files.filter(f=>f.endsWith(".safetensors"));
  const err = new Error("format");
  err.format = gguf.length ? {kind:"gguf", files:gguf} : st.length ? {kind:"other-st", files:st} : {kind:"none", files:[]};
  throw err;
}

export async function readHeader(id,file,rev="main"){
  const r1 = await hfFetch(id,file,{headers:{Range:"bytes=0-7"}},rev);
  const b1 = await r1.arrayBuffer();
  if (b1.byteLength < 8) throw new Error("header 長度讀取失敗");
  const n = Number(new DataView(b1.slice(0,8)).getBigUint64(0,true));
  if (!(n>0 && n<200*1024*1024)) throw new Error("header 長度不合理");
  let text;
  if (b1.byteLength >= 8+n) text = new TextDecoder().decode(new Uint8Array(b1,8,n)); // 伺服器忽略 Range 時
  else { const r2 = await hfFetch(id,file,{headers:{Range:`bytes=8-${8+n-1}`}},rev); text = await r2.text(); }
  const j = JSON.parse(text);
  delete j.__metadata__;
  let bytes = 0;
  const tensors = Object.entries(j).map(([name,v])=>{ bytes = Math.max(bytes, v.data_offsets?.[1]||0); return {name,shape:v.shape,dtype:v.dtype}; });
  return {tensors,bytes:bytes+8+n};
}
export async function loadHeader(id,rev="main",repoFiles=null,dir=""){
  const p = dir ? dir + "/" : "";
  const pick = pickWeights(repoFiles, dir);
  let files = Array.isArray(pick) ? pick : [p + "model.safetensors"];
  if (pick !== files) try {
    const basename = pick === "consolidated" ? "consolidated" : "model";
    const idx = await (await hfFetch(id,p + basename + ".safetensors.index.json",{},rev)).json();
    files = [...new Set(Object.values(idx.weight_map||{}))].map(f => p + f);   // index 裡的路徑相對於 index 所在的資料夾
  } catch(e){ if (e.network || pick) throw e; }
  const parts = await Promise.all(files.map(f=>readHeader(id,f,rev)));
  return {tensors:parts.flatMap(p=>p.tensors), bytes:parts.reduce((a,p)=>a+p.bytes,0), shards:files.length};
}
/**
 * 讀一組 GGUF（分片時每片都讀 header）：{tensors, bytes, shards, gguf:{version, meta, base}, quant}
 * metadata 用第一片的；tensors 依分片順序合併，bytes 是所有分片的實際檔案大小
 */
export async function loadGguf(id,files,rev="main"){
  const parts = await Promise.all(files.map(f => readGguf(async (s,e) => {
    const r = await hfFetch(id,f,{headers:{Range:`bytes=${s}-${e}`}},rev);
    const cr = r.headers.get("content-range");
    return {buf: await r.arrayBuffer(), total: cr ? Number(cr.split("/")[1]) || null : null, full: r.status===200};
  })));
  return ggufHeader(parts, files);
}
export function explain(e,what){
  if (e.format){
    const f = e.format, list = f.files.slice(0,4).join("、") + (f.files.length>4 ? ` 等 ${f.files.length} 個` : "");
    return f.kind==="gguf" ? `這個 repo 只有 GGUF 的附屬檔（${list}），沒有主模型權重`
      : f.kind==="other-st" ? `這個 repo 的 safetensors 不是 Transformers 的標準檔名（${list}），tensor 名稱可能不同，所以沒有讀`
      : `這個 repo 沒有 safetensors 權重檔`;
  }
  if (e.network) return `讀不到 ${what}：網路沒有連上，或瀏覽器擋住了對 huggingface.co 的連線。內建模型不用連網也能看。`;
  if (e.status===401||e.status===403) return `${what}需要 Hugging Face 授權（HTTP ${e.status}）。`;
  if (e.status===404) return `Hugging Face 上沒有 ${what}（HTTP 404）。確認名稱是「組織/模型」，大小寫也要一樣。`;
  return `讀取${what}失敗：${e.message}`;
}

/** 搜尋 Hugging Face 上的模型（依下載數排序）。連不到時丟出錯誤。 */
export async function searchModels(q, signal){
  const u = `${HF}/api/models?search=${encodeURIComponent(q)}&sort=downloads&direction=-1&limit=20`;
  const r = await fetch(u, {signal, headers:hfHeaders()});
  if (!r.ok) throw new Error(String(r.status));
  const j = await r.json();
  return j.map(m => ({id:m.id || m.modelId, downloads:m.downloads, pipeline:m.pipeline_tag || ""}));
}
