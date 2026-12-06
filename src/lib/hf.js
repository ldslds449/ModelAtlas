/* Hugging Face 讀取：config.json、safetensors header（只用 HTTP Range 讀開頭），以及模型搜尋 API */
const HF = "https://huggingface.co";
let token = "";
export function setToken(t){ token = (t||"").trim(); }
function hfHeaders(extra={}){ return token ? {...extra, Authorization:"Bearer "+token} : extra; }
export function fileUrl(id,path){ return `${HF}/${id}/resolve/main/${path}`; }
export async function hfFetch(id,path,init={}){
  let r;
  try { r = await fetch(fileUrl(id,path),{...init,headers:hfHeaders(init.headers||{})}); }
  catch(e){ const err=new Error("network"); err.network=true; throw err; }
  if (!r.ok && r.status!==206){ const err=new Error(String(r.status)); err.status=r.status; throw err; }
  return r;
}
export async function readHeader(id,file){
  const r1 = await hfFetch(id,file,{headers:{Range:"bytes=0-7"}});
  const b1 = await r1.arrayBuffer();
  if (b1.byteLength < 8) throw new Error("header 長度讀取失敗");
  const n = Number(new DataView(b1.slice(0,8)).getBigUint64(0,true));
  if (!(n>0 && n<200*1024*1024)) throw new Error("header 長度不合理");
  let text;
  if (b1.byteLength >= 8+n) text = new TextDecoder().decode(new Uint8Array(b1,8,n)); // 伺服器忽略 Range 時
  else { const r2 = await hfFetch(id,file,{headers:{Range:`bytes=8-${8+n-1}`}}); text = await r2.text(); }
  const j = JSON.parse(text);
  delete j.__metadata__;
  let bytes = 0;
  const tensors = Object.entries(j).map(([name,v])=>{ bytes = Math.max(bytes, v.data_offsets?.[1]||0); return {name,shape:v.shape,dtype:v.dtype}; });
  return {tensors,bytes:bytes+8+n};
}
export async function loadHeader(id){
  let files = ["model.safetensors"];
  try {
    const idx = await (await hfFetch(id,"model.safetensors.index.json")).json();
    files = [...new Set(Object.values(idx.weight_map||{}))];
  } catch(e){ if (e.network) throw e; }
  const parts = await Promise.all(files.map(f=>readHeader(id,f)));
  return {tensors:parts.flatMap(p=>p.tensors), bytes:parts.reduce((a,p)=>a+p.bytes,0), shards:files.length};
}
export function explain(e,what){
  if (e.network) return `連不到 huggingface.co，所以讀不到${what}。如果是在 Claude 的預覽頁面裡，外部連線會被擋；部署到自己的網站（例如 GitHub Pages）或直接用瀏覽器打開檔案就可以。也可以先用「內建範例」。`;
  if (e.status===401||e.status===403) return `${what}需要權限（HTTP ${e.status}）。這可能是 gated 或私人模型：先到 Hugging Face 模型頁同意授權，再在上方「Hugging Face token」填入 token，按「用 token 重新讀取」。`;
  if (e.status===404) return `找不到${what}（HTTP 404）。請確認模型名稱是「組織/模型」的格式，而且 repo 裡有這個檔案。`;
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
