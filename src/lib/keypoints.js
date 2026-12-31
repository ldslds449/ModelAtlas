/*
 * 重點整理，分成「推論」和「訓練」兩個主題，每個主題再分子分類（見 keypointTopics.js）。
 * 架構檔的 keyPoints(s, ctx) 回傳 {infer: [...], train: [...]}（只回傳陣列時當成推論），每一點用 k(子分類, 文字)；
 * 這裡再加上所有架構共用的幾點（計算量、權重 / 訓練記憶體、視覺 token 數）。
 */
import { fmtP, fmtBytes } from "./format.js";
import { archOf, expectedTensors } from "./model.js";
import { moeStats, isExtraTensor } from "./summary.js";
import { quantInfo, splitQuantizable, SCHEMES } from "./quant.js";
import { prod } from "./format.js";
import { TOPICS, k } from "./keypointTopics.js";
export { TOPICS };

const kb = b => fmtBytes(b);
/** KV cache（bf16、每 token 的 bytes），由架構檔的 kv() 提供；encoder（BERT）沒有 */
export function kvInfo(s){ const A=archOf(s); return A.kv ? A.kv(s) : null; }

/** 每產生 1 個 token，這個權重平均會用幾次：循環模型的核心層跑好幾輪；架構檔可以用 runs(s, 名稱) 自己寫（Sage-NCP 的 predictor 每 4 個 token 才跑一次） */
function runsOf(A, s, name) {
  if (A.runs) return A.runs(s, name);
  const m = s.loop && !/visual|vision/.test(name) && /(?:^|\.)layers\.(\d+)\./.exec(name);
  return m && +m[1] >= s.loop.core_start && +m[1] < s.loop.core_end ? s.loop.num_passes : 1;
}

/**
 * 回傳 {infer: {sub, text}[], train: {sub, text}[]}
 * tensors：和摘要卡同一份權重清單（有實際 header 時用實際的），讓兩邊的參數量、啟用參數一致；沒給就用模板推算
 */
export function keyPoints(s, graph, cfg = null, tensors = null){
  const A = archOf(s), kv = kvInfo(s);
  const list = (tensors?.length ? tensors : expectedTensors(graph)).filter(t => !isExtraTensor(t.name, s));
  const total = list.reduce((a, t) => a + prod(t.shape), 0);
  const ms = s.moe ? moeStats(s, list) : null;
  const active = ms ? ms.active : total;
  const ctx = { kv, graph, total, active, moe: ms };
  const r = A.keyPoints ? A.keyPoints(s, ctx) : {};
  const P = Array.isArray(r) ? { infer: [...r], train: [] } : { infer: [...(r.infer || [])], train: [...(r.train || [])] };

  // 推論：計算量、權重記憶體
  const gflops = n => (2 * n / 1e9).toFixed(n > 5e9 ? 0 : n > 5e8 ? 1 : 2), gf = gflops(active);
  const computed = active + list.reduce((a, t) => a + (runsOf(A, s, t.name) - 1) * prod(t.shape) * (s.moe && /\.experts\./.test(t.name) ? s.moe.k / s.moe.E : 1), 0);
  if (s.joint) {
    const j = s.joint;
    P.infer.unshift(k("use", `不生成文字：LM Head 換成 Joint Schema Head（width ${j.width}，${j.routing_layers} 層 Evidence Routing + ${j.layers} 層 Field Decoder），一次 forward 替每一題的每個選項打分數，同一題的選項做 softmax 得到機率。`),
      k("cost", `每個輸入 token 約 2 × ${fmtP(active)} ≈ ${gf} GFLOPs，只算一次（prefill），沒有逐字 decode；head 只處理問題和選項，計算量很小。`));
    P.train.unshift(k("obj", "Joint Schema Head 輸出每題選項的 logit，訓練目標應是每題的 cross-entropy（model card 沒寫訓練細節）；先驗分數（選項詞和問題直接比對）和 head 的分數由可學習的 gate 混合。"));
  } else if (s.decision) {
    const d = s.decision;
    P.infer.unshift(k("use", `不生成文字：LM Head 換成 ${d.codes} 個答案代碼的 Code Readout，選項寫在 prompt 裡、各掛一個代碼，最後一個 token 讀出每個代碼的分數，只在這題用到的代碼之間做 softmax。`),
      k("cost", `每個輸入 token 約 2 × ${fmtP(computed)} ≈ ${gflops(computed)} GFLOPs${s.loop ? `（循環的層算 ${s.loop.num_passes} 輪）` : ""}，沒有逐字 decode；${d.many ? "文字只讀一次，後面可以接很多個問題，問題之間互相看不到。" : "只算一次（prefill），一次 forward 回答一題。"}`));
    if (d.locate) P.infer.push(k("use", `另外有兩組小 head：圖片用 ${d.locate[0].n} 個標記 token 讀出框的座標，影片用 ${d.locate[1].n} 個讀出開始和結束時間，各自附一個把握分數。`));
    if (d.bidirectional) P.infer.push(k("arch", `Full attention 層改成雙向（${d.many ? "文字看整段文字，問題看文字和自己這一題" : "每個位置都看整段 prompt"}），${s.lin ? "Gated DeltaNet" : "sliding window"} 層維持 causal。`));
    P.train.unshift(k("obj", "Readout 輸出答案代碼的 logit，訓練目標應是正確代碼的 cross-entropy（model card 沒寫訓練細節）。"));
  } else P.infer.unshift(k("cost", s.media ? `每一步去噪、每個 token 約 2 × ${fmtP(active)} ≈ ${gf} GFLOPs（只算啟用的 expert），另加所有 token 兩兩比對的 attention；總計算量再乘上 token 數和步數。`
    : s.family === "bert" ? `每個輸入 token 約 2 × ${fmtP(active)} ≈ ${gf} GFLOPs，另加 attention 兩兩比對的計算（和長度平方成正比）。`
    : s.canvas ? `一次 forward 同時處理 ${s.canvas} 個 token，每個約 2 × ${fmtP(active)} ≈ ${gf} GFLOPs；要重複好幾個去噪步驟才定案，每個輸出 token 的計算量是這個數字乘上步數。`
    : `每產生 1 個 token 約 2 × ${fmtP(computed)} ≈ ${gflops(computed)} GFLOPs${ms ? "（只算啟用的 expert）" : ""}${s.loop ? `，循環的層以跑滿 ${s.loop.num_passes} 輪計算` : ""}，另加 attention 對前文的計算（隨 context 變長）。`));
  const q = quantInfo(cfg), sp = splitQuantizable(list, q);
  const int4 = SCHEMES.find(x => x.id === "int4");
  P.infer.push(k("mem", q ? `權重以 ${q.label} 存放約 ${kb(sp.qBytes + sp.rest * 2)}（BF16 是 ${kb(total * 2)}）。`
    : `權重 BF16 約 ${kb(total * 2)}；量化成 INT4 約 ${kb(sp.q * int4.bpw / 8 + sp.rest * 2)}。${ms ? "MoE 的所有 expert 都要放在記憶體（或 offload），即使每個 token 只用幾個。" : ""}`));
  const v = s.vis;
  if (v){
    if (v.kind==="qwen") P.infer.push(k("vis", `視覺：${v.name}，${v.depth} 層、hidden ${v.D}；動態解析度，每 ${v.ms}×${v.ms} 個 ${v.p}px patch 合併成 1 個 token（一張 448×448 的圖 ≈ ${Math.round((448/v.p)**2/(v.ms*v.ms))} 個 token）。`));
    else if (v.kind === "custom") {   // 各家編碼器的 spec 欄位不同，只寫有的
      const D = v.D ?? v.H, m = Array.isArray(v.merge) ? v.merge[0] : v.merge, p = v.patch;
      P.infer.push(k("vis", `視覺：${v.name}${v.depth ? `，${v.depth} 層、hidden ${D}` : ""}${p && m > 1 ? `；每 ${m}×${m} 個 ${p}px patch 合併成 1 個 token` : ""}。`));
      if (v.videoPool > 1) P.infer.push(k("vis", `影片另外壓縮：每 ${v.videoPool}×${v.videoPool} 個 patch 先取平均再合併，同樣解析度的影片 token 數是沒有壓縮時的 1/${v.videoPool ** 2}；圖片不受影響。`));
    }
    else P.infer.push(k("vis", `視覺：${v.name}，${v.depth} 層、hidden ${v.D}；固定 ${v.S}×${v.S}，每張圖 ${v.proj==="gemma3"?v.mmTokens:v.N} 個 token。`));
  }
  const au = v?.audio ?? s.audio;
  if (au?.d_model) P.infer.push(k(v ? "vis" : "arch", au.pool ? `音訊：Whisper encoder ${au.encoder_layers} 層、hidden ${au.d_model}；卷積把時間減半，再每 ${au.pool} 個位置取平均，每秒 ${50 / au.pool} 個 token（1 分鐘的聲音 = ${3000 / au.pool} 個）。`
    : `音訊：Whisper 式 encoder ${au.encoder_layers} 層、hidden ${au.d_model}；3 層 stride 2 的卷積把時間縮成 1/8，每秒約 12.5 個 token（1 分鐘的聲音 ≈ 750 個）。`));
  if (s.tts) P.infer.push(k("use", `語音輸出：另有 ${s.tts.L} 層、hidden ${s.tts.H} 的小型 Llama，讀語言模型的文字和 hidden state，逐個產生聲音 token；只輸出文字時不用跑。`));

  // 訓練：記憶體估算
  P.train.push(k("mem", `全參數訓練（AdamW + BF16 混合精度）每個參數約 16 bytes（權重 2 + 梯度 2 + FP32 master 4 + Adam 兩個狀態 8）≈ ${kb(total * 16)}，還不含 activation。`));
  P.train.push(k("tune", `LoRA 只訓練小 adapter，凍結的權重 BF16 ${kb(total * 2)}；QLoRA 把凍結權重壓成 4-bit 約 ${kb(sp.q * 4.13 / 8 + sp.rest * 2)}。`));
  if (v) P.train.push(k("tune", "多模態微調常凍結視覺編碼器，只訓練 projector 和語言模型（或只訓練 projector 做對齊）。"));
  for (const t of TOPICS) P[t.id] = P[t.id].map(x => typeof x === "string" ? k("other", x) : x);
  return P;
}
