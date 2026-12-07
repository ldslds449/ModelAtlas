/*
 * 共用術語表：所有模型共用同一份解釋。
 *  - aliases：文字裡出現這些字時，會變成可以滑鼠移過去 / 點開的術語
 *  - applies(s)：目前的模型有沒有用到（決定總覽裡的「這個模型」標記和 params 要不要算）
 *  - params(s, ctx)：用目前模型的 config 算出的實際數值（ctx 提供 pOf、graph）
 *  - find / vision：「在圖上看」要找的節點 label
 *  - diagram：src/components/diagrams/ 裡的圖解；一個術語可以有多張，寫成陣列（依閱讀順序，最後一張放「合起來」的總覽）
 *  - 數學式：summary、what、formula、notes 和優缺點都可以用 LaTeX，$...$ 行內、$$...$$ 獨立一行（KaTeX，見 lib/math.js）。
 *    反斜線多的式子用 String.raw`...` 寫；formula 一行整個是 $...$ 時用大一點的 display 排版，後面隔兩個以上空白可以接說明。
 */
import { fmtP, fmtEps, fmtBytes } from "./format.js";
import { actName, ngramVocab, paramsOf } from "./model.js";
import { kvInfo } from "./keypoints.js";
import { kvAt } from "./kvcache.js";
import { TRADEOFFS } from "./tradeoffs.js";
import { INTRO } from "./glossaryIntro.js";

const kb = b => fmtBytes(b);
const isQ4 = s => s.family === "qwen4";
const isHybrid = s => isQ4(s) || s.family === "qwen-hybrid";
const gdnLayers = s => s.layerTypes.filter(t => t === "linear_attention").length;
const attnLayers = s => s.L - gdnLayers(s);

export const CATEGORIES = ["Attention 與序列混合", "位置編碼", "FFN 與 MoE", "Residual 與 Norm", "Embedding 與輸出", "多模態", "訓練與推論"];

export const TERMS = [
  /* ---------- Attention 與序列混合 ---------- */
  {
    id: "attention", name: "Self-Attention", abbr: "", cat: "Attention 與序列混合", diagram: ["attention", "attn-matrix"],
    aliases: ["Self-Attention", "self-attention", "雙向 attention"],
    summary: "每個 token 用 query 和所有（可見的）token 的 key 算相似度，softmax 後拿 value 加權平均。",
    what: "把輸入分別投影成 Q、K、V，每個 head 各自算 softmax(QKᵀ/√d)·V，再把所有 head 接起來投影回 hidden。Decoder 用 causal mask，每個 token 只能看自己和前面的 token；encoder（BERT）沒有 mask，可以看整句。計算量和序列長度平方成正比。",
    formula: [String.raw`$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}+M\right)V$`, String.raw`$\mathrm{MultiHead}(x)=W_o\,[\,\mathrm{head}_1;\dots;\mathrm{head}_h\,]$`],
    applies: s => s.family !== "qwen4" || attnLayers(s) > 0,
    find: /^Self-Attention$|^Gated Attention$|^Qwen Sparse Attention$/,
    params: s => [["heads", `${s.nh} × ${s.hd} 維`], ["mask", s.family === "bert" ? "無（雙向）" : "causal"]],
    notes: ["√d 的縮放讓內積的變異數不隨 head_dim 變大；Gemma 系列改用 query_pre_attn_scalar。"],
    related: ["gqa", "kvcache", "rope"],
  },
  {
    id: "global-attention", name: "Global Attention", cat: "Attention 與序列混合",
    aliases: ["Global Attention", "全域 Attention", "Full Attention"],
    summary: "每個 query 可以查看序列中所有符合 mask 的 token，沒有固定視窗限制。",
    what: "Global Attention 對所有允許的位置做注意力。自回歸模型仍使用 causal mask，因此每個 token 可以讀取自己和完整前文。雙向模型可以同時讀取前後文。標準 dense 實作的 prefill 計算量隨序列長度平方成長，自回歸推論的 KV cache 則隨長度線性成長。",
    applies: s => s.layerTypes?.some(t => t === "full_attention" || t === "no_rope" || t === "*") || !!s.slidingPattern,
    find: /Decoder Layer（global）|^Attention Layer$|^Attention Layer（full）/,
    params: s => [s.maxPos && ["最大上下文", s.maxPos]],
    related: ["attention", "sliding", "kvcache"],
  },
  {
    id: "gqa", name: "Grouped-Query Attention", abbr: "GQA", cat: "Attention 與序列混合", diagram: ["gqa", "gqa-cache"],
    aliases: ["Grouped-Query Attention", "GQA", "MQA", "MHA", "Multi-Head Attention", "Multi-Query Attention"],
    summary: "多個 query head 共用同一組 key / value head，KV cache 按比例變小。",
    what: "MHA 每個 query head 都有自己的 K、V；GQA 把 query head 分組，每組共用一個 KV head（實作上用 repeat_kv 複製）。KV cache 和讀取的記憶體頻寬按 nkv / nh 縮小，品質接近 MHA。nkv = nh 就是 MHA，nkv = 1 是 MQA。",
    formula: ["每個 KV head 給 nh / nkv 個 Q head 用（repeat_kv）", String.raw`$\text{KV / token}=2\times L\times n_{kv}\times d_{head}\times 2\ \text{bytes}$    bf16`],
    applies: s => s.family !== "qwen4" || attnLayers(s) > 0,
    find: /^Self-Attention$|^Gated Attention$|^Qwen Sparse Attention$/,
    params: s => { const kv = kvInfo(s); return [["類型", s.nkv === s.nh ? "MHA" : s.nkv === 1 ? "MQA" : "GQA"], ["Q heads", s.nh], ["KV heads", s.nkv],
      ["每組", `${s.nh / s.nkv} 個 Q 共用 1 組 KV`], ["head_dim", s.hd], kv && ["KV cache / token", kb(kv.perTok)], kv && ["32K context", kb(kvAt(kv, 32768))]]; },
    notes: [],
    related: ["kvcache", "attention", "mla"],
  },
  {
    id: "mla", name: "Multi-head Latent Attention", abbr: "MLA", cat: "Attention 與序列混合", diagram: "mla",
    aliases: ["Multi-head Latent Attention", "MLA"],
    summary: "把 K、V 先壓成一個很小的共用 latent 向量存進 KV cache，用的時候再展開回每個 head；cache 比 GQA 還小，但每個 head 仍有自己的 K、V。",
    what: String.raw`DeepSeek-V2 提出、V3 / R1 / Kimi K2 等沿用。每個 token 的 hidden 先經過 $W^{DKV}$ 壓成 kv_lora_rank 維（例如 512）的 latent $c^{KV}$，KV cache 只存這個 latent，加上一小段共用的 RoPE key（qk_rope_head_dim，例如 64）。計算 attention 時再用 $W^{UK}$、$W^{UV}$ 把 latent 展開成每個 head 的 K、V。因為 $W^{UK}$ 可以併進 Q 的投影、$W^{UV}$ 可以併進輸出投影（矩陣吸收），推論時其實不用真的展開，直接在 latent 空間算。RoPE 和這種吸收不相容（旋轉矩陣會夾在中間），所以把 head 維度拆成兩段：不旋轉的 nope 部分走 latent，另外一小段 rope 部分單獨算、所有 head 共用。Query 通常也做低秩壓縮（q_lora_rank），主要是為了省訓練時的 activation 記憶體。`,
    formula: [String.raw`$c^{KV}=W^{DKV}h$    kv_lora_rank 維，存進 cache`, String.raw`$k_i=\big[\,W^{UK}_i c^{KV}\,;\ \mathrm{RoPE}(W^{KR}h)\,\big],\quad v_i=W^{UV}_i c^{KV}$`, String.raw`$\text{KV / token / 層}=(d_c+d_{rope})\times 2\ \text{bytes}$    $d_c$ = kv_lora_rank，$d_{rope}$ = qk_rope_head_dim`,
      String.raw`$\text{MHA}=n_h\,(d_k+d_v)\times 2\ \text{bytes}$    DeepSeek-V3 每層：576 vs 128 × (192 + 128) = 40,960 個數字，約 1/71`],
    applies: s => !!s.mla, find: /^Multi-head Latent Attention$/,
    params: s => { const m = s.mla, L = s.L, per = (m.kvRank + m.rotary) * 2 * L, mha = s.nh * (m.nope + m.rotary + m.value) * 2 * L;
      return [["kv_lora_rank", m.kvRank], m.qRank && ["q_lora_rank", m.qRank], ["head 維度", `nope ${m.nope} + rope ${m.rotary}，V ${m.value}`],
        ["KV cache / token", kb(per)], ["換成 MHA 會是", `${kb(mha)}（約 ${Math.round(mha / per)} 倍）`], ["32K context", kb(per * 32768)]].filter(Boolean); },
    notes: ["和 GQA 的差別：GQA 讓多個 head 直接共用同一組 K、V（表達能力變少）；MLA 存的是共用的壓縮向量，展開後每個 head 的 K、V 仍然不同。"],
    related: ["gqa", "kvcache", "rope"],
  },
  {
    id: "kvcache", name: "KV cache", abbr: "", cat: "Attention 與序列混合", diagram: ["kvcache", "kv-growth"],
    aliases: ["KV cache"],
    summary: "生成時把每個 token 的 K、V 存起來，下一個 token 只要算自己的 Q、K、V。",
    what: "自回歸生成時，前面 token 的 key 和 value 不會再變，所以存起來重複使用，每一步只要算新 token。代價是記憶體隨序列長度線性成長，長 context 時常常比權重還大，也是 decode 速度的瓶頸（每一步都要讀完整個 cache）。GQA、sliding window、linear attention、稀疏 attention 都是在減少這塊。",
    formula: [String.raw`$\text{每 token}=2\times L_{attn}\times n_{kv}\times d_{head}\times\text{bytes}$    2 是 K 和 V`],
    applies: s => s.family === "decoder" || isHybrid(s) || s.family === "gpt2",
    params: s => { const kv = kvInfo(s); if (!kv) return []; const sw = kv.cache.some(g => g.window); return [["每 token（bf16）", kb(kv.perTok) + (sw ? "（sliding window 層存滿之前）" : "")],
      ["32K context", kb(kvAt(kv, 32768))], ["128K context", kb(kvAt(kv, 131072))],
      kv.stateTotal > 0 && ["GDN 固定狀態", kb(kv.stateTotal)]]; },
    notes: [],
    related: ["gqa", "gdn", "sliding"],
  },
  {
    id: "sliding", name: "Sliding window attention", abbr: "SWA", cat: "Attention 與序列混合", diagram: ["mask", "receptive", "kv-growth"],
    aliases: ["Sliding window attention", "sliding window", "SWA"],
    summary: "每個 token 只看前面固定數量的 token，KV cache 有上限。",
    what: "attention mask 除了 causal 以外，再限制距離：超過 window 的 token 看不到。KV cache 只需要保留最近 window 個 token，遠處資訊靠一層層往上傳遞。常和Global Attention 層交錯使用（Gemma 2 每兩層交替、Gemma 3 每 6 層 1 層全域）。",
    formula: [String.raw`$M_{ij}=0\ \text{ if }\ j\le i\ \text{and}\ i-j<w,\ \text{else } -\infty$`],
    applies: s => !!s.sliding, find: /^Self-Attention$/,
    params: s => [["window", s.sliding], s.slidingPattern && ["全域層", `每 ${s.slidingPattern} 層 1 層`]],
    notes: [],
    related: ["kvcache", "attention", "global-attention"],
  },
  {
    id: "softcap", name: "Logit soft-capping", abbr: "", cat: "Attention 與序列混合", diagram: "softcap",
    aliases: ["soft-cap", "Logit soft-capping"],
    summary: "用 tanh 把 logit 平滑地壓在 ±cap 以內。",
    what: "logit 太大時 softmax 會變得很尖、梯度很不穩定。soft-cap 在小值時幾乎不變，大值時平滑地飽和在 ±cap。Gemma 2 同時用在 attention logit 和最後的輸出 logit。",
    formula: [String.raw`$x\leftarrow c\cdot\tanh(x/c)$`],
    applies: s => !!(s.attnSoftcap || s.finalSoftcap), find: /soft-cap/,
    params: s => [s.attnSoftcap && ["attention", s.attnSoftcap], s.finalSoftcap && ["輸出 logits", s.finalSoftcap]],
    notes: [],
  },
  {
    id: "gated-attn", name: "Attention output gate", abbr: "Gated Attention", cat: "Attention 與序列混合", diagram: "gated-attn",
    aliases: ["Gated Attention", "output gate"],
    summary: "attention 輸出在進 o_proj 前，先乘上一個由輸入決定的 sigmoid gate。",
    what: "gate 來自 q_proj 多出來的一半輸出，所以 q_proj 的寬度是 2 × heads × head_dim。head 在不需要時可以輸出接近 0，減少 attention sink（大量注意力集中在第一個 token）和激活值爆大的問題。",
    formula: [String.raw`$[\,q,\ g\,]=\mathrm{split}(W_q x)$`, String.raw`$o=W_o\big[\,\sigma(g)\odot\mathrm{Attention}(q,k,v)\,\big]$`],
    applies: isHybrid, find: /^Qwen Sparse Attention$|^Gated Attention$/,
    params: s => [["q_proj", `${s.H} → ${2 * s.nh * s.hd}`], ["gate 維度", s.nh * s.hd]],
    notes: ["從 Qwen3-Next 開始使用；Gated DeltaNet 的輸出也有 gate，3-Next／3.5 使用 SiLU，Qwen4 使用 sigmoid。"],
    related: ["qsa", "gdn"],
  },
  {
    id: "gdn", name: "Gated DeltaNet", abbr: "GDN", cat: "Attention 與序列混合", diagram: ["gdn-memory", "gdn-rw", "gdn-delta", "gdn-gate", "delta"],
    aliases: ["Gated DeltaNet", "GDN", "delta rule", "linear attention"],
    summary: "linear attention：每個 head 維護一個固定大小的狀態矩陣，用 delta rule 更新，不需要 KV cache。",
    what: "每來一個 token：先把舊記憶整體衰減（gate α），再用 key 從狀態 S 讀出「目前記得的值」，只把新值和它的差寫回去（delta rule，寫入強度 β）。重複的 key 會更新舊的關聯，而不是一直疊加。decode 時記憶體固定、和序列長度無關；代價是固定大小的記憶很難精確地找回某個很久以前的 token，所以通常和少數 full attention 層混用。",
    formula: ["q, k, v = SiLU(ShortConv(W x))；q, k 再做 L2Norm", String.raw`$\beta=\sigma(W_\beta x)$    寫入強度`, String.raw`$\alpha=\exp\!\big(-e^{A}\cdot\mathrm{softplus}(W_\alpha x+b)\big)$    衰減`,
      String.raw`$\tilde S=\alpha\,S_{t-1}$`, String.raw`$e=v-\tilde S^\top k$    只寫誤差`, String.raw`$S_t=\tilde S+\beta\,k\,e^\top$`, String.raw`$y=S_t^\top q$`, String.raw`$o=W_o\big[\,\sigma(W_z x)\odot\mathrm{RMSNorm}(y)\,\big]$`],
    applies: isHybrid, find: /^Gated DeltaNet$/,
    params: (s, c) => { const l = s.lin, Lg = gdnLayers(s); return [["層數", `${Lg} / ${s.L}`], ["K heads", `${l.nk} × ${l.dk}`],
      ["V heads", `${l.nv} × ${l.dv}${l.nv > l.nk ? `（每個 K head 給 ${l.nv / l.nk} 個 V head 用）` : ""}`], ["short conv", `kernel ${l.conv}，depthwise`],
      ["output gate", actName(s.outGate)], ["每層參數", fmtP(c.pOf(/^Gated DeltaNet$/))],
      ["每層狀態", `${l.nv} × ${l.dk} × ${l.dv} = ${(l.nv * l.dk * l.dv).toLocaleString()} 個數`], ["全部狀態（bf16）", kb(Lg * l.nv * l.dk * l.dv * 2) + "，和序列長度無關"]]; },
    notes: ["Qwen3-Next／3.5 的 GDN output gate 用 SiLU；Qwen4 改成 sigmoid。",
      "Qwen3.8 技術報告的 25B-A3B 消融（每 4 層 1 層 full attention）：平均分數 full attention 49.87、sliding window hybrid 51.15、GDN hybrid 53.81。",
      "保留 full attention 層是因為固定大小的記憶很難精確地找回某個 token；attention 層保留 RoPE，拿掉後（NoPE）post-training 之後比較容易停不下來。",
      "訓練用 FlashQLA kernel，比 FLA 的 Triton 版本 forward 快 2–3×、backward 快約 2×。"],
    related: ["kvcache", "qsa", "gated-attn"],
  },
  {
    id: "qsa", name: "Qwen Sparse Attention", abbr: "QSA", cat: "Attention 與序列混合", diagram: "qsa",
    aliases: ["Qwen Sparse Attention", "QSA", "indexer"],
    summary: "先用小 indexer 替壓縮過的 key block 打分，每個 query 只對選中的 token 做 attention。",
    what: "indexer 把 key 每 r 個 token 平均成一個 block，替每個 query 對所有「已完整」的 block 打分，選出分數最高的 ⌈K / r⌉ 個 block（約 K 個 token），再加上最後一個未滿的 block。core attention 只對這些 token 做 softmax，所以長 context 時 attention 成本接近固定。",
    formula: ["q̂ₕ = RMSNorm(W_Q x)       H 個 query head", "k  = W_K x               1 個共用的 key head（MQA）", "k̂_b = RMSNorm(AvgPool(k[p_b … p_b+r−1]))   先壓縮再加位置",
      "q 用 token 位置做 partial RoPE，k̄ 用 block 起點位置", String.raw`$I_{ib}=\sum_h \mathrm{ReLU}\big(\langle q_h,\bar k_b\rangle\big)$    只對已完整的 block`, String.raw`$B_i=\mathrm{TopK}(I_i)$    展開成 token，加上尾端 token`, "core attention 只看這些 token，輸出再乘 σ(gate)"],
    applies: s => isQ4(s) && !!s.qsa, find: /^Qwen Sparse Attention$/,
    params: (s, c) => { const q = s.qsa; return [["層數", `${attnLayers(s)} / ${s.L}`], ["indexer heads", `${q.nh} Q / ${q.kvh} K × ${q.hd} 維`], ["壓縮比 r", q.ratio],
      ["token 預算 K", q.budget], ["block 預算", `⌈K / r⌉ = ${q.budget / q.ratio}`], ["indexer key cache", `每 token ${kb(q.kvh * q.hd * 2 / q.ratio)} / 層`],
      ["core attention", `${s.nh} Q / ${s.nkv} KV × ${s.hd} 維`], ["每層參數", fmtP(c.pOf(/^Qwen Sparse Attention$/))]]; },
    notes: ["和 DeepSeek 的 DSA 類似，但 indexer 先壓縮 key：indexer 成本從 O(n²) 降到 O(n²/r)。",
      "技術報告在 kernel 層級量到：1M context 時 prefill 快 7.6×、decode 快 4.9×；64K 以上開始有加速。",
      "訓練分兩段：先 dense distillation，只訓練 indexer 1,000 步（約 2B tokens）去模仿 full attention 的分布；再 sparse training 8,000 步（約 200B tokens）。最後 loss 和 full attention 只差 10⁻⁴ 量級。",
      "indexer 只要 4 個 query head 就夠準。MTP 多步預測時重用同一組 top-k。"],
    related: ["attention", "gated-attn", "mtp"],
  },
  {
    id: "qknorm", name: "QK-Norm", abbr: "", cat: "Attention 與序列混合", diagram: "qknorm",
    aliases: ["QK-Norm"],
    summary: "Q 和 K 在算內積前各自做 RMSNorm，限制 attention logit 的大小。",
    what: "對每個 head 的 q、k 向量（head_dim 維）做 RMSNorm，再做 RoPE。內積的大小因此有上限，大模型訓練時比較不會出現 logit 爆大、loss spike。",
    formula: [String.raw`$q\leftarrow\mathrm{RMSNorm}(q),\ \ k\leftarrow\mathrm{RMSNorm}(k)$    之後再做 RoPE`],
    applies: s => !!s.qkNorm || isQ4(s), find: /q_norm/,
    params: s => [["norm 維度", s.hd]],
    notes: [],
    related: ["rmsnorm"],
  },

  /* ---------- 位置編碼 ---------- */
  {
    id: "rope", name: "RoPE", abbr: "", cat: "位置編碼", diagram: "rope",
    aliases: ["RoPE", "旋轉位置編碼"],
    summary: "把 Q、K 每兩維當成平面，依 token 位置旋轉一個角度；內積只和相對距離有關。",
    what: "第 i 組維度的旋轉頻率是 θᵢ = base^(−2i/d)：前面的維度轉得快（看近距離），後面的轉得慢（看遠距離）。兩個 token 的 q·k 只取決於位置差。延長 context 的方法（linear、NTK、YaRN、llama3）多半是在調整這些頻率。",
    formula: [String.raw`$\theta_i=\text{base}^{-2i/d}$`, String.raw`$\begin{pmatrix}x'_{2i}\\x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos m\theta_i&-\sin m\theta_i\\\sin m\theta_i&\cos m\theta_i\end{pmatrix}\begin{pmatrix}x_{2i}\\x_{2i+1}\end{pmatrix}$    m = 位置`],
    applies: s => s.family === "decoder" || isHybrid(s), find: /^RoPE/,
    params: s => [["base θ", s.ropeTheta], s.ropeType && ["延長方式", s.ropeType], ["最長位置", s.maxPos], isQ4(s) && ["旋轉維度", `${s.rotaryDim} / ${s.hd}`]],
    notes: ["llama3 scaling：高頻維度不動、低頻維度拉長，中間平滑過渡，用來從 8K 延長到 128K。", "θ 越大，低頻維度轉得越慢，越適合長 context。"],
    related: ["partial-rope", "mrope"],
  },
  {
    id: "partial-rope", name: "Partial RoPE", abbr: "", cat: "位置編碼", diagram: "partial-rope",
    aliases: ["Partial RoPE", "partial RoPE"],
    summary: "只對每個 head 的前一部分維度做 RoPE，其餘維度不帶位置資訊。",
    what: "沒有旋轉的維度可以純粹比對內容（不受距離影響），也讓模型在超出訓練長度時比較穩。Qwen3-Next 之後的模型只旋轉 head_dim 的 1/4。",
    formula: [String.raw`$x_{[:r]}\leftarrow x\cos(m\theta)+\mathrm{rotate\_half}(x)\sin(m\theta)$`, String.raw`$x_{[r:]}$ 不變`],
    applies: s => isHybrid(s) && s.rotaryDim < s.hd, find: /^RoPE/,
    params: s => [["θ", s.ropeTheta], ["旋轉維度 r", `${s.rotaryDim} / ${s.hd}`]],
    notes: ["QSA 的 indexer 也只旋轉一部分維度，和 core attention 一致。"],
    related: ["rope"],
  },
  {
    id: "mrope", name: "M-RoPE", abbr: "", cat: "位置編碼", diagram: "mrope",
    aliases: ["多模態 RoPE", "M-RoPE"],
    summary: "把 head 維度分成時間、高、寬三段，各自用對應的位置旋轉。",
    what: "文字 token 三個位置相同，退化成一般 RoPE；影像 token 用它在圖上的 (t, h, w) 座標，所以模型知道兩個 patch 在圖上的相對位置，而不只是在序列裡的距離。",
    formula: ["維度分配（每段是頻率數）：時間 / 高 / 寬", "Qwen2.5-VL 三段依序排列；Qwen3-VL 三段交錯排列"],
    applies: s => !!s.mrope, find: /^RoPE/,
    params: s => [["θ", s.ropeTheta], ["時間 / 高 / 寬", s.mrope.section.join(" / ")], ["排列", s.mrope.interleaved ? "交錯" : "依序"]],
    notes: [],
    related: ["rope", "vit"],
  },
  {
    id: "abspos", name: "Learned position embedding", abbr: "", cat: "位置編碼", diagram: "abspos",
    aliases: ["絕對位置", "學習式絕對位置", "Learned position embedding", "learned absolute"],
    summary: "每個位置有一個可學習的向量，直接加到 token embedding 上。",
    what: "GPT-2、BERT 的作法。簡單，但超過訓練時的最長位置就沒有對應的向量，不能延長 context。",
    formula: [String.raw`$h_0=\mathrm{TokEmb}(x)+\mathrm{PosEmb}(\text{位置})$    BERT 再加 TypeEmb`],
    applies: s => s.family === "gpt2" || s.family === "bert", find: /^Position Embedding$/,
    params: s => [["最長位置", s.maxPos], ["參數", fmtP(s.maxPos * s.H)]],
    notes: [],
  },

  /* ---------- FFN 與 MoE ---------- */
  {
    id: "glu", name: "SwiGLU / GeGLU", abbr: "gated FFN", cat: "FFN 與 MoE", diagram: "glu",
    aliases: ["SwiGLU", "GeGLU", "gated FFN"],
    summary: "FFN 有兩個並排的投影，一個過激活函數當 gate，一個當值，逐元素相乘。",
    what: "傳統 FFN 是 W₂·act(W₁x)。GLU 類的 FFN 多一個矩陣：act(W_gate x) ⊙ W_up x，再用 W_down 投影回 hidden。激活函數用 SiLU 叫 SwiGLU，用 GELU 叫 GeGLU。同樣參數量下效果較好，所以 intermediate 通常取約 8/3 × hidden 而不是 4 ×。",
    formula: [String.raw`$\mathrm{FFN}(x)=W_{down}\big(\,\mathrm{act}(W_{gate}x)\odot W_{up}x\,\big)$`],
    applies: s => s.family === "decoder" || isHybrid(s), find: /^MLP$|^Expert$|^Shared Expert/,
    params: s => s.moe ? [["激活", actName(s.act)], ["expert", `${s.H} → ${s.moe.I} → ${s.H}`]]
      : [["激活", actName(s.act)], ["hidden → intermediate", `${s.H} → ${s.I}`], ["倍數", (s.I / s.H).toFixed(2)], ["每層參數", fmtP(3 * s.H * s.I)]],
    notes: [],
    related: ["moe"],
  },
  {
    id: "moe", name: "Mixture of Experts", abbr: "MoE", cat: "FFN 與 MoE", diagram: ["moe", "moe-balance"],
    aliases: ["Mixture of Experts", "MoE", "expert", "shared expert", "router", "top-k routing"],
    summary: "FFN 換成很多個小 FFN（expert），router 替每個 token 只挑幾個來跑。",
    what: "許多 MoE 讓 router 替每個 token 打分，用 top-k routing 選出分數最高的 k 個 expert，再依 router 權重加總這些 expert 的輸出。Shared expert 是每個 token 都會執行的共用 FFN，輸出也會加進結果。「A3B」這類名稱指每個 token 實際啟用的參數量。載入整個模型時，還要為所有 expert 的權重保留空間。",
    formula: [String.raw`$p=\mathrm{softmax}(W_{router}x)$`, String.raw`$\{e_1,\dots,e_k\}=\mathrm{TopK}(p)$    權重重新歸一`, String.raw`$y=\sum_j p_{e_j}\,\mathrm{Expert}_{e_j}(x)\;\big(+\,\sigma(W_g x)\,\mathrm{Shared}(x)\big)$`],
    applies: s => !!s.moe, find: /^MoE$/,
    params: (s, c) => { const m = s.moe; const ex = isQ4(s) || (s.family === "qwen-hybrid" && !s.fusedGdn) ? c.pOf(/^Experts$/) * s.L : c.pOf(/^Expert$/) * m.E * s.L;
      return [["expert 數", m.E], ["每 token", `${m.k} 個`], ["expert 大小", `${s.H} → ${m.I} → ${s.H}`], m.sharedI && ["shared expert", `${s.H} → ${m.sharedI} → ${s.H}`],
        ["全部 expert", fmtP(ex)], ["每 token 用到的 expert", fmtP(ex * m.k / m.E)]]; },
    notes: ["Mixtral 用 8 選 2；Qwen3 / Qwen4 系列用上百個小 expert 選 8～10 個，讓組合更細。"],
    related: ["glu"],
  },

  /* ---------- Residual 與 Norm ---------- */
  {
    id: "residual", name: "Residual connection", abbr: "", cat: "Residual 與 Norm", diagram: ["residual-stream", "prepost"],
    aliases: ["residual stream", "Residual", "residual"],
    summary: "每個 sub-block 的輸出加回輸入，形成一條貫穿所有層的「residual stream」。",
    what: "h ← h + Block(h)。梯度可以直接沿著加法回傳，深層網路才訓練得動。可以把 residual stream 想成各層共用的工作記憶：每層讀出一部分、算完再寫回去。",
    formula: [String.raw`$h\leftarrow h+\mathrm{Block}(\mathrm{Norm}(h))$`],
    applies: () => true,
    params: s => [["寬度", s.H], isQ4(s) && ["stream 數", s.hc]],
    notes: [],
    related: ["prepost", "gr"],
  },
  {
    id: "prepost", name: "Pre-LN / Post-LN", abbr: "", cat: "Residual 與 Norm", diagram: "prepost",
    aliases: ["Norm 位置", "Pre-LN", "Post-LN", "pre-norm", "post-LN", "Sandwich norm", "sandwich norm", "sandwich"],
    summary: "Norm 放在 sub-block 前面（Pre-LN）還是加完 residual 之後（Post-LN）。",
    what: "Post-LN（原始 Transformer、BERT）：h = Norm(h + Block(h))，residual 路徑上有 norm，深層時比較難訓練、需要 warmup。Pre-LN（GPT-2 之後的大多數模型）：h = h + Block(Norm(h))，residual 路徑乾淨，最後再補一個 final norm。Sandwich norm（Gemma 2/3）在 Block 輸出加回去之前再做一次 norm。",
    formula: [String.raw`$\text{Post-LN: }h=\mathrm{Norm}\big(h+\mathrm{Block}(h)\big)$`, String.raw`$\text{Pre-LN: }h=h+\mathrm{Block}(\mathrm{Norm}(h))$`, String.raw`$\text{Sandwich: }h=h+\mathrm{Norm}_{post}\big(\mathrm{Block}(\mathrm{Norm}_{pre}(h))\big)$`],
    applies: () => true, find: /^LayerNorm|post-attn|RMSNorm/,
    params: s => [["這個模型", s.family === "bert" ? "Post-LN" : isQ4(s) ? "GR（取代 pre-norm）" : s.sandwich ? "Sandwich" : "Pre-LN"]],
    notes: [],
    related: ["residual", "rmsnorm"],
  },
  {
    id: "rmsnorm", name: "RMSNorm", abbr: "", cat: "Residual 與 Norm", diagram: "rmsnorm",
    aliases: ["RMSNorm", "LayerNorm", "zero-centered", "Zero-centered RMSNorm"],
    summary: "只除以均方根、不減平均的 normalization；比 LayerNorm 省一點計算。",
    what: "LayerNorm 會減平均、除標準差，再乘 γ 加 β。RMSNorm 只除以均方根再乘 γ，效果相近但更簡單，是現在 decoder 的主流。Gemma 和 Qwen4 用 zero-centered 的寫法：增益寫成 (1 + w)、w 從 0 開始，搭配 weight decay 時增益會被拉回 1 附近。",
    formula: [String.raw`$\mathrm{LayerNorm}(x)=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}\,\gamma+\beta$`, String.raw`$\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\mathrm{mean}(x^2)+\epsilon}}\,\gamma$`, String.raw`$\gamma=1+w$    zero-centered`],
    applies: () => true, find: /RMSNorm|LayerNorm/,
    params: s => [["類型", s.norm === "layer" ? "LayerNorm" : (s.gemma || s.zeroCentered || isQ4(s)) ? "RMSNorm（× (1 + w)）" : "RMSNorm"], ["ε", fmtEps(s.eps)]],
    notes: [],
    related: ["prepost", "qknorm"],
  },
  {
    id: "gr", name: "Gated Residual", abbr: "GR", cat: "Residual 與 Norm", diagram: "gr",
    aliases: ["Gated Residual", "GR Mixer", "GR", "Hyper-Connections", "mHC"],
    summary: "把 residual stream 加寬成 n 條，用逐元素 gate「讀」、用資料決定的倍率「寫」，取代 pre-norm。",
    what: "每個 sub-block（token mixer 和 FFN 各一個）用 GR 讀：每條 stream 各自 RMSNorm，再由所有 stream 一起預測逐元素的 sigmoid gate，把 gate 後的 stream 平均成 block 的輸入。寫的時候每條 stream 用一個由資料決定的倍率加上 block 輸出。GR 本身就做了 normalize，所以不需要 pre-norm；最後一層之後用只讀不寫的 GR（mixer）合併成一條，沒有 final norm。",
    formula: [String.raw`$\hat R_i=\mathrm{RMSNorm}(R_i)\,\gamma_i$    每條 stream 各自 normalize`, String.raw`$G=\sigma\big(W_u\,\mathrm{SiLU}(W_d\,\mathrm{vec}(\hat R)/n)\big)$    逐元素 gate`,
      String.raw`$x=\mathrm{mean}_i\,(G_i\odot\hat R_i)$    block 的輸入`, String.raw`$y=\mathrm{Block}(x)$`, String.raw`$s=2\,\sigma\big(W_w\,\mathrm{vec}(\hat R)/n\big)$    每條 stream 一個倍率`, String.raw`$R_i\leftarrow R_i+s_i\,y$`],
    applies: isQ4, find: /^GR Read$/,
    params: s => { const n = s.hc, d = s.H, r = s.hcRank, per = n * d + r * n * d + n * d * r + n * n * d;
      return [["stream 數 n", n], ["低秩 rank r", `${r}（技術報告：r = d/8）`], ["W_d", `${r} × ${n * d}`], ["W_u", `${n * d} × ${r}`], ["W_w", `${n} × ${n * d}`],
        ["每個 GR", fmtP(per)], ["數量", `每層 2 個 + 最後的 mixer = ${2 * s.L + 1} 個`], ["全部 GR", fmtP(per * 2 * s.L)]]; },
    notes: ["和 Hyper-Connections / mHC 同一家族，差別是把表達力放在「讀」（逐元素 gate），並拿掉 stream 之間的混合矩陣 H_res：效果不變，但每個 block 少讀一次整個 residual state。",
      "技術報告的 25B-A3B 消融：平均分數 pre-norm 50.91 → mHC (dynamic) 54.47 → GR 54.66。GR 裡的 gate 也是訓練穩定性的主要來源。",
      "分析：4 條 stream 裡固定有 1 條專門把很前面的輸出（例如第 0 層 GDN）帶到 10 層以後的 attention 層，其他 3 條只連附近幾層。"],
    related: ["residual", "prepost"],
  },

  /* ---------- Embedding 與輸出 ---------- */
  {
    id: "embedding", name: "Token Embedding", abbr: "", cat: "Embedding 與輸出", diagram: "embedding",
    aliases: ["詞嵌入", "Token Embedding", "token embedding", "embed_tokens"],
    summary: "用 token id 到一張 vocab × hidden 的表裡查出向量，是模型的第一步。",
    what: "Tokenizer 把文字切成 token id（整數），embedding 表的第 id 列就是那個 token 的向量。查表不做乘法，所以計算量幾乎是零，但參數量是 vocab × hidden，小模型裡常常佔很大比例。Gemma 會再乘上 √hidden，讓 embedding 的大小和後面的 hidden state 相近。",
    formula: [String.raw`$h_0=W_{emb}[\text{input\_ids}]$    $W_{emb}$：vocab × hidden`],
    applies: () => true, find: /^Token Embedding|^Word Embedding|^Embedding/,
    params: s => [["表的大小", `${s.V} × ${s.H}`], ["參數", fmtP(s.V * s.H)], s.gemma && ["縮放", `× √${s.H}`]].filter(Boolean),
    notes: ["量化時 embedding 通常不量化：它只是查表，量化省不了計算，也容易傷到品質。"],
    related: ["lmhead", "tied"],
  },
  {
    id: "lmhead", name: "LM Head", abbr: "", cat: "Embedding 與輸出", diagram: "lmhead",
    aliases: ["輸出層", "LM Head", "LM head", "lm_head"],
    summary: "最後一個 Linear：把 hidden state 投影成整個詞表的分數（logits），softmax 後就是下一個 token 的機率。",
    what: "Decoder 最後一層的輸出先經過 final norm，再乘上 hidden × vocab 的矩陣，得到每個 token 在詞表上的 logits。訓練時每個位置都算 cross-entropy；推論時通常只需要最後一個位置。vocab 很大（Qwen 約 15 萬）時，這一步的輸出張量 B × T × V 很佔記憶體，所以訓練框架常把它切塊計算。",
    formula: [String.raw`$\text{logits}=\mathrm{Norm}(h_L)\,W_{head}^\top$    $W_{head}$：vocab × hidden`, String.raw`$p(\text{next token})=\mathrm{softmax}(\text{logits})$`],
    applies: s => s.family !== "bert", find: /^LM Head/,
    params: s => [["形狀", `${s.H} → ${s.V}`], ["參數", s.tie ? "0（與 embedding 共用）" : fmtP(s.V * s.H)], s.finalSoftcap && ["soft-cap", s.finalSoftcap]].filter(Boolean),
    notes: ["量化時 LM head 通常維持 16-bit，因為它直接決定輸出分布，誤差影響最大。"],
    related: ["tied", "embedding", "softcap"],
  },
  {
    id: "tied", name: "Tied embedding", abbr: "", cat: "Embedding 與輸出", diagram: "tied",
    aliases: ["共用同一個矩陣", "Tied embedding", "共用 embedding"],
    summary: "輸入的 token embedding 和輸出的 LM head 用同一個矩陣。",
    what: "LM head 把最後的 hidden 投影成 vocab 大小的 logits。小模型的詞表矩陣佔參數比例很大（Qwen2.5-0.5B 約 27%），共用可以省下一份；大模型通常分開，讓輸入和輸出各自學。",
    formula: [String.raw`$\text{logits}=h\,W_{emb}^\top$`],
    applies: s => s.family !== "bert", find: /^LM Head|^lm_head/,
    related: ["lmhead", "embedding"],
    params: s => [["共用", s.tie ? "是" : "否"], ["矩陣大小", `${s.V} × ${s.H} = ${fmtP(s.V * s.H)}`]],
    notes: [],
  },
  {
    id: "ngram", name: "N-gram Embedding", abbr: "", cat: "Embedding 與輸出", diagram: "ngram",
    aliases: ["N-gram Embedding", "n-gram 表"],
    summary: "用「目前和前面幾個 token」組成的 n-gram hash 到大表查向量，在指定層注入 residual。",
    what: "查表幾乎不花計算，而且查哪幾列只看 token id，可以事先算好，所以整張表能放在 CPU 記憶體、和前面幾層的計算重疊預取。每種 n-gram 用多個 hash head，每個 head 的表大小是不同的質數，減少碰撞。config 裡的欄位叫 ple_*（per-layer embedding），技術報告稱 N-gram Embedding。",
    formula: ["對每個位置取 2-gram … n-gram（遇到 EOS 截斷）", "idx = XOR(tokenᵢ × 乘數ᵢ) mod pₕ          pₕ 是不同的質數",
      "e = concatₕ Tableₕ[idx]", "k = GroupRMSNorm(W_k e)，q = GroupRMSNorm(R)", String.raw`$g_i=\mathrm{sign}\cdot\sqrt{\left|\langle k_i,q_i\rangle/\sqrt d\right|}$    每條 stream 一個`,
      String.raw`$R_i\leftarrow R_i+\sigma(g_i)\,W_v e$`, "再加 dilated causal conv1d + SiLU"],
    applies: s => isQ4(s) && s.ple.length > 0, find: /^N-gram Embedding/,
    params: s => { const heads = (s.ngram - 1) * s.headsPerNgram, hd = s.pleDim / heads, rows = s.ple.map((_, i) => ngramVocab(s, i)), tab = rows.reduce((a, v) => a + v * hd, 0);
      return [["注入的層", s.ple.join("、")], ["n-gram", `2 ～ ${s.ngram}`], ["hash head", `${heads}（${s.ngram - 1} 種 × ${s.headsPerNgram}）`], ["每個 head", `${hd} 維`],
        ["表的總列數", rows.map(r => r.toLocaleString()).join(" + ")], ["查表參數", fmtP(tab)], ["每 token 讀取", `${heads} 列 × ${hd} 維 ≈ ${kb(heads * hd * 2)}`],
        ["W_k", `${s.pleDim} → ${s.hc}×${s.H}`], ["W_v", `${s.pleDim} → ${s.H}`], ["conv", `kernel ${s.pleConv}，dilation ${s.ngram}`]]; },
    notes: ["技術報告的消融：放在單一淺層就夠，分散到多層沒有一致好處；選第 2 層是為了讓預取和第 1 層的計算重疊。",
      "n-gram 詞表從基礎詞表的 20 倍加到 200 倍，loss 一路下降，但多數 benchmark 會飽和；中文（C-Eval、CMMLU）則持續進步。",
      "在固定總參數下拿 MoE expert 換 n-gram 表沒有明顯好處，所以作者把它當成「額外」的容量，而不是取代 expert。",
      "Qwen3.8-Flash-Next：主模型 125B + 51B n-gram 表，每 token 啟用 6B。"],
    related: ["gr", "moe"],
  },
  {
    id: "mlm", name: "Masked Language Model", abbr: "MLM", cat: "Embedding 與輸出", diagram: "mlm",
    aliases: ["MLM head", "Masked Language Model", "MLM"],
    summary: "隨機遮住一部分 token，讓模型用左右兩邊的上下文猜回來。",
    what: "BERT 的預訓練目標：遮住 15% 的 token（80% 換成 [MASK]、10% 換成隨機 token、10% 不變）。輸出層和 word embedding 共用權重。",
    formula: [String.raw`$\text{logits}=\mathrm{LayerNorm}(\mathrm{GELU}(Wh))\,W_{emb}^\top+b$`],
    applies: s => s.family === "bert", find: /^MLM Head$|^Pooler$/,
    params: s => [["vocab", s.V]],
    notes: [],
  },

  /* ---------- 多模態 ---------- */
  {
    id: "vit", name: "Vision Transformer", abbr: "ViT", cat: "多模態", diagram: "patch",
    aliases: ["Vision Transformer", "ViT", "視覺編碼器", "patch"],
    summary: "把圖片切成小方塊（patch），每個 patch 當成一個 token 送進 transformer。",
    what: "每個 patch 用一個卷積（stride = patch 大小）投影成向量，加上位置資訊後過多層雙向 attention。CLIP、SigLIP 固定輸入解析度；Qwen-VL 系列支援任意解析度，patch 數隨圖片大小變，位置用 2D RoPE。",
    formula: [String.raw`$N=\frac{H}{p}\times\frac{W}{p}$    patch 數`, "x = Conv(p×p, stride p)(image) → [N, D]"],
    applies: s => !!s.vis?.depth, vision: true, find: /^Patch Embed/,
    params: (s, c) => {
      const v = s.vis, patch = v.p ?? v.patch;
      return [["編碼器", v.name], ["層數", v.depth], ["hidden", v.D ?? v.H], ["heads", v.nh], ["patch", `${patch}×${patch}`],
        v.kind !== "custom" && ["參數", fmtP(c.pOf(/^Vision Block$|^Encoder Layer$/, true) * v.depth)]].filter(Boolean);
    },
    notes: [],
    related: ["merger", "projector"],
  },
  {
    id: "merger", name: "Patch Merger", abbr: "", cat: "多模態", diagram: "patch",
    aliases: ["Patch Merger", "merger"],
    summary: "把相鄰 2×2 個 patch 的特徵接起來，再用 MLP 投影到語言模型的維度。",
    what: "Qwen-VL 系列的 projector。影像 token 數變成 patch 數的 1/4，每個 token 帶著 4 個 patch 的資訊。",
    formula: [String.raw`$[P,D]\to[P/4,\,4D]\xrightarrow{\text{MLP}}[P/4,\,D_{LLM}]$`],
    applies: s => s.vis && s.vis.kind === "qwen", vision: true, find: /^Patch Merger$/,
    params: (s, c) => [["合併", `${s.vis.ms}×${s.vis.ms}`], ["輸出維度", s.vis.out], ["參數", fmtP(c.pOf(/^Patch Merger$/, true))]],
    notes: [],
    related: ["vit", "deepstack"],
  },
  {
    id: "projector", name: "Multi-modal Projector", abbr: "", cat: "多模態", diagram: "projector",
    aliases: ["Multi-modal Projector", "Projector", "projector"],
    summary: "把視覺編碼器的輸出投影到語言模型的維度，變成影像 token。",
    what: "LLaVA 用 2 層 MLP，把 ViT 倒數第二層的 patch 特徵（不含 [CLS]）各自投影；用倒數第二層是因為最後一層太偏向 CLIP 的對比學習目標。Gemma 3 先把 patch 網格 avg pool 成固定 256 個，再 RMSNorm + 一個矩陣。",
    formula: [],
    applies: s => s.vis && !!s.vis.proj, vision: true, find: /^Multi-modal Projector$/,
    params: (s, c) => [["類型", s.vis.proj === "llava" ? "2 層 MLP" : "avg pool → RMSNorm → Linear"], ["參數", fmtP(c.pOf(/^Multi-modal Projector$/, true))]],
    notes: [],
    related: ["vit"],
  },
  {
    id: "window-attn", name: "Window attention", abbr: "Qwen2.5-VL", cat: "多模態", diagram: "window-attn",
    aliases: ["Window attention", "window attention"],
    summary: "視覺編碼器的大部分層只在小區塊內做 attention，少數層才看整張圖。",
    what: "高解析度圖片的 patch 很多，Global Attention 成本是平方。把圖切成固定大小的視窗，視窗內做 attention，只有少數幾層全域，成本接近線性。",
    formula: [],
    applies: s => s.vis && !!s.vis.window, vision: true, find: /^Vision Block$/,
    params: s => [["window", `${s.vis.window} px`], ["全域層", s.vis.fullatt.join("、")]],
    notes: [],
  },
  {
    id: "deepstack", name: "DeepStack", abbr: "Qwen3-VL", cat: "多模態", diagram: "deepstack",
    aliases: ["DeepStack"],
    summary: "視覺編碼器中間層的特徵也送進語言模型，加到前幾層的影像 token 上。",
    what: "除了最後一層，ViT 中間幾層的輸出也各自經過一個 merger，分別加到語言模型前幾層的影像 token 上，讓 LLM 拿到不同深度（細節 → 語意）的視覺特徵，而不只是最後一層。",
    formula: ["h_ℓ[影像位置] += Mergerₖ(ViT 第 k 層輸出)，ℓ = 0 … n−1"],
    applies: s => s.vis && s.vis.deepstack && s.vis.deepstack.length > 0, vision: true, find: /^DeepStack/,
    params: (s, c) => [["來源層", s.vis.deepstack.join("、")], ["merger 參數", fmtP(c.pOf(/^DeepStack/, true))]],
    notes: [],
    related: ["merger"],
  },

  /* ---------- 訓練與推論 ---------- */
  {
    id: "speculative", name: "推測解碼", cat: "訓練與推論", diagram: "speculative",
    aliases: ["speculative decoding"],
    summary: "先用較便宜的草稿器提案，再由目標模型批次驗證。",
    what: "每輪由草稿器產生一串候選 token 或一棵候選樹。目標模型沿候選路徑計算條件機率並接受有效前綴。貪婪解碼逐位置比對目標模型的 argmax，隨機取樣則用接受比率與拒絕後的修正分布保留目標分布。",
    source: "https://arxiv.org/abs/2211.17192",
    related: ["mtp","dflash","dflash2","dspark","eagle1","eagle2","eagle3","eagle31","eagle4","p-eagle"],
  },
  {
    id: "dflash", name: "DFlash", cat: "訓練與推論", diagram: "dflash",
    aliases: ["DFlash"],
    summary: "用區塊擴散草稿器一次平行預測整段 token。",
    what: "從目標模型多層取出 hidden states 並投影成上下文，和含遮罩位置的區塊一起送進輕量草稿器。各草稿位置在單次前向中一起產生 logits，接著由目標模型驗證。",
    source: "https://arxiv.org/abs/2602.06036",
    related: ["speculative","dflash2","dspark"],
  },
  {
    id: "dflash2", name: "DFlash 2", cat: "訓練與推論", diagram: "dflash2",
    aliases: ["DFlash2","DFlash 2","DFlash-2"],
    summary: "保留平行區塊草稿，再從每個位置的候選挑出連貫路徑。",
    what: "以 DFlash 為骨幹，加入分組動態因果卷積，讓位置能讀取附近較早的位置。平行產生各位置的候選後，低秩路徑選擇器根據已選 token 從各位置的候選接出一條路徑。",
    source: "https://inco.ai/blog/dflash2/",
    related: ["speculative","dflash","dspark"],
  },
  {
    id: "dspark", name: "DSpark", cat: "訓練與推論", diagram: "dspark",
    aliases: ["DSpark"],
    summary: "先平行產生區塊特徵，再逐步修正候選並決定驗證長度。",
    what: "平行骨幹讀取目標 hidden states，一次產出區塊特徵。輕量自回歸修正頭根據前面已選的草稿 token 修正當前 logits。信心排程估計前綴能通過的程度，據此選擇交給目標模型驗證的長度。",
    source: "https://arxiv.org/abs/2607.05147",
    related: ["speculative","dflash","dflash2"],
  },
  {
    id: "eagle1", name: "EAGLE-1", cat: "訓練與推論", diagram: "eagle1",
    aliases: ["EAGLE","EAGLE-1","EAGLE 1"],
    summary: "利用已選 token 預測下一位置的目標模型特徵。",
    what: "草稿器結合目標模型靠近輸出層的 hidden states 與向前偏移一個位置的 token embedding，逐步預測下一個特徵，再用目標模型的 LM head 轉出 token 候選。候選形成樹後由目標模型驗證。",
    source: "https://proceedings.mlr.press/v235/li24bt.html",
    related: ["speculative","eagle2","eagle3","eagle31","eagle4","p-eagle"],
  },
  {
    id: "eagle2", name: "EAGLE-2", cat: "訓練與推論", diagram: "eagle2",
    aliases: ["EAGLE-2","EAGLE 2"],
    summary: "依草稿信心動態分配候選樹節點。",
    what: "沿用 EAGLE 的特徵草稿器，以分支上 token 的條件機率乘積評估路徑。擴展較可能被接受的分支，再依預算裁剪候選樹交給目標模型。",
    source: "https://arxiv.org/abs/2406.16858",
    related: ["speculative","eagle1","eagle3","eagle31","eagle4","p-eagle"],
  },
  {
    id: "eagle3", name: "EAGLE-3", cat: "訓練與推論", diagram: "eagle3",
    aliases: ["EAGLE-3","EAGLE 3"],
    summary: "融合目標模型多層特徵，直接預測 token。",
    what: "草稿器融合較低、中間和較高層的 hidden states，以 token 預測為訓練目標。訓練時展開數個草稿步驟，讓後續步驟學會消化草稿器自己產出的表示，推論時可沿用動態草稿樹。",
    source: "https://arxiv.org/abs/2503.01840",
    related: ["speculative","eagle1","eagle2","eagle31","eagle4","p-eagle"],
  },
  {
    id: "eagle31", name: "EAGLE-3.1", cat: "訓練與推論", diagram: "eagle31",
    aliases: ["EAGLE-3.1","EAGLE 3.1"],
    summary: "針對長上下文及較深的草稿步驟改善 EAGLE-3。",
    what: "延續 EAGLE-3 的多層特徵草稿，在融合前分別正規化目標 hidden，並將草稿器輸出 Norm 後的 hidden 送入下一步，減輕草稿步驟加深時注意力逐漸偏離重要上下文的現象。",
    source: "https://vllm-project.github.io/2026/05/26/eagle-3-1.html",
    related: ["speculative","eagle1","eagle2","eagle3","eagle4","p-eagle"],
  },
  {
    id: "eagle4", name: "EAGLE-4", cat: "訓練與推論", diagram: "eagle4",
    aliases: ["EAGLE-4","EAGLE 4"],
    summary: "以實測成本調整自回歸草稿樹，並降低詞表打分成本。",
    what: "草稿器逐層擴展候選樹，根據接受機率與草稿、驗證的實測成本決定是否繼續。低秩 LM head 先找出詞表候選，再用原本的完整權重精算入選 token 的 logits。",
    source: "https://blog.eagle.ai/blog/introducing-eagle-4",
    related: ["speculative","eagle1","eagle2","eagle3","eagle31","p-eagle"],
  },
  {
    id: "p-eagle", name: "P-EAGLE", cat: "訓練與推論", diagram: "p-eagle",
    aliases: ["P-EAGLE","Parallel-Drafting EAGLE"],
    summary: "用可學習的共享 hidden state 平行產生數個 EAGLE 草稿位置。",
    what: "將已知位置的輸入與多個填入可學習共享 hidden state 的未來位置一起送進草稿器，一次輸出多個候選，再由目標模型驗證。",
    source: "https://arxiv.org/abs/2602.01469",
    related: ["speculative","eagle1","eagle2","eagle3","eagle31","eagle4"],
  },
  {
    id: "mtp", name: "Multi-Token Prediction", abbr: "MTP", cat: "訓練與推論", diagram: ["mtp-gemma4", "mtp-qwen3-next"],
    aliases: ["Multi-Token Prediction", "MTP"],
    summary: "用附加模組預測後續 token，可當作推測解碼的草稿器。",
    what: "Gemma 4 以配對的 assistant checkpoint 發布草稿器。四層草稿 Transformer 自回歸提案，逐步產生 query 並讀取目標模型相應的局部或全域 KV cache，草稿器可以跳過自己的 prefill。Qwen3-Next 在主 checkpoint 內提供 mtp.* 權重。它對 hidden 與已知 token 的 embedding 分別做 RMSNorm，串接後投影給專用 decoder block，再用主模型 LM head 產生候選。該 block 計算自己的 K、V，延伸草稿時可重複使用同一個 MTP block。這裡的 Qwen 範例是有原生 MTP 的 Qwen3-Next。兩者都逐步提案，再由目標模型批次驗證。",
    related: ["speculative", "kvcache"],
    sources: [["Gemma 4 MTP", "https://gemma.ai/get-started/capabilities/mtp/"], ["Qwen3-Next MTP 實作", "https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/qwen3_next_mtp/"]],
    formula: [],
    applies: s => s.family === "gemma4" || (isHybrid(s) && s.mtp > 0), find: /^MTP/,
    params: s => s.family === "gemma4" ? [["草稿權重", "配對的 assistant checkpoint"], ["KV cache", "沿用目標模型"]] : [["MTP 層數", s.mtp], ["權重", "mtp.*（不在主圖裡）"]],
    notes: ["Qwen4 的 MTP 裡 attention 也換成 QSA，多步預測重用 top-k 索引，降低草稿成本。"],
  },
  {
    id: "quant", name: "Quantization", abbr: "", cat: "訓練與推論", diagram: "quant",
    aliases: ["權重量化", "量化", "GPTQ", "AWQ", "FP8", "NF4", "bitsandbytes", "MXFP4"],
    summary: "把 Linear 權重從 16-bit 壓成 8 / 4 bit 存放，用一組 scale（和 zero point）還原，記憶體和頻寬大約省一半到四分之三。",
    what: "權重每 g 個（group，常見 128）共用一個 scale：w ≈ scale · (q − zero)。GPTQ / AWQ 把 8 個 4-bit 數字打包成一個 int32，所以檔案裡的 qweight shape 是原本的 1/8，旁邊再存 scales、qzeros；FP8 直接用 8-bit 浮點數，每個 128×128 區塊一個 scale；bitsandbytes NF4 把權重攤平成 uint8，每 64 個一個 absmax。計算時多半先還原成 16-bit 再乘（weight-only），或直接用 FP8 / INT8 的矩陣乘法。embedding、norm、router、LM head 通常不量化。這個網站的「權重」分頁會把 qweight / scales 合併回原本的權重、還原 shape。",
    formula: [String.raw`$w\approx s_g\,(q-z_g)$    q：4-bit 整數，s / z：每個 group 一組`, String.raw`$\bar b\approx b+\frac{16+b}{g}$    例：4-bit、g = 128 → 約 4.16 bits`,
      "GPTQ qweight：[in · b/32, out]     AWQ qweight：[in, out · b/32]"],
    applies: () => true, find: null,
    params: () => [],
    notes: ["KV cache 也可以量化成 FP8，長 context 時省下的記憶體可能比權重還多。"],
    related: ["kvcache"],
  },
  {
    id: "kquant", name: "GGUF K-quant", abbr: "llama.cpp", cat: "訓練與推論", diagram: ["kquant-block", "kquant-mix"],
    aliases: ["GGUF", "K-quant", "Q4_K_M", "imatrix"],
    summary: "llama.cpp 的權重格式：每 256 個權重一個 super-block，裡面 8 個 block 的 scale 也再量化；同一個檔案裡不同權重可以用不同的位元數。",
    what: "以 Q4_K 為例，256 個權重分成 8 個 block（每個 32 個），權重存成 4-bit 整數。每個 block 需要自己的 scale 和 min，才能貼合那 32 個數的範圍；但如果都用 FP16 存，光是 scale 就多 1 bit / 權重，所以 K-quant 把它們也量化成 6-bit，只留整個 super-block 的 $d$、$d_{\\min}$ 是 FP16。檔名的 Q4_K_M 是「量化配方」：大部分 Linear 用 Q4_K，對誤差敏感的 attn_v、ffn_down 在部分層升到 Q6_K，embedding 用 Q6_K，norm 保留 F32（_S / _M / _L 是升級的權重多寡）。IQ 系列（IQ2_XXS、IQ4_XS…）改用查表的 codebook，在 2–3 bit 時誤差更小。imatrix（importance matrix）先用一段校正文字記錄每個輸入維度的 activation 大小，量化時優先保住常被放大的那些權重。這個網站讀 GGUF 時，會把 llama.cpp 的 tensor 名稱換回 Transformers 的命名，合併存的 experts 拆成每個 expert 一個。",
    formula: [String.raw`$w\approx d\,s_j\,q-d_{\min}\,m_j$    $q$：4-bit；$s_j,m_j$：每 32 個一組、6-bit；$d,d_{\min}$：每 256 個一組、FP16`,
      String.raw`$\frac{2\cdot16+8\cdot(6+6)+256\cdot4}{256}=4.5$    Q4_K 每個權重平均 4.5 bit；Q6_K 6.56、Q8_0 8.5`],
    applies: s => !!s.gguf, find: null,
    params: s => [["量化類型", s.gguf.short], ["平均", `${s.gguf.bpw.toFixed(2)} bit / 權重`],
      ["組成", s.gguf.types.slice(0, 4).map(t => `${t.dtype} ${Math.round(t.share * 100)}%`).join(" · ")]],
    notes: ["llama.cpp 轉檔時會重排 Llama 的 Q、K 權重列（配合它的 RoPE 寫法），shape 不變。"],
    related: ["quant", "mxfp4"],
  },
  {
    id: "muon", name: "Muon", abbr: "optimizer", cat: "訓練與推論", diagram: "muon",
    aliases: ["Muon"],
    summary: "對 2D 權重矩陣的更新做正交化（Newton–Schulz 迭代）的 optimizer。",
    what: "把 momentum 矩陣近似成最接近的正交矩陣再更新，讓每個方向的更新幅度相近。只適用於 2D 的線性層權重；embedding、norm、LM head 這類參數仍然用 AdamW。",
    formula: [String.raw`$M\leftarrow\mu M+G$`, String.raw`$W\leftarrow W-\eta\,\mathrm{NewtonSchulz}(M)$`],
    applies: isQ4,
    params: () => [],
    notes: ["Qwen3.8 技術報告：2D 線性權重用 Muon，embedding、n-gram 表、LM head、router 和 GR 的低秩投影用 AdamW。"],
  },
  {
    id: "compressed-attn", name: "Compressed Sparse Attention / Heavily Compressed Attention", abbr: "CSA / HCA", cat: "Attention 與序列混合", diagram: "compressed-attn",
    aliases: ["Compressed Sparse Attention","Heavily Compressed Attention","CSA","HCA","KV Compressor"],
    summary: "把較早的 token 分組壓成較少的 KV 項目，再搭配未壓縮的近期視窗。",
    what: "DeepSeek V4 沿序列合併 KV。CSA 先做 4:1 壓縮，再由索引器替每個 query 選出最相關的壓縮區塊。HCA 做 128:1 壓縮，query 可以讀取所有因果範圍內的壓縮區塊。兩者都保留近期未壓縮的 KV，讓模型仍能取得附近 token 的細節。",
    formula: ["$T_{\\mathrm{pool}}\\approx\\lfloor T/r\\rfloor$    $r$ 是每個壓縮項目涵蓋的 token 數","$r_{\\mathrm{CSA}}=4,\\quad r_{\\mathrm{HCA}}=128$    CSA 另用 top-k 選出遠距區塊"],
    applies: s => s.family === "deepseek4", find: /^KV Compressor$/,
    params: s => [["近期視窗", s.sliding], ["CSA top-k", s.indexTopk]],
    related: ["mla","sliding","kvcache"],
  },
  {
    id: "shared-kv", name: "Cross-Layer KV Sharing", abbr: "跨層 KV 共用", cat: "Attention 與序列混合", diagram: "shared-kv",
    aliases: ["Cross-Layer KV Sharing","跨層 KV 共用","Reuse KV"],
    summary: "後段 decoder 層共用前面同類 attention 層已算出的 K、V。",
    what: "Gemma 4 E2B／E4B 的後段層仍各自計算 Q，但沿用前面同類層的 K、V。局部層使用局部層留下的 KV，全域層使用全域層留下的 KV。這能省下後段層的 K、V 投影與獨立的 KV cache。",
    formula: ["$K_\\ell=K_j,\\quad V_\\ell=V_j,\\quad Q_\\ell=W_{Q,\\ell}h_\\ell$    $j$ 是較早的同類層"],
    applies: s => s.family === "gemma4" && s.shared > 0, find: /^Reuse KV$/,
    params: s => [["共用 KV 的層數", s.shared], ["產生自身 KV 的層數", s.L - s.shared]],
    related: ["gqa","kvcache"],
  },
  {
    id: "per-layer-embedding", name: "Per-Layer Embeddings", abbr: "PLE", cat: "Embedding 與輸出", diagram: "per-layer-embedding",
    aliases: ["Per-Layer Embeddings","Per-layer Embedding","逐層嵌入","PLE"],
    summary: "同一個 token 在各個 decoder 層都有專用的小向量。",
    what: "Gemma 4 E2B／E4B 依 token ID 查出一整列逐層向量，與從主 embedding 投影出的向量合併。在每一層，模型用當前 hidden 算出 gate，和該層的小向量相乘，再投影回原來的寬度並加進 residual。",
    formula: ["$e_{t,\\ell}=\\operatorname{Table}[t,\\ell]$    $t$ 是 token ID，$\\ell$ 是層號","$h_\\ell\\leftarrow h_\\ell+\\operatorname{RMSNorm}(W_{p,\\ell}[\\operatorname{act}(W_{g,\\ell}h_\\ell)\\odot p_{t,\\ell}])$    $p$ 是查表向量與主 embedding 投影合併後的逐層輸入"],
    applies: s => s.family === "gemma4" && s.perLayer > 0, find: /^Per-layer Embedding$/,
    params: s => [["每層向量", s.perLayer], ["層數", s.L], ["查表參數", fmtP(s.perLayerVocab * s.L * s.perLayer)]],
    related: ["embedding","ngram"],
  },
  {
    id: "mhc", name: "Manifold-Constrained Hyper-Connections", abbr: "mHC", cat: "Residual 與 Norm", diagram: "mhc",
    aliases: ["Manifold-Constrained Hyper-Connections","Hyper-Connections","mHC"],
    summary: "讓多條 residual stream 在層與層之間交換資訊，並控制混合權重。",
    what: "模型先從多條 stream 加權讀出單一向量，交給 attention 或 FFN。該模組的輸出再按權重寫回各條 stream。舊 stream 也會相互混合，Sinkhorn 迭代交替正規化矩陣的列與欄，讓總和接近 1，控制訊號在深層堆疊中的放大。",
    formula: ["$u=H_{\\mathrm{pre}}X,\\quad X'=H_{\\mathrm{res}}X+H_{\\mathrm{post}}F(u)$","$H_{\\mathrm{res}}\\mathbf{1}\\approx\\mathbf{1},\\quad H_{\\mathrm{res}}^\\top\\mathbf{1}\\approx\\mathbf{1}$    混合矩陣的列與欄總和接近 1"],
    applies: s => s.family === "deepseek4", find: /^mHC 讀取與混合$/,
    params: s => [["Residual streams", s.hc], ["Sinkhorn 次數", s.sinkhorn]],
    related: ["residual","gr"],
  },
  {
    id: "mamba2", name: "Mamba-2", abbr: "SSM", cat: "Attention 與序列混合", diagram: ["mamba2", "kv-growth"],
    aliases: ["Mamba-2","Selective state-space scan","選擇性狀態空間模型"],
    summary: "把序列資訊寫入每層固定大小的狀態，讀入新 token 時更新一次。",
    what: "選擇性狀態空間模型會從當前 token 算出更新步長與讀寫係數。Short Convolution先混合附近的 token，接著狀態更新把一部分舊資訊留下並寫入新內容。Nemotron Hybrid 同時有 Mamba-2 和 attention 層，因此摘要可能同時顯示固定狀態與 KV cache。",
    formula: ["$s_t=\\bar A_t s_{t-1}+\\bar B_t x_t$    保留舊狀態並寫入輸入","$y_t=C_t s_t+D x_t$    從更新後的狀態讀出，再加上直接路徑"],
    applies: s => s.family === "nemotron" && s.layerTypes.includes("M"), find: /^Mamba-2$/,
    params: s => [["Mamba-2 層", s.layerTypes.filter(t => t === "M").length], ["每 head 狀態維度", s.stateSize]],
    related: ["gdn","short-conv","kvcache"],
  },
  {
    id: "attention-sink", name: "Attention Sink", abbr: "可學習的 attention sink", cat: "Attention 與序列混合", diagram: "attention-sink",
    aliases: ["Attention Sink","attention sink"],
    summary: "在每個 attention head 的 softmax 加上一項可學習分數，讓部分機率有地方分配。",
    what: "gpt-oss 與 DeepSeek V4 的 attention 可以把固定於各 head 的可學習分數加進正規化分母。這個位置沒有對應的 V，所以分到它的機率不會把任何 token 的內容加進輸出。模型因此能降低整個 head 的輸出幅度。",
    formula: ["$o=\\sum_j\\dfrac{e^{z_j}}{e^s+\\sum_i e^{z_i}}v_j$    $s$ 是 sink 分數，只進入分母"],
    applies: s => s.gptOss || s.family === "deepseek4", find: /^Append attention sink$|^Sparse attention \+ sink$/i,
    params: s => [["每層 sink 分數", s.nh]],
    related: ["attention","gated-attn"],
  },
  {
    id: "short-conv", name: "Short Convolution", cat: "Attention 與序列混合", diagram: "short-conv",
    aliases: ["Short Convolution","ShortConv","短卷積"],
    summary: "每次只讀目前和前面幾個 token，以短視窗混合附近的資訊。",
    what: "因果卷積沿序列滑動，每個位置讀取自己和前面數個位置。Depthwise 表示各個通道獨立使用自己的 kernel。LFM 的 Short Convolution 在卷積前後另有 gate，讓模型能按當前輸入調整寫入與輸出的訊號。",
    formula: ["$y_{t,c}=\\sum_{i=0}^{k-1}w_{i,c}x_{t-i,c}$    $k$ 是 kernel 的長度"],
    applies: s => s.family === "lfm" || !!s.lin?.conv, find: /^Short Convolution$|^ShortConv/,
    params: s => [["Kernel 長度", s.kernel ?? s.lin?.conv]],
    related: ["sliding","gdn","mamba2"],
  },
  {
    id: "nope", name: "No Positional Encoding", abbr: "NoPE", cat: "位置編碼", diagram: "nope",
    aliases: ["No Positional Encoding","NoPE"],
    summary: "在指定 attention 層省略顯式位置編碼，例如略過 Q、K 的 RoPE。",
    what: "使用 NoPE 的層可以直接用未旋轉的 Q、K 計算 attention。因果遮罩仍限制每個位置可以看哪些 token，輸入也可能保留前面層傳來的順序線索。混合架構可以讓一部分層使用 RoPE，另一部分層使用 NoPE。",
    formula: ["$z_{ij}=q_i^\\top k_j/\\sqrt d+M_{ij}$    $M$ 是因果遮罩，Q、K 未經 RoPE"],
    applies: s => s.llama4 || s.muse, find: /^NoPE Self-Attention$/,
    params: s => [["NoPE 層", s.layerTypes?.filter(t => t === "no_rope" || (s.muse && t === "full_attention")).length]],
    related: ["rope","partial-rope","attention"],
  },
  {
    id: "mxfp4", name: "MXFP4", abbr: "Microscaling FP4", cat: "訓練與推論", diagram: "mxfp4",
    aliases: ["MXFP4","Microscaling FP4"],
    summary: "每 32 個 4-bit 權重共用一個 8-bit scale。",
    what: "權重數值用 FP4 E2M1 表示，每 32 個值另存一個 E8M0 scale。讀取時用 scale 還原該區塊的數值範圍。gpt-oss 的官方 checkpoint 對 MoE 專家矩陣使用 MXFP4，attention、router 與專家偏差保留原精度。",
    formula: ["$\\hat w_i=q_i s_{\\lfloor i/32\\rfloor}$    每個區塊共用 scale","$4+8/32=4.25$    攤提 scale 後，每個權重平均 4.25 bit"],
    applies: s => !!s.mxfp4, find: /^Gate \/ up projections$/,
    params: s => [["每區塊權重", 32], ["平均每權重", "4.25 bit"]],
    related: ["quant","moe"],
  },
  {
    id: "lightning", name: "Lightning Attention", abbr: "", cat: "Attention 與序列混合",
    aliases: ["Lightning Attention"],
    summary: "用逐 head 衰減的矩陣狀態保存歷史資訊。",
    what: "每讀到一個 token，先衰減該 head 的舊矩陣，再加上 key 和 value 的外積。Query 讀取更新後的矩陣。MiniMax M1 還會正規化注意力輸出，並以 sigmoid 閘門控制輸出大小。",
    applies: s => s.family === "minimax-hybrid" && s.m1, find: /^Lightning Attention$/,
    related: ["attention", "kvcache"],
  },
  {
    id: "cross-attention", name: "Cross-Attention", abbr: "", cat: "Attention 與序列混合",
    aliases: ["Cross-Attention", "交叉注意力"],
    summary: "從目前序列產生 Q，從另一個序列產生 K 和 V。",
    what: "產生輸出時，decoder 用自己的 token 形成 query，並讀取編碼器產生的 key 和 value。輸入長度和輸出長度可以不同。每層可在生成前算好輸入的 K 和 V，後續每個輸出 token 共用這組快取。",
    applies: s => s.family === "t5" || s.mt === "mllama_text_model", find: /^(?:Vision )?Cross-Attention$/,
    related: ["attention", "kvcache"],
  },
  {
    id: "alibi", name: "Attention with Linear Biases", abbr: "ALiBi", cat: "位置編碼",
    aliases: ["ALiBi"],
    summary: "依 token 距離在線性 attention 分數上扣分。",
    what: "每個 head 使用固定的斜率。兩個 token 的距離越遠，attention 分數扣得越多。各 head 的斜率不同，有些偏重近處，有些能保留更遠的線索。",
    formula: [String.raw`$z_{ij}=q_i^\top k_j/\sqrt d-m_h(i-j)$    在因果遮罩允許的範圍內，依距離扣分`],
    applies: s => !!s.alibi, find: /ALiBi/,
    related: ["attention", "rope"],
  },
  {
    id: "dsa", name: "DeepSeek Sparse Attention", abbr: "DSA", cat: "Attention 與序列混合",
    aliases: ["DeepSeek Sparse Attention", "Sparse Attention Indexer", "Sparse MLA"],
    summary: "先為歷史 token 評分，再對選出的少數位置做完整注意力。",
    what: "索引器用低維 key 和 query 評估相關性。各 head 的分數經過 ReLU 並加權合併，接著選出 top-k 位置，交給主 attention。共用索引的層可以沿用先前算好的位置。",
    applies: s => !!s.dsa, find: /^Sparse Attention Indexer$/,
    params: s => [["索引 heads", s.dsa.heads], ["索引維度", s.dsa.width], ["最多選擇位置", s.dsa.topk]],
    related: ["attention", "mla"],
  },
  {
    id: "kda", name: "Kimi Delta Attention", abbr: "KDA", cat: "Attention 與序列混合",
    aliases: ["Kimi Delta Attention", "KDA"],
    summary: "以固定大小的狀態保存歷史，並逐通道控制遺忘。",
    what: "Short Convolution先混入近期訊號。每個 head 維護一個矩陣，使用 key 與新 value 修正狀態原本的預測，並用逐通道閘門調整保留的歷史。query 再從更新後的矩陣讀出結果。",
    applies: s => !!s.delta, find: /^Kimi Delta Attention$/,
    params: s => [["heads", s.delta.heads], ["head 維度", s.delta.dim], ["Short Convolution寬度", s.delta.kernel]],
    related: ["gdn", "short-conv"],
  },
  {
    id: "engram", name: "Engram", abbr: "", cat: "Embedding 與輸出",
    aliases: ["Engram"],
    summary: "用短 token 序列的雜湊值查表，把結果加回 residual streams。",
    what: "模型把當前 token 和前面幾個 token 的組合轉成多個雜湊索引。查到的向量投影成 key 和共用 value，再依各 residual stream 與 key 的相似度調整寫入強度。",
    applies: s => !!s.engramLayers?.length, find: /^Engram$/,
    params: s => [["使用的層", s.engramLayers.map(i => i + 1).join("、")], ["每次查表的索引數", s.engramCols]],
    related: ["ngram", "mhc"],
  },
];

// 優缺點放在 tradeoffs.js，這裡併進每個術語（term.tradeoff = {vs, pros, cons}）
for (const t of TERMS) if (TRADEOFFS[t.id]) t.tradeoff = TRADEOFFS[t.id];
for (const t of TERMS) if (INTRO[t.id]) Object.assign(t, INTRO[t.id]);   // plain（白話說明）、uses（用途）

export const TERM_BY_ID = new Map(TERMS.map(t => [t.id, t]));

/* 文字比對：所有 alias 依長度排序做成一個 regex（長的優先，避免 RoPE 吃掉 M-RoPE） */
const ALIAS = [];
for (const t of TERMS) for (const a of t.aliases) ALIAS.push([a, t.id]);
ALIAS.sort((a, b) => b[0].length - a[0].length);
const escRe = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const ALIAS_RE = new RegExp(ALIAS.map(([a]) => {
  const ascii = /^[\x00-\x7f]+$/.test(a);
  return ascii ? `(?<![A-Za-z0-9_-])${escRe(a)}(?![A-Za-z0-9_])` : escRe(a);
}).join("|"), "g");
const ALIAS_MAP = new Map(ALIAS);

/** 把文字切成 [{text} | {text, term}]；同一段文字裡每個術語只標第一次出現的地方 */
export function splitTerms(text, seen = new Set()) {
  const out = []; let last = 0;
  for (const m of String(text).matchAll(ALIAS_RE)) {
    const id = ALIAS_MAP.get(m[0]);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    if (m.index > last) out.push({ text: text.slice(last, m.index) });
    out.push({ text: m[0], term: id });
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push({ text: text.slice(last) });
  return out;
}

/** 目前模型套用到這個術語時的數值；術語不適用或算不出來回傳 null */
export function termParams(t, s, graph, pOfFn) {
  if (!s) return null;
  let ok = false; try { ok = !!t.applies(s); } catch (_) {}
  if (!ok) return null;
  try { return (t.params(s, { graph, pOf: pOfFn, total: paramsOf(graph) }) || []).filter(r => r && r[1] != null && r[1] !== "" && !String(r[1]).includes("undefined") && !String(r[1]).includes("NaN")); }
  catch (_) { return null; }
}
export function applies(t, s) { if (!s) return false; try { return !!t.applies(s); } catch (_) { return false; } }

/* 計算圖方塊旁的「?」：label → 依序嘗試的術語（第一個適用的） */
const NODE_TERMS = [
  [/^Lightning Attention$/, ["lightning"]],
  [/^(?:Vision )?Cross-Attention$/, ["cross-attention"]], [/ALiBi/, ["alibi"]],
  [/^Sparse Attention Indexer$/, ["dsa"]], [/^Kimi Delta Attention$/, ["kda"]], [/^Engram$/, ["engram"]],
  [/^Multi-head Latent Attention$/, ["mla"]],
  [/^Hybrid Sparse Attention$|^KV Compressor$/, ["compressed-attn"]],
  [/^Reuse KV$/, ["shared-kv"]], [/^Per-layer Embedding$/, ["per-layer-embedding"]],
  [/^mHC /, ["mhc"]], [/^Mamba-2$|^Selective state-space scan$/, ["mamba2"]],
  [/^Append attention sink$|^Sparse attention \+ sink$/i, ["attention-sink"]],
  [/Decoder Layer（global）|^Attention Layer$|^Attention Layer（full）/, ["global-attention"]],
  [/^Short Convolution$|^ShortConv|^Convolution Layer$/, ["short-conv"]], [/^NoPE Self-Attention$/, ["nope"]],
  [/^Gate \/ up projections$|^Down projection$/, ["mxfp4"]],
  [/^Self-Attention$/, ["gqa"]], [/^Gated Attention$/, ["gated-attn"]], [/^Qwen Sparse Attention$/, ["qsa"]], [/^Gated DeltaNet$/, ["gdn"]],
  [/^MoE$/, ["moe"]], [/^MLP$/, ["glu"]], [/^RoPE/, ["mrope", "partial-rope", "rope"]], [/^GR Read$/, ["gr"]], [/^N-gram Embedding/, ["ngram"]],
  [/^Patch Merger$/, ["merger"]], [/^Patch Embed/, ["vit"]], [/^Multi-modal Projector$/, ["projector"]], [/^DeepStack/, ["deepstack"]], [/^MTP/, ["mtp"]],
  [/^Position Embedding$/, ["abspos"]],
  [/^LM Head/, ["lmhead"]], [/^(Token |Word )?Embedding$/, ["embedding"]],
  [/^[qk]_norm/, ["qknorm"]], [/RMSNorm|LayerNorm/, ["rmsnorm"]],
];
export function termForLabel(label, s, vision = false) {
  if (!s || !label) return null;
  for (const [re, ids] of NODE_TERMS) if (re.test(label)) {
    for (const id of ids) { const t = TERM_BY_ID.get(id); if (!!t.vision === vision && applies(t, s)) return t; }
    return null;
  }
  return null;
}
/** 多段文字一起切：每個術語在整組文字裡只標第一次 */
export function splitMany(texts) { const seen = new Set(); return texts.map(t => splitTerms(String(t ?? ""), seen)); }
