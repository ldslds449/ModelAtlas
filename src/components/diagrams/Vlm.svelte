<!-- LLM / VLM 通用：tokenizer、chat template、RoPE scaling、CLIP / SigLIP、動態解析度、resampler、pixel shuffle、early fusion、audio encoder -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const steps = [["l", "o", "w", "e", "r"], ["lo", "w", "e", "r"], ["low", "e", "r"], ["low", "er"]];
  const merges = ["", "l + o", "lo + w", "e + r"];
  const seg = [["<|im_start|>system", "var(--edge)", 98], ["你是助理", "var(--edge)", 50], ["<|im_start|>user", "var(--emb)", 88], ["你好", "var(--emb)", 32]];
  // RoPE 各維度的波長（相對 context 長度）
  const dims = Array.from({ length: 16 }, (_, i) => i);
  const kind = i => i < 5 ? 0 : i < 10 ? 1 : 2;
</script>

{#if name === "tokenizer"}
  <Figure title="BPE：反覆合併最常一起出現的兩段" viewBox="0 0 320 112" caption="從單一字元（位元組）開始，訓練時統計哪兩個相鄰片段最常一起出現，就把它們合併成新的 token。常見的字最後變成一個 token，罕見的字保持拆開，任何文字都切得出來">
    {#each steps as st, r}
      <text x="8" y={22 + r * 24} class="m">{r ? `合併 ${merges[r]}` : "開始"}</text>
      {#each st as t, i}{@const x = 90 + st.slice(0, i).reduce((a, b) => a + b.length * 12 + 6, 0)}<rect x={x} y={10 + r * 24} width={t.length * 12} height="18" rx="3" class={r && t === steps[r].find(u => u.length > 1 && !steps[r - 1].includes(u)) ? "b attn" : "b"} /><text x={x + t.length * 6} y={23 + r * 24} text-anchor="middle" class="mono">{t}</text>{/each}
    {/each}
    <text x="220" y="56" class="m">詞表一直長大，</text><text x="220" y="70" class="m">直到目標大小</text>
  </Figure>

{:else if name === "chat-template"}
  <Figure title="對話被轉成一串帶標記的文字" viewBox="0 0 320 96" caption="system、user、assistant 每一段前面加上角色標記、後面加上結束標記。模型在 SFT 時學會這個格式；推論時必須用一模一樣的 template，最後留一個「assistant 開頭」讓模型接著寫">
    {#each seg as [t, c, w], i}{@const x = 8 + seg.slice(0, i).reduce((a, s) => a + s[2] + 4, 0)}<rect x={x} y="14" width={w} height="22" rx="3" fill={c} fill-opacity=".18" stroke={c} /><text x={x + w / 2} y="29" text-anchor="middle" class="m">{t}</text>{/each}
    <rect x="8" y="46" width="112" height="22" rx="3" fill="var(--attn)" fill-opacity=".18" stroke="var(--attn)" /><text x="64" y="61" text-anchor="middle" class="m">&lt;|im_start|&gt;assistant</text>
    <rect x="124" y="46" width="60" height="22" rx="3" class="b off" stroke-dasharray="3 3" /><text x="154" y="61" text-anchor="middle" class="m">模型接著寫</text>
    <text x="8" y="88" class="m">灰：系統　藍：使用者　紫：助理（Qwen 的格式）</text>
  </Figure>

{:else if name === "rope-scaling"}
  <Figure title="YaRN：不同頻率的維度用不同的處理" viewBox="0 0 320 112" caption="RoPE 的每一對維度轉速不同。高頻維度（左）在訓練長度內已轉過很多圈，模型很熟悉，保持不動；低頻維度（右）在訓練長度內連一圈都沒轉完，延長 context 時用內插壓縮位置；中間的平滑過渡">
    {#each dims as i}
      <rect x={14 + i * 18} y={78 - (i + 1) * 4} width="14" height={(i + 1) * 4} fill={["var(--emb)", "var(--mlp)", "var(--attn)"][kind(i)]} fill-opacity=".6" />
    {/each}
    <line x1="10" y1="78" x2="306" y2="78" class="ln" />
    <text x="8" y="14" class="m">每一對維度的波長（越右越長）</text>
    <text x="58" y="94" text-anchor="middle" class="m">高頻：不變</text><text x="149" y="94" text-anchor="middle" class="m">過渡</text><text x="248" y="94" text-anchor="middle" class="m">低頻：位置 ÷ s</text>
    <text x="160" y="110" text-anchor="middle" class="m">另外把 attention 的 softmax 溫度稍微調高</text>
  </Figure>

{:else if name === "clip"}
  <Figure title="配對的圖和文字要最相似" viewBox="0 0 320 124" caption="一個 batch 有 4 張圖和 4 段說明。算出每張圖和每段文字的相似度，對角線（正確配對）要高、其他要低。CLIP 每列做 softmax；SigLIP 每一格各自做 sigmoid 判斷是不是配對">
    {#each ["貓", "狗", "車", "樹"] as t, i}
      <rect x={86 + i * 34} y="8" width="30" height="18" rx="3" class="b emb" /><text x={101 + i * 34} y="21" text-anchor="middle" class="m">「{t}」</text>
      <rect x="40" y={32 + i * 22} width="40" height="18" rx="3" class="b attn" /><text x="60" y={45 + i * 22} text-anchor="middle" class="m">圖 {i + 1}</text>
      {#each Array(4) as _, j}<rect x={86 + j * 34} y={32 + i * 22} width="30" height="18" rx="2" fill="var(--attn)" fill-opacity={i === j ? .75 : .08 + .05 * ((i + j) % 3)} />{/each}
    {/each}
    <text x="232" y="60" class="m">對角線：配對</text><text x="232" y="74" class="m">其他：不配對</text>
  </Figure>

{:else if name === "dynamic-res"}
  <Figure title="依圖片大小決定切幾個 patch" viewBox="0 0 320 112" caption="固定解析度會把所有圖縮成同樣的正方形，長條圖和細節會失真。動態解析度依原圖的大小和比例切 patch：寬的截圖切成 8×3，直的照片切成 3×5，token 數跟著圖片面積變化">
    <text x="20" y="12" class="m">寬的截圖</text>
    {#each Array(3) as _, r}{#each Array(8) as _, c}<rect x={20 + c * 15} y={18 + r * 15} width="14" height="14" fill="var(--emb)" fill-opacity=".35" stroke="var(--emb)" stroke-width=".5" />{/each}{/each}
    <text x="80" y="80" text-anchor="middle" class="m">24 個 patch</text>
    <text x="200" y="12" class="m">直的照片</text>
    {#each Array(5) as _, r}{#each Array(3) as _, c}<rect x={200 + c * 15} y={18 + r * 15} width="14" height="14" fill="var(--attn)" fill-opacity=".35" stroke="var(--attn)" stroke-width=".5" />{/each}{/each}
    <text x="222" y="108" text-anchor="middle" class="m">15 個 patch</text>
  </Figure>

{:else if name === "resampler"}
  <Figure title="固定數量的 query 讀出影像資訊" viewBox="0 0 320 112" caption="影像 encoder 輸出很多 patch 特徵（下排）。Resampler 準備幾個可學習的 query（上排，這裡是 4 個），透過 cross-attention 各自從所有 patch 讀取資訊，最後只把這 4 個向量交給語言模型">
    {#each Array(4) as _, i}<rect x={100 + i * 30} y="10" width="24" height="18" rx="3" class="b norm" /><Tex x={112 + i * 30} y={23} anchor="middle" muted tex={`q_${i + 1}`} />{/each}
    <text x="236" y="23" class="m">可學習的 query</text>
    {#each Array(16) as _, j}
      <rect x={16 + j * 18} y="72" width="14" height="14" rx="2" class="b emb" />
      {#each Array(4) as _, i}{#if (i + j) % 3 === 0}<line x1={112 + i * 30} y1="28" x2={23 + j * 18} y2="72" stroke="var(--attn)" stroke-opacity=".3" />{/if}{/each}
    {/each}
    <text x="160" y="104" text-anchor="middle" class="m">影像 patch（數量隨解析度變化）</text>
  </Figure>

{:else if name === "pixel-shuffle"}
  <Figure title="2×2 個 patch 接成一個更寬的 token" viewBox="0 0 320 104" caption="相鄰的 4 個 patch 向量（各 $C$ 維）首尾相接，變成一個 $4C$ 維的向量，token 數變成 1/4。資訊沒有丟掉，只是重新排列；接著用 MLP 投影到語言模型的寬度">
    {#each Array(2) as _, r}{#each Array(2) as _, c}<rect x={30 + c * 30} y={20 + r * 30} width="26" height="26" rx="3" fill={["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"][r * 2 + c]} fill-opacity=".35" stroke={["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"][r * 2 + c]} />{/each}{/each}
    <text x="58" y="96" text-anchor="middle" class="m">4 個 token，各 C 維</text>
    <path d="M 100 50 h 30" class="arr" />
    {#each Array(4) as _, k}<rect x={140 + k * 34} y="38" width="34" height="24" fill={["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"][k]} fill-opacity=".35" stroke={["var(--attn)", "var(--mlp)", "var(--emb)", "var(--rope)"][k]} />{/each}
    <text x="208" y="96" text-anchor="middle" class="m">1 個 token，4C 維</text>
  </Figure>

{:else if name === "early-fusion"}
  <Figure title="Late fusion vs early fusion" viewBox="0 0 320 120" caption="Late fusion：先分別訓練好語言模型和影像 encoder，再用 projector 接起來微調。Early fusion：從預訓練第一天起，文字和圖片 token 就在同一段序列裡一起訓練">
    <text x="80" y="12" text-anchor="middle">Late fusion</text>
    <rect x="10" y="22" width="60" height="22" rx="3" class="b emb" /><text x="40" y="37" text-anchor="middle" class="m">影像 encoder</text>
    <path d="M 70 33 h 10" class="arr" /><rect x="82" y="22" width="40" height="22" rx="3" class="b norm" /><text x="102" y="37" text-anchor="middle" class="m">proj</text>
    <path d="M 102 44 v 14" class="arr" />
    <rect x="20" y="60" width="130" height="26" rx="4" class="b attn" /><text x="85" y="77" text-anchor="middle" class="m">已訓練好的 LLM</text>
    <text x="85" y="104" text-anchor="middle" class="m">分開預訓練，之後才接上</text>
    <text x="244" y="12" text-anchor="middle">Early fusion</text>
    {#each ["字", "字", "圖", "圖", "圖", "字", "字"] as t, i}<rect x={184 + i * 18} y="26" width="16" height="16" rx="2" class={t === "圖" ? "b emb" : "b"} /><text x={192 + i * 18} y="38" text-anchor="middle" class="m">{t}</text>{/each}
    <path d="M 244 42 v 16" class="arr" />
    <rect x="180" y="60" width="130" height="26" rx="4" class="b attn" /><text x="245" y="77" text-anchor="middle" class="m">同一個 Transformer</text>
    <text x="245" y="104" text-anchor="middle" class="m">從頭一起預訓練</text>
  </Figure>

{:else if name === "audio"}
  <Figure title="聲音 → 梅爾頻譜 → encoder" viewBox="0 0 320 104" caption="聲音波形每 10 毫秒算一次各頻段的能量，得到梅爾頻譜（時間 × 頻率的圖）。兩層卷積把時間長度減半，再交給 Transformer encoder，輸出經過 projector 放進語言模型的序列">
    <path d={"M 8 50 " + Array.from({ length: 50 }, (_, i) => `L ${8 + i * 1.4} ${50 + Math.sin(i * 1.3) * (6 + (i % 7) * 2)}`).join(" ")} fill="none" stroke="var(--edge)" />
    <text x="42" y="84" text-anchor="middle" class="m">波形</text>
    <path d="M 82 50 h 12" class="arr" />
    {#each Array(10) as _, c}{#each Array(6) as _, r}<rect x={96 + c * 6} y={32 + r * 6} width="5.5" height="5.5" fill="var(--attn)" fill-opacity={.15 + .7 * (((c * 3 + r * 5) % 7) / 7)} />{/each}{/each}
    <text x="126" y="84" text-anchor="middle" class="m">梅爾頻譜</text>
    <path d="M 158 50 h 12" class="arr" />
    <rect x="172" y="38" width="36" height="24" rx="3" class="b" /><text x="190" y="54" text-anchor="middle" class="m">Conv</text>
    <path d="M 208 50 h 10" class="arr" />
    <rect x="220" y="38" width="54" height="24" rx="3" class="b attn" /><text x="247" y="54" text-anchor="middle" class="m">encoder</text>
    <path d="M 274 50 h 10" class="arr" /><text x="288" y="54" class="m">LLM</text>
  </Figure>
{/if}
