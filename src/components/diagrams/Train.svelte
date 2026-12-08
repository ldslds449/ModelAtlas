<!-- 訓練：loss、數值格式、AdamW、學習率、重算、梯度累積、packing、SFT、RLHF、DPO、GRPO、蒸餾、scaling law、QK-Clip、MoE 負載平衡 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const cand = ["墊", "床", "椅", "桌", "地"], pm = [.62, .14, .11, .08, .05];
  const teach = [.62, .2, .1, .05, .03];
  // 數值格式：[名稱, 符號, 指數, 尾數]
  const FMT = [["FP32", 1, 8, 23], ["BF16", 1, 8, 7], ["FP16", 1, 5, 10], ["FP8 E4M3", 1, 4, 3], ["FP8 E5M2", 1, 5, 2], ["FP4 E2M1", 1, 2, 1]];
  // learning rate
  const T = 100, wu = 8, lrC = t => t < wu ? t / wu : .05 + .95 * .5 * (1 + Math.cos(Math.PI * (t - wu) / (T - wu)));
  const lrW = t => t < wu ? t / wu : t < 82 ? 1 : 1 - .95 * (t - 82) / 18;
  const path = f => Array.from({ length: T + 1 }, (_, t) => `${t ? "L" : "M"} ${40 + t * 2.6} ${96 - f(t) * 74}`).join(" ");
  // GRPO：一題 6 個回答
  const rw = [1, 0, 1, 1, 0, 0], mean = rw.reduce((a, b) => a + b) / rw.length;
  // QK-Clip：每步最大 logit
  const lg = Array.from({ length: 40 }, (_, i) => 20 + i * 3.2 + (i > 18 ? (i - 18) ** 1.6 : 0));
  // 負載平衡：8 個 expert 的負載
  const before = [.3, .05, .2, .04, .18, .06, .12, .05], after = [.14, .11, .13, .12, .13, .12, .13, .12];
</script>

{#if name === "ce-loss"}
  <Figure title="loss 只看正確答案拿到多少機率" viewBox="0 0 320 110" caption="「貓坐在＿上」，正確答案是「墊」。模型給它 0.62 的機率，loss 是 $-\log 0.62\approx0.48$；如果只給 0.05，loss 會變成 3.0。訓練就是把正確答案的機率推高">
    <line x1="20" y1="80" x2="170" y2="80" class="ln" />
    {#each pm as p, i}<rect x={26 + i * 28} y={80 - p * 90} width="20" height={p * 90} fill={i ? "var(--line)" : "var(--attn)"} /><text x={36 + i * 28} y="94" text-anchor="middle">{cand[i]}</text><text x={36 + i * 28} y={76 - p * 90} text-anchor="middle" class="m">{p}</text>{/each}
    <Tex x={190} y={40} tex={"\\mathcal L=-\\log p(\\text{墊})"} />
    <Tex x={190} y={64} tex={"=-\\log 0.62\\approx 0.48"} />
  </Figure>

{:else if name === "fp-bits"}
  <Figure title="浮點數的位元怎麼分配" viewBox="0 0 320 128" caption="符號（灰）、指數（紫，決定範圍）、尾數（橘，決定精度）。BF16 保留 FP32 的 8 位指數，範圍一樣大，只是比較不精確；FP16 精度較高但範圍小，容易溢位。FP8、FP4 要搭配 scale 才能使用">
    {#each FMT as [nm, sg, ex, mn], r}
      <text x="8" y={16 + r * 19} class="m">{nm}</text>
      {#each Array(sg + ex + mn) as _, b}<rect x={70 + b * 7.4} y={7 + r * 19} width="6.6" height="12" rx="1" fill={b < sg ? "var(--edge)" : b < sg + ex ? "var(--attn)" : "var(--mlp)"} fill-opacity=".75" />{/each}
    {/each}
  </Figure>

{:else if name === "adamw"}
  <Figure title="每個參數有自己的步伐" viewBox="0 0 320 110" caption={"參數 A 的梯度一向很大且忽正忽負，$\\sqrt{v}$ 大，Adam 讓它走小步；參數 B 的梯度一向很小但方向穩定，$m/\\sqrt{v}$ 反而接近 1，走正常的步伐。同一個學習率，兩者的實際步伐差很多"}>
    {#each [["參數 A：梯度大、不穩", [2.4, -2, 2.6, -1.8, 2.2, -2.5], "小步"], ["參數 B：梯度小、穩定", [.2, .25, .22, .18, .24, .21], "正常步伐"]] as [nm, g, st], r}
      <text x="8" y={18 + r * 48} class="m">{nm}</text>
      <line x1="10" y1={42 + r * 48} x2="150" y2={42 + r * 48} class="ln dash" />
      {#each g as v, i}<rect x={14 + i * 22} y={v > 0 ? 42 + r * 48 - v * 8 : 42 + r * 48} width="14" height={Math.abs(v) * 8} fill="var(--attn)" fill-opacity=".6" />{/each}
      <path d="M 170 {42 + r * 48} h {r ? 80 : 24}" class="arr" stroke-width="2" /><text x="176" y={34 + r * 48} class="m">實際更新：{st}</text>
    {/each}
  </Figure>

{:else if name === "lr-schedule"}
  <Figure title="學習率怎麼變化" viewBox="0 0 320 120" caption="兩種排程都先 warmup。cosine 照餘弦曲線慢慢降；WSD 大部分時間維持不變，只在最後一段快速降下來，所以中途的 checkpoint 隨時可以接著訓練或分支">
    <path class="arr" d="M 40 98 H 310" /><path class="arr" d="M 40 98 V 14" />
    <text x="310" y="112" text-anchor="end" class="m">訓練步數</text><text x="36" y="22" text-anchor="end" class="m">學習率</text>
    <path d={path(lrC)} fill="none" stroke="var(--attn)" stroke-width="2" />
    <path d={path(lrW)} fill="none" stroke="var(--mlp)" stroke-width="2" stroke-dasharray="5 3" />
    <line x1={40 + wu * 2.6} y1="98" x2={40 + wu * 2.6} y2="20" class="ln dash" stroke-opacity=".4" /><text x={40 + wu * 2.6} y="110" text-anchor="middle" class="m">warmup</text>
    <text x="150" y="46" class="m" fill="var(--attn)">cosine</text><text x="236" y="20" class="m">WSD</text>
  </Figure>

{:else if name === "grad-ckpt"}
  <Figure title="只留書籤，反向時再重算" viewBox="0 0 320 104" caption="一般訓練保留每一層的 activation（上）。gradient checkpointing 只保留每 3 層的輸入（深色書籤），反向傳播到那一段時，從書籤重新跑一次前向，算出需要的 activation">
    {#each [["一般", i => true], ["checkpointing", i => i % 3 === 0]] as [nm, keep], r}
      <text x="8" y={26 + r * 40} class="m">{nm}</text>
      {#each Array(9) as _, i}<rect x={80 + i * 25} y={14 + r * 40} width="21" height="20" rx="3" class={keep(i) ? "b attn" : "b off"} stroke-dasharray={keep(i) ? null : "2 2"} /><text x={90 + i * 25} y={28 + r * 40} text-anchor="middle" class="m">L{i + 1}</text>{/each}
    {/each}
    <path d="M 255 82 C 240 96 200 96 185 82" class="arr" /><text x="220" y="100" text-anchor="middle" class="m">從 L7 重算 L8、L9</text>
  </Figure>

{:else if name === "grad-accum"}
  <Figure title="小份算梯度，湊滿再更新" viewBox="0 0 320 96" caption="記憶體一次只放得下 1 個 micro-batch。依序跑 4 個，每次只做前向和反向，梯度先加起來；第 4 個做完才讓 optimizer 更新一次權重，效果等於一次跑 4 倍大的 batch">
    {#each Array(4) as _, i}
      <rect x={10 + i * 52} y="16" width="44" height="22" rx="3" class="b emb" /><text x={32 + i * 52} y="31" text-anchor="middle" class="m">micro {i + 1}</text>
      <path d="M {32 + i * 52} 38 L {130} 62" class="ln" />
    {/each}
    <rect x="96" y="62" width="68" height="22" rx="3" class="b norm" /><Tex x={130} y={77} anchor="middle" tex={"\\textstyle\\sum g_i"} />
    <path d="M 164 73 h 30" class="arr" />
    <rect x="196" y="62" width="104" height="22" rx="3" class="b attn" /><text x="248" y="77" text-anchor="middle" class="m">optimizer 更新 1 次</text>
  </Figure>

{:else if name === "packing"}
  <Figure title="補空白 vs 打包" viewBox="0 0 320 116" caption="上：每個樣本補空白（灰）到同樣長度，大量計算浪費在空白上。下：把樣本接在一起塞滿一條序列，用遮罩讓每個樣本只看到自己（右邊的方塊對角）">
    {#each [[5, "var(--attn)"], [9, "var(--mlp)"], [3, "var(--emb)"]] as [n, c], r}
      {#each Array(10) as _, i}<rect x={10 + i * 13} y={8 + r * 15} width="12" height="12" rx="1" fill={i < n ? c : "var(--bg)"} stroke={i < n ? "none" : "var(--line)"} fill-opacity=".6" />{/each}
    {/each}
    <text x="150" y="30" class="m">補空白：30 格用了 17 格</text>
    {#each [[5, "var(--attn)"], [9, "var(--mlp)"], [3, "var(--emb)"]].flatMap(([n, c]) => Array(n).fill(c)) as c, i}<rect x={10 + i * 13} y="64" width="12" height="12" rx="1" fill={c} fill-opacity=".6" />{/each}
    <text x="10" y="94" class="m">打包：17 格全部有用</text>
    {#each [[0, 5, "var(--attn)"], [5, 9, "var(--mlp)"], [14, 3, "var(--emb)"]] as [s, n, c]}<rect x={250 + s * 3.4} y={50 + s * 3.4} width={n * 3.4} height={n * 3.4} fill={c} fill-opacity=".6" />{/each}
    <rect x="250" y="50" width="58" height="58" fill="none" stroke="var(--line)" />
  </Figure>

{:else if name === "sft-mask"}
  <Figure title="只對回答的部分算 loss" viewBox="0 0 320 84" caption="一筆 SFT 資料套上 chat template 之後是一串 token。系統和使用者的部分（灰）只當成輸入，不算 loss；助理回答的部分（紫）才是要學的，每個 token 都算一次 cross-entropy">
    {#each [["<|im_start|>user", 74, false], ["幫我翻譯 cat", 66, false], ["<|im_start|>assistant", 98, false], ["貓", 22, true], ["<|im_end|>", 50, true]] as [t, w, on], i}
      {@const x = [8, 84, 152, 252, 276][i]}
      <rect x={x} y="18" width={w} height="22" rx="3" class={on ? "b attn" : "b off"} /><text x={x + w / 2} y="33" text-anchor="middle" class="m">{t}</text>
    {/each}
    <text x="8" y="62" class="m">不算 loss</text><text x="252" y="62" class="m">算 loss</text>
  </Figure>

{:else if name === "rlhf"}
  <Figure title="RLHF 的流程" viewBox="0 0 320 120" caption="先用人類「A 比 B 好」的比較訓練 reward model。之後語言模型（policy）回答問題，reward model 打分數，PPO 依分數更新 policy；KL 懲罰讓它不要離原本的參考模型太遠">
    <rect x="8" y="10" width="92" height="26" rx="4" class="b emb" /><text x="54" y="27" text-anchor="middle" class="m">人類比較 A ≻ B</text>
    <path d="M 100 23 h 14" class="arr" />
    <rect x="116" y="10" width="86" height="26" rx="4" class="b norm" /><text x="159" y="27" text-anchor="middle" class="m">reward model</text>
    <rect x="8" y="66" width="76" height="26" rx="4" class="b attn" /><text x="46" y="83" text-anchor="middle" class="m">policy 回答</text>
    <path d="M 84 79 C 120 79 130 50 150 36" class="arr" />
    <rect x="200" y="66" width="56" height="26" rx="4" class="b mlp" /><text x="228" y="83" text-anchor="middle" class="m">PPO</text>
    <path d="M 186 36 C 200 50 210 56 222 66" class="arr" /><text x="214" y="52" class="m">分數</text>
    <path d="M 228 92 C 228 112 46 112 46 92" class="arr" /><text x="137" y="116" text-anchor="middle" class="m">更新 policy</text>
    <rect x="266" y="66" width="48" height="26" rx="4" class="b off" /><text x="290" y="83" text-anchor="middle" class="m">參考模型</text>
    <path d="M 266 79 h -10" class="ln dash" /><text x="290" y="60" text-anchor="middle" class="m">KL</text>
  </Figure>

{:else if name === "dpo"}
  <Figure title="好回答往上推、壞回答往下壓" viewBox="0 0 320 104" caption="同一個 prompt 有一個較好的回答 $y_w$ 和較差的 $y_l$。DPO 比較兩者相對於參考模型的機率變化：讓 $y_w$ 提高得比 $y_l$ 多，不需要 reward model 或強化學習">
    <rect x="8" y="40" width="58" height="24" rx="4" class="b emb" /><text x="37" y="56" text-anchor="middle">prompt</text>
    <path d="M 66 52 C 86 52 86 26 104 26" class="arr" /><path d="M 66 52 C 86 52 86 78 104 78" class="arr" />
    <rect x="106" y="14" width="80" height="24" rx="4" class="b" /><Tex x={146} y={30} anchor="middle" tex={"y_w"} /><text x="196" y="30" class="m">機率 ↑</text>
    <rect x="106" y="66" width="80" height="24" rx="4" class="b off" /><Tex x={146} y={82} anchor="middle" tex={"y_l"} /><text x="196" y="82" class="m">機率 ↓</text>
    <path d="M 254 40 v -26" class="arr" stroke="var(--ok)" stroke-width="2" /><path d="M 254 66 v 26" class="arr" stroke="var(--err)" stroke-width="2" />
  </Figure>

{:else if name === "grpo"}
  <Figure title="同一題答 6 次，和平均比" viewBox="0 0 320 110" caption="模型對同一題取樣 6 個回答，答對得 1 分、答錯 0 分，平均 0.5。比平均好的回答 advantage 為正（往上推），比平均差的為負（往下壓），不需要另外的 value model">
    <line x1="20" y1="70" x2="300" y2="70" class="ln" />
    <line x1="20" y1={70 - mean * 50} x2="300" y2={70 - mean * 50} stroke="var(--edge)" stroke-dasharray="4 3" /><text x="302" y={73 - mean * 50} class="m">平均</text>
    {#each rw as r, i}
      <rect x={30 + i * 44} y={70 - r * 50} width="28" height={Math.max(2, r * 50)} fill={r > mean ? "var(--ok)" : "var(--err)"} fill-opacity=".6" />
      <text x={44 + i * 44} y="86" text-anchor="middle" class="m">回答 {i + 1}</text>
      <text x={44 + i * 44} y="100" text-anchor="middle" class="m">{r > mean ? "+1" : "−1"}</text>
    {/each}
  </Figure>

{:else if name === "distill"}
  <Figure title="標準答案 vs 老師的分布" viewBox="0 0 320 104" caption="標準答案只說「墊」是對的（左）。teacher 的分布還告訴 student「床」有點可能、「地」不太可能（右），student 從這些相對關係學到更多">
    {#each [[[1, 0, 0, 0, 0], "標準答案（one-hot）"], [teach, "teacher 的分布"]] as [p, nm], k}
      <text x={20 + k * 160 + 66} y="12" text-anchor="middle" class="m">{nm}</text>
      <line x1={20 + k * 160} y1="80" x2={20 + k * 160 + 134} y2="80" class="ln" />
      {#each p as v, i}<rect x={24 + k * 160 + i * 27} y={80 - v * 60} width="20" height={v * 60} fill="var(--attn)" fill-opacity=".6" /><text x={34 + k * 160 + i * 27} y="94" text-anchor="middle">{cand[i]}</text>{/each}
    {/each}
  </Figure>

{:else if name === "scaling"}
  <Figure title="loss 隨計算量穩定下降" viewBox="0 0 320 124" caption="橫軸是訓練計算量（對數）。每條線是一個模型大小：小模型很快就飽和，大模型需要更多計算才會超越它。各條線的下緣（虛線）就是固定計算量下最好的選擇，Chinchilla 由此得出每個參數約配 20 個 token">
    <path class="arr" d="M 36 102 H 310" /><path class="arr" d="M 36 102 V 10" />
    <text x="310" y="116" text-anchor="end" class="m">計算量（FLOPs，對數）</text><text x="32" y="18" text-anchor="end" class="m">loss</text>
    {#each [[40, 60, "小"], [80, 44, "中"], [130, 30, "大"]] as [x0, fl, nm], k}
      <path d="M {x0} 18 C {x0 + 30} 60 {x0 + 60} {fl + 30} {x0 + 170} {fl + 26}" fill="none" stroke={["var(--emb)", "var(--mlp)", "var(--attn)"][k]} stroke-width="1.8" />
      <text x={x0 + 174} y={fl + 30} class="m">{nm}</text>
    {/each}
    <path d="M 60 40 L 112 64 L 170 74 L 300 70" fill="none" stroke="var(--fg)" stroke-dasharray="4 3" />
  </Figure>

{:else if name === "qk-clip"}
  <Figure title="attention logit 超過門檻就縮回去" viewBox="0 0 320 112" caption="訓練中某個 head 的最大 $q\cdot k$ 不斷變大（虛線），不處理就會讓 softmax 變成 one-hot、loss 爆掉。QK-Clip 每步檢查，超過門檻 $\tau$ 就把這個 head 的 $W_q$、$W_k$ 縮小，最大值被壓在門檻附近（實線）">
    <path class="arr" d="M 36 96 H 310" /><path class="arr" d="M 36 96 V 10" />
    <text x="310" y="108" text-anchor="end" class="m">訓練步數</text><text x="32" y="18" text-anchor="end" class="m">max logit</text>
    <polyline points={lg.map((v, i) => `${40 + i * 6.8},${96 - Math.min(v, 300) * .28}`).join(" ")} fill="none" stroke="var(--err)" stroke-dasharray="4 3" />
    <polyline points={lg.map((v, i) => `${40 + i * 6.8},${96 - Math.min(v, 100) * .28}`).join(" ")} fill="none" stroke="var(--attn)" stroke-width="2" />
    <line x1="36" y1={96 - 100 * .28} x2="310" y2={96 - 100 * .28} class="ln dash" stroke-opacity=".5" /><Tex x={312} y={70} anchor="end" muted tex={"\\tau"} />
  </Figure>

{:else if name === "aux-free"}
  <Figure title="用 bias 把負載拉平" viewBox="0 0 320 112" caption="一開始 router 偏好少數 expert（左）。每一步統計負載：過載的 expert 的 bias 調低、閒置的調高，bias 只影響「選誰」，不影響加權的分數。幾步之後各 expert 的負載接近平均（右）">
    {#each [[before, "調整前"], [after, "調整後"]] as [ld, nm], k}
      <text x={20 + k * 160 + 64} y="12" text-anchor="middle" class="m">{nm}</text>
      <line x1={20 + k * 160} y1="84" x2={20 + k * 160 + 128} y2="84" class="ln" />
      <line x1={20 + k * 160} y1={84 - .125 * 200} x2={20 + k * 160 + 128} y2={84 - .125 * 200} stroke="var(--edge)" stroke-dasharray="3 3" />
      {#each ld as v, i}<rect x={22 + k * 160 + i * 16} y={84 - v * 200} width="12" height={v * 200} fill="var(--mlp)" fill-opacity=".65" /><text x={28 + k * 160 + i * 16} y="96" text-anchor="middle" class="m">{i}</text>{/each}
    {/each}
    <text x="160" y="110" text-anchor="middle" class="m">虛線：平均負載</text>
  </Figure>
{/if}
