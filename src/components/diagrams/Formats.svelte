<!-- 儲存精度（FP32 / BF16 / FP16 / INT / FP4）和模型檔案格式（safetensors、pickle、GGUF、ONNX、TensorRT engine） -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const A = "var(--attn)", M = "var(--mlp)", E = "var(--emb)";
  const mix = (c, p) => `color-mix(in srgb, ${c} ${p}%, var(--bg))`;

  // ── 位元配置：[名稱, 符號, 指數, 尾數, 整數位元, 最大值, 7B 大小] ──
  const DT = [
    ["FP32", 1, 8, 23, 0, "3.4×10³⁸", "28 GB"], ["BF16", 1, 8, 7, 0, "3.4×10³⁸", "14 GB"], ["FP16", 1, 5, 10, 0, "65504", "14 GB"],
    ["FP8 E4M3", 1, 4, 3, 0, "448", "7 GB"], ["FP8 E5M2", 1, 5, 2, 0, "57344", "7 GB"],
    ["INT8", 0, 0, 0, 8, "127 × s", "7 GB"], ["INT4", 0, 0, 0, 4, "7 × s", "3.5 GB"], ["FP4 E2M1", 1, 2, 1, 0, "6 × s", "3.5 GB"],
  ];
  const bitFill = (d, b) => d[4] ? mix(E, 70) : b < d[1] ? "var(--edge)" : b < d[1] + d[2] ? A : M;

  // ── 範圍（以 10 為底的指數）：[名稱, 最小 subnormal, 最小 normal, 最大] ──
  const RG = [["FP32", -45, -38, 38.5], ["BF16", -40, -38, 38.5], ["FP16", -7.2, -4.2, 4.8], ["FP8 E4M3", -2.7, -1.8, 2.65]];
  const ex = e => 76 + (e + 45) * 2.6;

  // ── INT4 vs FP4 ──
  const vx = v => 170 + v * 17;
  const FP4V = [0, .5, 1, 1.5, 2, 3, 4, 6].flatMap(v => v ? [v, -v] : [0]);

  // ── 檔案格式：每一段 [標籤, 高度, 種類] ──
  const KIND = { meta: mix(E, 35), code: mix("var(--err)", 30), data: mix(M, 45), graph: mix(A, 30), kernel: mix(A, 55) };
  const FILES = {
    safetensors: { t: "safetensors", sub: "只有資料，可以 mmap", parts: [["長度", 8, "meta"], ["JSON header", 16, "meta"], ["tensor", 13, "data"], ["tensor", 13, "data"], ["tensor", 13, "data"]] },
    pickle: { t: "PyTorch .bin", sub: "載入時會執行指令", parts: [["pickle 指令", 22, "code"], ["tensor", 13, "data"], ["tensor", 13, "data"], ["tensor", 13, "data"]] },
    gguf: { t: "GGUF", sub: "一個檔案就能執行", parts: [["magic", 8, "meta"], ["metadata", 13, "meta"], ["tensor 資訊", 9, "meta"], ["Q4_K", 11, "data"], ["Q6_K", 11, "data"], ["Q4_K", 11, "data"]] },
    onnx: { t: "ONNX", sub: "存計算圖，跨執行環境", parts: [["計算圖", 26, "graph"], ["權重", 18, "data"], ["權重", 17, "data"]] },
    trt: { t: "TensorRT engine", sub: "綁定 GPU 型號", parts: [["已編譯的 kernel", 26, "kernel"], ["權重", 18, "data"], ["權重", 17, "data"]] },
  };
  const stack = parts => { let y = 0; return parts.map(([l, h, k]) => { const o = { l, h, k, y }; y += h; return o; }); };
  const total = parts => parts.reduce((a, p) => a + p[1], 0);
</script>

{#snippet file(x, y, w, f, scale = 1)}
  {#each stack(f.parts) as p}
    <rect {x} y={y + p.y * scale} width={w} height={p.h * scale - 1} rx="2" fill={KIND[p.k]} stroke="var(--edge)" stroke-width=".5" />
    <text x={x + w / 2} y={y + (p.y + p.h / 2) * scale + 3.2} text-anchor="middle" class="m" style:font-size={p.h * scale < 12 ? "7px" : null}>{p.l}</text>
  {/each}
{/snippet}
{#snippet sw(x, y, fill, label)}
  <rect {x} y={y - 9} width="10" height="10" rx="2" {fill} /><text x={x + 15} {y} class="m">{label}</text>
{/snippet}

{#if name === "cmp-dtypes"}
  <Figure tall viewBox="0 0 480 196" caption="每一格是一個位元，照比例畫。灰色是符號，紫色是指數（決定範圍），橘色是尾數（決定精度），藍色是整數。BF16 和 FP32 的指數一樣多，所以範圍一樣大；FP16 尾數較多但範圍小。8 位以下的格式（和整數格式）一定要搭配 scale（s），7B 的大小不含 scale">
    <text x="84" y="12" class="m">位元配置</text><text x="372" y="12" class="m">最大值</text><text x="440" y="12" class="m">7B 權重</text>
    {#each DT as d, r}
      {@const y = 20 + r * 19}
      <text x="8" y={y + 10} class="m">{d[0]}</text>
      {#each Array(d[1] + d[2] + d[3] + d[4]) as _, b}<rect x={84 + b * 8.4} {y} width="7.6" height="12" rx="1" fill={bitFill(d, b)} fill-opacity=".8" />{/each}
      <text x="372" y={y + 10} class="m">{d[5]}</text><text x="440" y={y + 10} class="m">{d[6]}</text>
    {/each}
    {@render sw(84, 190, "var(--edge)", "符號")}
    {@render sw(140, 190, A, "指數")}
    {@render sw(196, 190, M, "尾數")}
    {@render sw(252, 190, mix(E, 70), "整數")}
  </Figure>

{:else if name === "dtype-range"}
  <Figure title="能表示的數字範圍（對數刻度）" viewBox="0 0 320 132" caption="實線是一般的範圍，淡色延伸是精度越來越差的 subnormal。FP32 和 BF16 的範圍一樣大；FP16 最大只到 65504，太小的梯度（例如 $10^{-8}$）會變成 0、太大的值會溢位，所以 FP16 訓練要 loss scaling。FP8 的範圍更小，要靠 scale 把數字搬到可以表示的區間">
    {#each RG as [nm, sub, lo, hi], r}
      {@const y = 16 + r * 22}
      <text x="8" y={y + 8} class="m">{nm}</text>
      <rect x={ex(sub)} {y} width={ex(lo) - ex(sub)} height="10" rx="2" fill={A} fill-opacity=".25" />
      <rect x={ex(lo)} {y} width={ex(hi) - ex(lo)} height="10" rx="2" fill={A} fill-opacity=".8" />
    {/each}
    <line x1="76" y1="106" x2="302" y2="106" stroke="var(--line)" />
    {#each [-40, -20, 0, 20, 38] as e}<line x1={ex(e)} y1="104" x2={ex(e)} y2="108" stroke="var(--edge)" /><text x={ex(e)} y="118" text-anchor="middle" class="m" style:font-size="7px">{e === 0 ? "1" : `10^${e}`}</text>{/each}
    {#each [[-8, "小梯度"], [5, "大的值"]] as [e, l]}<line x1={ex(e)} y1="12" x2={ex(e)} y2="104" stroke={M} stroke-dasharray="2 2" /><text x={ex(e)} y="128" text-anchor="middle" class="m" style:font-size="7px" fill={M}>{l}</text>{/each}
  </Figure>

{:else if name === "bf16-trunc"}
  <Figure title="BF16 = FP32 截掉後 16 位" viewBox="0 0 320 120" caption="BF16 保留 FP32 的符號和 8 位指數，只把尾數從 23 位砍到 7 位，所以範圍不變、精度變差。FP16 同樣 16 位，但指數只有 5 位、尾數 10 位。以 0.1 為例：三者存起來的值分別是 0.100000001、0.100098 和 0.099976">
    {#each [["FP32", 1, 8, 23, "0.1 → 0.100000001"], ["BF16", 1, 8, 7, "0.1 → 0.100098"], ["FP16", 1, 5, 10, "0.1 → 0.099976"]] as [nm, sg, e, m, v], r}
      {@const y = 10 + r * 34}
      <text x="4" y={y + 9} class="m">{nm}</text>
      {#each Array(32) as _, b}
        {#if b < sg + e + m}<rect x={36 + b * 8.4} {y} width="7.6" height="12" rx="1" fill={b < sg ? "var(--edge)" : b < sg + e ? A : M} fill-opacity=".8" />
        {:else}<rect x={36 + b * 8.4} {y} width="7.6" height="12" rx="1" fill="none" stroke="var(--line)" stroke-dasharray="1.5 1.5" />{/if}
      {/each}
      <text x="36" y={y + 23} class="m" style:font-size="7px">{v}</text>
    {/each}
    <text x="238" y="67" text-anchor="middle" class="m" style:font-size="7px">截掉</text>
  </Figure>

{:else if name === "int-vs-fp"}
  <Figure title="同樣 4 bit：INT4 等距，FP4 集中在 0 附近" viewBox="0 0 320 96" caption="INT4 的 16 個值等距排列（−8 到 7）；FP4（E2M1）的值是 ±0、0.5、1、1.5、2、3、4、6，靠近 0 比較密。權重大多很小、少數很大，FP4 的分布比較符合。兩者都要乘上每組的 scale 才是實際的權重">
    {#each [["INT4", [...Array(16).keys()].map(k => k - 8), E], ["FP4", FP4V, M]] as [nm, vs, c], r}
      {@const y = 26 + r * 32}
      <text x="8" y={y + 3} class="m">{nm}</text>
      <line x1="30" y1={y} x2="300" y2={y} stroke="var(--line)" />
      {#each vs as v}<circle cx={vx(v)} cy={y} r="3.2" fill={c} />{/each}
    {/each}
    {#each [-8, -4, 0, 4, 6] as v}<text x={vx(v)} y="88" text-anchor="middle" class="m" style:font-size="7px">{v}</text>{/each}
  </Figure>

{:else if name === "cmp-model-formats"}
  <Figure tall viewBox="0 0 480 150" caption="同樣是存權重，檔案裡另外放的東西不同：safetensors 只有一段 JSON 目錄；PyTorch 的 pickle 檔包含載入時會執行的指令；GGUF 把架構、tokenizer 和量化資訊都放進 metadata；ONNX 存整張計算圖；TensorRT engine 存的是已經為特定 GPU 編譯好的 kernel">
    {#each Object.values(FILES) as f, k}
      {@const x = k * 96}
      <rect x={x + 2} y="2" width="92" height="128" rx="6" fill="none" stroke="var(--line)" />
      <text x={x + 48} y="17" text-anchor="middle" font-weight="600">{f.t}</text>
      {@render file(x + 12, 26 + (66 - total(f.parts)) / 2, 72, f, 1.25)}
      <text x={x + 48} y="122" text-anchor="middle" class="m">{f.sub}</text>
    {/each}
    {@render sw(4, 146, KIND.data, "tensor 資料")}
    {@render sw(84, 146, KIND.meta, "目錄、metadata")}
    {@render sw(184, 146, KIND.code, "會執行的指令")}
    {@render sw(274, 146, KIND.graph, "計算圖")}
    {@render sw(344, 146, KIND.kernel, "編譯好的 kernel")}
  </Figure>

{:else if name === "fmt-safetensors"}
  <Figure title="開頭是目錄，後面是原始資料" viewBox="0 0 320 120" caption="JSON header 記錄每個 tensor 的名稱、dtype、shape 和在檔案裡的位置。程式只要讀 header，就能直接 mmap 需要的那段資料，不用讀整個檔案，也不會執行任何程式碼">
    {@render file(16, 12, 120, FILES.safetensors, 1.5)}
    <text x="150" y="36" class="m mono" style:font-size="7px">"…layers.0.q_proj.weight":</text>
    <text x="156" y="47" class="m mono" style:font-size="7px">dtype BF16, shape [4096, 4096],</text>
    <text x="156" y="58" class="m mono" style:font-size="7px">offsets [0, 33554432]</text>
    <path d="M 136 80 C 170 80 180 92 214 92" class="arr" />
    <rect x="216" y="82" width="90" height="20" rx="3" class="b attn" /><text x="261" y="95.5" text-anchor="middle" class="m">mmap：只讀這一段</text>
  </Figure>

{:else if name === "fmt-pickle"}
  <Figure title="載入時會照著 pickle 的指令執行" viewBox="0 0 320 120" caption="pickle 的指令可以呼叫任意的 Python 函式，用來重建 state_dict，也可能被拿來執行惡意程式碼。PyTorch 2.6 之後 torch.load 預設 weights_only=True，只允許安全的型別">
    {@render file(16, 12, 120, FILES.pickle, 1.5)}
    <path d="M 136 28 H 168" class="arr" />
    <rect x="170" y="16" width="134" height="24" rx="3" fill={KIND.code} stroke="var(--err)" /><text x="237" y="31.5" text-anchor="middle" class="m">Python 執行這些指令</text>
    <text x="170" y="60" class="m">正常：重建 state_dict</text>
    <text x="170" y="76" class="m" fill="var(--err)">惡意：任意程式碼</text>
    <text x="170" y="98" class="m" style:font-size="7px">weights_only=True 只允許 tensor 等型別</text>
  </Figure>

{:else if name === "fmt-gguf"}
  <Figure title="一個檔案裡有設定、詞表和量化後的權重" viewBox="0 0 320 120" caption="metadata 裡有架構名稱、層數、head 數、RoPE 設定、完整的 tokenizer 詞表和 chat template。每個 tensor 可以用不同的量化類型，資料對齊後可以直接 mmap">
    {@render file(16, 10, 120, FILES.gguf, 1.6)}
    <text x="150" y="30" class="m mono" style:font-size="7px">general.architecture = llama</text>
    <text x="150" y="41" class="m mono" style:font-size="7px">llama.block_count = 32</text>
    <text x="150" y="52" class="m mono" style:font-size="7px">tokenizer.ggml.tokens = […]</text>
    <path d="M 136 34 H 146" class="ln" />
    <text x="150" y="80" class="m">每個 tensor 各自選類型</text>
    <text x="150" y="94" class="m">例：attention 用 Q6_K，FFN 用 Q4_K</text>
  </Figure>

{:else if name === "fmt-onnx"}
  <Figure title="權重之外還存了整張計算圖" viewBox="0 0 320 120" caption="ONNX 記錄每個運算和它們怎麼連接，執行時不需要原本的 Python 程式碼。權重存在 initializer 裡；超過 2 GB 時另外存成外部資料檔">
    {@render file(16, 12, 120, FILES.onnx, 1.5)}
    {#each [["MatMul", 154], ["Add", 210], ["Softmax", 258]] as [op, x], k}
      <rect x={x} y="22" width={op.length * 5 + 12} height="16" rx="3" class="b attn" /><text x={x + (op.length * 5 + 12) / 2} y="33.5" text-anchor="middle" class="m" style:font-size="7px">{op}</text>
      {#if k}<path d="M {x - 14} 30 H {x - 2}" class="arr" />{/if}
    {/each}
    <path d="M 136 30 H 150" class="ln dash" />
    <text x="154" y="66" class="m">ONNX Runtime、瀏覽器、手機</text>
    <text x="154" y="80" class="m">都能照著這張圖執行</text>
  </Figure>

{:else if name === "fmt-trt"}
  <Figure title="為一種 GPU 編譯好的模型" viewBox="0 0 320 120" caption="TensorRT 在目標 GPU 上測試後挑出最快的 kernel、融合運算、決定每個 tensor 的精度，再存成 engine。載入後直接執行，但換不同型號的 GPU 或 TensorRT 版本要重新編譯">
    {@render file(16, 12, 120, FILES.trt, 1.5)}
    <path d="M 136 30 H 168" class="arr" />
    <rect x="170" y="18" width="62" height="24" rx="3" class="b attn" /><text x="201" y="33.5" text-anchor="middle" class="m">H100 ✓</text>
    <rect x="240" y="18" width="66" height="24" rx="3" class="b off" /><text x="273" y="33.5" text-anchor="middle" class="m">其他 GPU ✗</text>
    <text x="170" y="66" class="m">換 GPU、換 TensorRT 版本</text>
    <text x="170" y="80" class="m">都要重新編譯</text>
  </Figure>
{/if}
