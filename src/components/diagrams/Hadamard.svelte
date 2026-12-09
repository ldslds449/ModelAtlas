<!-- Hadamard rotation：把 outlier 分散到所有通道再量化；權重乘上轉置抵銷 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  // 8 維的 Hadamard 矩陣（Sylvester 構造），乘上 1/√8 變成正交矩陣
  const had = n => n === 1 ? [[1]] : (h => [...h.map(r => [...r, ...r]), ...h.map(r => [...r, ...r.map(v => -v)])])(had(n / 2));
  const H8 = had(8), H4 = had(4);
  const rot = v => H8.map(r => r.reduce((s, h, i) => s + h * v[i], 0) / Math.sqrt(8));
  // INT4 對稱量化：刻度間距 = 最大絕對值 / 7
  const step = v => Math.max(...v.map(Math.abs)) / 7;
  const q4 = v => { const d = step(v); return v.map(a => Math.round(a / d) * d); };
  const rms = (a, b) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length);
  const x = [0.4, -0.3, 0.5, 6.0, -0.2, 0.3, -0.5, 0.2];
  const y = rot(x), back = rot(q4(y));   // H 對稱且正交，再乘一次就轉回來
  const panels = [
    { x0: 16, t: "原本的 activation", v: x, d: step(x), err: rms(x, q4(x)), cls: "attn" },
    { x0: 172, t: "乘上 Hadamard 之後", v: y, d: step(y), err: rms(x, back), cls: "norm" },
  ];
  const BASE = 78, K = 7.5;
</script>

{#if name === "hadamard-spread"}
  <Figure title="一個 outlier 撐大刻度，旋轉後平均分給每個通道" viewBox="0 0 320 160"
    caption={"左：8 個通道裡有一個 6.0，INT4 的刻度間距被它撐到 0.86，其他 0.2–0.5 的小值全被捨成 0。右：乘上 $H$ 之後，6.0 被平均分到 8 個通道，最大值降到約 2.4，刻度間距變成 0.34。量化完再乘 $H^\\top$ 轉回來，誤差只剩約三分之一"}>
    {#each panels as p}
      <text x={p.x0 + 66} y="12" text-anchor="middle">{p.t}</text>
      <line x1={p.x0} y1={BASE} x2={p.x0 + 132} y2={BASE} class="ln" stroke-opacity=".5" />
      {#each p.v as v, i}
        <rect x={p.x0 + 4 + i * 16} y={v > 0 ? BASE - v * K : BASE} width="12" height={Math.max(Math.abs(v) * K, .8)} rx="1.5" class={p.cls} />
      {/each}
      <!-- INT4 的第一格刻度：比它小一半的值會被捨成 0 -->
      {#each [-1, 1] as sgn}
        <line x1={p.x0} y1={BASE - sgn * p.d * K} x2={p.x0 + 132} y2={BASE - sgn * p.d * K} class="ln dash" stroke-opacity=".7" />
      {/each}
      <text x={p.x0 + 66} y="118" text-anchor="middle" class="m">INT4 刻度間距 {p.d.toFixed(2)}</text>
      <text x={p.x0 + 66} y="134" text-anchor="middle" class="m">{p.x0 < 100 ? "量化誤差" : "量化、轉回來後誤差"} {p.err.toFixed(2)}</text>
    {/each}
    <text x={16 + 4 + 3 * 16 + 6} y={BASE - 6 * K - 4} text-anchor="middle" class="m">6.0</text>
    <path class="arr" d="M 150 62 H 168" />
    <Tex x={159} y={56} anchor="middle" tex={"\\times H"} />
    <text x="160" y="152" text-anchor="middle" class="m">虛線：第一格刻度（±間距），一半以內的值都會變成 0</text>
  </Figure>

{:else if name === "hadamard-flow"}
  <Figure title="兩邊各轉一次，相乘的結果不變" viewBox="0 0 320 150"
    caption={"$H$ 是正交矩陣（$HH^\\top=I$），所以 $XW=(XH)(H^\\top W)$。權重那半邊 $H^\\top W$ 事先算好再量化，推論時不用另外算；activation 這邊乘 $H$，大多可以併進前一層的權重，只有少數位置（例如 down_proj 前）要在推論時用快速 Hadamard 轉換算。右邊是 4×4 的 Hadamard 矩陣：每格只有 +1 或 −1（再乘 $1/2$）"}>
    <rect x="8" y="18" width="46" height="24" rx="3" class="b attn" /><Tex x={31} y={35} anchor="middle" tex={"X"} />
    <path class="arr" d="M 54 30 H 70" />
    <rect x="72" y="18" width="46" height="24" rx="3" class="b norm" /><Tex x={95} y={35} anchor="middle" tex={"XH"} />
    <path class="arr" d="M 118 30 H 134" />
    <rect x="136" y="18" width="38" height="24" rx="3" class="b" /><text x="155" y="34" text-anchor="middle" class="m">INT4</text>
    <text x="63" y="12" text-anchor="middle" class="m">推論時</text>

    <rect x="8" y="72" width="46" height="24" rx="3" class="b mlp" /><Tex x={31} y={89} anchor="middle" tex={"W"} />
    <path class="arr" d="M 54 84 H 70" />
    <rect x="72" y="72" width="46" height="24" rx="3" class="b norm" /><Tex x={95} y={89} anchor="middle" tex={"H^{\\top}W"} />
    <path class="arr" d="M 118 84 H 134" />
    <rect x="136" y="72" width="38" height="24" rx="3" class="b" /><text x="155" y="88" text-anchor="middle" class="m">INT4</text>
    <text x="63" y="112" text-anchor="middle" class="m">事先算好、存起來</text>

    <path class="arr" d="M 174 30 C 186 30 186 52 196 56" /><path class="arr" d="M 174 84 C 186 84 186 62 196 58" />
    <circle cx="204" cy="57" r="8" class="b" /><text x="204" y="61" text-anchor="middle">×</text>
    <Tex x={155} y={134} anchor="middle" tex={"(XH)(H^{\\top}W)=XW"} />

    {#each H4 as row, r}{#each row as v, c}
      <rect x={240 + c * 17} y={22 + r * 17} width="16" height="16" rx="1.5" class={v > 0 ? "emb" : "attn"} fill-opacity={v > 0 ? .35 : .8} />
      <text x={248 + c * 17} y={34 + r * 17} text-anchor="middle" class="m">{v > 0 ? "+" : "−"}</text>
    {/each}{/each}
    <Tex x={274} y={110} anchor="middle" tex={"H_4\\times\\tfrac12"} />
    <text x="274" y="128" text-anchor="middle" class="m">只有 ±1，不用存</text>
  </Figure>

{:else if name === "hadamard-where"}
  <Figure title="哪些旋轉可以學，哪些只能用固定的 Hadamard" viewBox="0 0 320 164"
    caption={"SpinQuant 在一層裡放 4 個旋轉。$R_1$（整條 residual stream）和 $R_2$（每個 head 的 v_proj → o_proj）可以事先乘進權重，推論時不花時間，所以用資料學出來。$R_3$（KV cache 前）和 $R_4$（down_proj 前）在推論時才算，只能用有快速演算法的固定 Hadamard。QuaRot 則全部用隨機 Hadamard，不學"}>
    {#snippet box(x, y, w, label)}<rect {x} {y} width={w} height="20" rx="3" class="b" /><text x={x + w / 2} y={y + 14} text-anchor="middle" class="m">{label}</text>{/snippet}
    {#snippet rt(x, y, tex, learned)}<rect {x} {y} width="26" height="20" rx="3" class={learned ? "b emb" : "b norm"} /><Tex x={x + 13} y={y + 15} anchor="middle" tex={tex} />{/snippet}
    <text x="8" y="14" class="m">residual stream</text>
    <path class="arr" d="M 8 26 H 236" />
    {@render rt(244, 16, "R_1", true)}
    <text x="274" y="30" class="m">讀寫都轉</text>
    {#each [[8, 46, 56, "q/k/v_proj"], [74, 46, 34, "RoPE"], [152, 46, 52, "KV cache"], [248, 46, 56, "o_proj"], [8, 84, 56, "gate/up"], [74, 84, 34, "SiLU ×"], [152, 84, 60, "down_proj"]] as [x, y, w, l]}
      {@render box(x, y, w, l)}
    {/each}
    {@render rt(118, 46, "R_3", false)}
    {@render rt(214, 46, "R_2", true)}
    {@render rt(118, 84, "R_4", false)}
    {#each [[64, 56], [108, 56], [144, 56], [204, 56], [240, 56], [64, 94], [108, 94], [144, 94]] as [x, y]}
      <path class="arr" d={`M ${x} ${y} H ${x + 8}`} />
    {/each}
    <rect x="8" y="118" width="12" height="12" rx="2" class="b emb" /><text x="26" y="128" class="m">學出來（SpinQuant），事先乘進權重</text>
    <rect x="8" y="138" width="12" height="12" rx="2" class="b norm" /><text x="26" y="148" class="m">固定 Hadamard，推論時用快速轉換算</text>
  </Figure>
{/if}
