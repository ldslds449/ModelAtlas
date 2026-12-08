<!-- 生成方式：自回歸、diffusion LM、looped transformer、推理（思考）模型 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
  const words = ["貓", "坐", "在", "墊", "子", "上"];
  // diffusion：每一步哪些位置已經填好（依把握程度先填）
  const order = [2, 0, 3, 5, 1, 4], filled = s => new Set(s > 0 ? order.slice(0, s * 2) : []);
</script>

{#if name === "gen-ar"}
  <Figure title="自回歸：一次一個 token" viewBox="0 0 320 120" caption="每一步模型讀入目前為止的所有 token，只預測下一個，接到最後面再進行下一步。產生 6 個 token 就要跑 6 次模型；KV cache 讓前面的部分不用重算">
    {#each [1, 2, 3, 4] as s}
      <text x="8" y={22 + (s - 1) * 26} class="m">第 {s} 步</text>
      {#each words.slice(0, s) as w, i}
        <rect x={52 + i * 30} y={10 + (s - 1) * 26} width="26" height="18" rx="3" class={i === s - 1 ? "b attn" : "b"} />
        <text x={65 + i * 30} y={23 + (s - 1) * 26} text-anchor="middle">{w}</text>
      {/each}
      <text x={56 + s * 30} y={23 + (s - 1) * 26} class="m">← 新產生</text>
    {/each}
  </Figure>

{:else if name === "gen-diffusion"}
  <Figure title="Diffusion LM：從全部遮住開始，每步填好幾個" viewBox="0 0 320 120" caption="一開始 6 個位置都是 [MASK]。每一步模型同時猜所有空格，只留下最有把握的 2 個（紫），其他的下一步再猜。3 步就填完 6 個 token，而且填的順序不一定從左到右">
    {#each [0, 1, 2, 3] as s}
      <text x="8" y={22 + s * 26} class="m">{s ? `第 ${s} 步` : "開始"}</text>
      {#each words as w, i}
        {@const f = filled(s).has(i)}
        {@const nw = f && !filled(s - 1).has(i)}
        <rect x={52 + i * 30} y={10 + s * 26} width="26" height="18" rx="3" class={nw ? "b attn" : f ? "b" : "b off"} />
        <text x={65 + i * 30} y={23 + s * 26} text-anchor="middle" class={f ? "" : "m"}>{f ? w : "?"}</text>
      {/each}
    {/each}
    <text x="240" y="62" class="m">雙向 attention</text><text x="240" y="76" class="m">每步看整句</text>
  </Figure>

{:else if name === "looped"}
  <Figure title="同一組 layer 反覆執行" viewBox="0 0 320 110" caption="前段（prelude）把輸入轉成內部表示，核心區塊 $R$ 用同一組權重重複跑 $r$ 圈，每圈都讀上一圈的輸出（和原始輸入 $e$），最後由後段（coda）輸出。難的問題可以多跑幾圈，參數量不變">
    <rect x="8" y="42" width="40" height="26" rx="4" class="b emb" /><text x="28" y="59" text-anchor="middle" class="m">輸入</text>
    <path d="M 48 55 h 12" class="arr" />
    <rect x="62" y="40" width="56" height="30" rx="4" class="b" /><text x="90" y="59" text-anchor="middle">prelude</text>
    <path d="M 118 55 h 14" class="arr" />
    <rect x="134" y="36" width="72" height="38" rx="5" class="b attn" stroke-width="1.6" /><text x="170" y="53" text-anchor="middle">核心區塊 R</text><text x="170" y="67" text-anchor="middle" class="m">同一組權重</text>
    <path d="M 196 36 C 214 8 126 8 144 36" class="arr" /><Tex x={170} y={14} anchor="middle" tex={"\\times\\, r"} />
    <path d="M 206 55 h 14" class="arr" />
    <rect x="222" y="40" width="50" height="30" rx="4" class="b" /><text x="247" y="59" text-anchor="middle">coda</text>
    <path d="M 272 55 h 12" class="arr" /><text x="288" y="59" class="m">輸出</text>
    <text x="170" y="96" text-anchor="middle" class="m">簡單的題 r = 4，難的題 r = 32</text>
  </Figure>

{:else if name === "reasoning"}
  <Figure title="先想再答：思考越長，正確率越高" viewBox="0 0 320 120" caption="推理模型在最終答案前先產生一段思考（嘗試、檢查、修正）。允許的思考 token 越多，數學和程式題的正確率通常越高，但延遲和成本也跟著增加（示意）">
    <rect x="8" y="12" width="150" height="18" rx="3" class="b norm" /><text x="83" y="25" text-anchor="middle" class="m">&lt;think&gt; 試試看…不對，改成… &lt;/think&gt;</text>
    <rect x="162" y="12" width="40" height="18" rx="3" class="b attn" /><text x="182" y="25" text-anchor="middle" class="m">答案</text>
    <path class="arr" d="M 40 104 H 300" /><path class="arr" d="M 40 104 V 38" />
    <text x="300" y="116" text-anchor="end" class="m">思考 token 數（對數）</text>
    <text x="36" y="46" text-anchor="end" class="m">正確率</text>
    <path d="M 44 96 C 100 90 140 64 190 56 S 270 46 296 44" fill="none" stroke="var(--attn)" stroke-width="2" />
  </Figure>
{/if}
