<!-- Block-pooled lightning indexer（GLM-5.3-Flash 的 index_kpool）：每 4 個 token 的索引 key 加權平均成 1 個；選組再展開成 token -->
<script>
  import Figure from "./Figure.svelte";
  let { name } = $props();
  const P = 4, N = 14;                       // 每組 4 個，共 14 個 token（3 組 + 2 個還沒湊滿的尾巴）
  const groups = Math.floor(N / P);
  const w = [[.1, .2, .6, .1], [.3, .3, .2, .2], [.05, .1, .15, .7]];   // 組內權重（示意）
  const score = [.2, .9, .6];                // query 對每一組的分數（示意）
  const picked = new Set([1, 2]);            // top-2 組
  const X0 = 14, CW = 20;
  const cx = i => X0 + i * CW + Math.floor(i / P) * 4;
</script>

{#if name === "kpool-pool"}
  <Figure title="每 4 個 token 併成 1 個索引 key" viewBox="0 0 320 150"
    caption="索引器原本要替每個舊 token 存一個 key、每次都全部打分。Block-pooled 版本把每 4 個相鄰 token 的 key 加權平均成 1 個：權重來自每個 token 自己的 gate，再加上「組內第幾個」的位置 bias，做 softmax（長條越高權重越大）。要存、要打分的 key 都變成 1/4。最後還沒湊滿 4 個的 token 先留著，等湊滿再併">
    {#each Array(N) as _, i}
      {@const g = Math.floor(i / P)}
      <rect x={cx(i)} y="18" width={CW - 3} height="16" rx="2" class={g < groups ? "b attn" : "b off"} />
      <text x={cx(i) + (CW - 3) / 2} y="30" text-anchor="middle" class="m">{i + 1}</text>
      {#if g < groups}
        <rect x={cx(i) + 3} y={70 - 30 * w[g][i % P]} width={CW - 9} height={30 * w[g][i % P]} rx="1" class="mlp" />
      {/if}
    {/each}
    <text x="4" y="12" class="m">索引 key（每個 token 一個）</text>
    <text x="4" y="48" class="m">組內權重 softmax(gate + 位置 bias)</text>
    {#each Array(groups) as _, g}
      {@const mid = cx(g * P) + (P * CW - 3) / 2}
      <path class="arr" d="M {mid} 74 V 96" />
      <rect x={mid - 30} y="98" width="60" height="18" rx="3" class="b emb" />
      <text x={mid} y="111" text-anchor="middle" class="m">k̄{g + 1}：{g * P + 1}–{g * P + P}</text>
    {/each}
    <text x={cx(groups * P) + CW - 2} y="111" text-anchor="middle" class="m">尾巴</text>
    <text x="4" y="138" class="m">14 個 token → 3 個 pooled key + 2 個還沒併的尾巴</text>
  </Figure>

{:else if name === "kpool-select"}
  <Figure title="對組打分，選中的組整組展開" viewBox="0 0 320 150"
    caption="新的 query 只對 pooled key 打分（每個 head 算 ReLU(q·k̄)，再用權重加總），選出分數最高的幾組，再把每一組展開回原本的 4 個 token，交給主 attention 讀完整的 KV。還沒湊滿的尾巴不打分，直接加選，所以最近的 token 一定看得到。GLM-5.3-Flash 一次選 512 組 = 2048 個 token">
    <text x="4" y="12" class="m">query 對每一組的分數</text>
    {#each score as s, g}
      <rect x={20 + g * 70} y="20" width="56" height="12" rx="2" class="b off" />
      <rect x={20 + g * 70} y="20" width={56 * s} height="12" rx="2" class={picked.has(g) ? "mlp" : "attn"} />
      <text x={48 + g * 70} y="46" text-anchor="middle" class="m">k̄{g + 1} · {s.toFixed(1)}{picked.has(g) ? " ✓" : ""}</text>
    {/each}
    <rect x="230" y="20" width="56" height="12" rx="2" class="b emb" />
    <text x="258" y="46" text-anchor="middle" class="m">尾巴：直接選</text>

    <text x="4" y="70" class="m">主 attention 讀的 token</text>
    {#each Array(N) as _, i}
      {@const g = Math.floor(i / P)}
      {@const on = g >= groups || picked.has(g)}
      <rect x={cx(i)} y="78" width={CW - 3} height="16" rx="2" class={on ? "b mlp" : "b off"} />
      <text x={cx(i) + (CW - 3) / 2} y="90" text-anchor="middle" class="m">{i + 1}</text>
    {/each}
    <text x="4" y="118" class="m">選 top-2 組 → 8 個 token，加上尾巴 2 個</text>
    <text x="4" y="134" class="m">打分次數：14 → 3（每 4 個 token 只算 1 次）</text>
  </Figure>
{/if}
