<!-- Gated DeltaProduct：一個 token 同時帶來兩個改動時，更新 1 次和更新 2 次的差別 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
{#snippet memo(x, y, a, b, badB = false)}
  <rect class="b mlp" {x} {y} width="66" height="17" rx="3" /><text x={x + 33} y={y + 12.5} text-anchor="middle">早班 {a}</text>
  <rect class={"b " + (badB ? "off" : "mlp")} {x} y={y + 19} width="66" height="17" rx="3" /><text x={x + 33} y={y + 31.5} text-anchor="middle">晚班 {b}</text>
{/snippet}
{#snippet write(x, y, n, text)}
  <rect class="b attn" {x} {y} width="72" height="22" rx="4" /><text x={x + 36} y={y + 15} text-anchor="middle">{text}</text>
  <Tex x={x + 36} y={y - 5} anchor="middle" muted tex={`k_${n},\\ v_${n},\\ \\beta_${n}`} />
{/snippet}
<Figure viewBox="0 0 352 160" title="一個 token 改好幾個地方"
  caption={"讀到「早班和晚班對調」時，記憶裡有兩筆要改。每個 token 只更新 1 次，就只能改一個 key；更新 $n$ 次則有 $n$ 組 $k,v,\\beta$，依序各改一個 key。這是簡化的例子，實際的 key 是模型自己學的方向"}>
  <text x="4" y="12">更新 1 次</text><text x="60" y="12" class="m">Gated DeltaNet</text>
  {@render memo(4, 24, "小明", "小美")}
  <path class="arr" d="M 70 42 H 88" />
  {@render write(88, 31, 1, "早班 ← 小美")}
  <path class="arr" d="M 160 42 H 262" />
  {@render memo(262, 24, "小美", "小美", true)}
  <text x="295" y="73" text-anchor="middle" class="m">✗ 晚班沒改到</text>

  <text x="4" y="94">更新 2 次</text><text x="60" y="94" class="m">Gated DeltaProduct</text>
  {@render memo(4, 106, "小明", "小美")}
  <path class="arr" d="M 70 124 H 88" />
  {@render write(88, 113, 1, "早班 ← 小美")}
  <path class="arr" d="M 160 124 H 174" />
  {@render write(174, 113, 2, "晚班 ← 小明")}
  <path class="arr" d="M 246 124 H 262" />
  {@render memo(262, 106, "小美", "小明")}
  <text x="295" y="155" text-anchor="middle" class="m">✓ 兩筆都對</text>
</Figure>
