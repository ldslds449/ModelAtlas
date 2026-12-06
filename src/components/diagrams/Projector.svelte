<!-- multi-modal projector：視覺 token 轉成 LLM 的維度，和文字 token 排在一起 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 320 112" caption={"視覺編碼器的輸出（$D_{vis}$ 維）經過小 MLP 變成語言模型的維度 $D$，再插進文字 token 之間"}>
  {#each Array(4) as _, i}<rect x={8 + i * 18} y="20" width="15" height="28" rx="2" class="b attn" />{/each}
  <text x="42" y="14" text-anchor="middle" class="m">影像 token</text><Tex x={42} y={62} anchor="middle" muted tex={"D_{vis}"} />
  <path class="arr" d="M 82 34 H 98" /><rect class="b mlp" x="98" y="22" width="52" height="24" rx="5" /><text x="124" y="38" text-anchor="middle">MLP</text>
  <path class="arr" d="M 150 34 H 166" />
  {#each Array(4) as _, i}<rect x={168 + i * 18} y="24" width="15" height="20" rx="2" class="b mlp" />{/each}
  <Tex x={202} y={62} anchor="middle" muted tex={"D"} />
  <path class="arr" d="M 202 66 V 76" />
  {#each ["文", "文", "img", "img", "img", "img", "文", "文"] as t, i}
    <rect x={64 + i * 26} y="80" width="22" height="20" rx="3" class={t === "img" ? "b mlp" : "b emb"} />
  {/each}
  <text x="40" y="94" text-anchor="end" class="m">LLM 輸入</text>
</Figure>
