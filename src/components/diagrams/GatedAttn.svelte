<!-- attention output gate：q_proj 多出一半當 gate，σ(g) ⊙ Attention 之後再 o_proj -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 300 112" caption={"$q$ 的投影多算一半當 gate $g$；attention 的輸出先乘上 $\\sigma(g)$（0 到 1），再進 $W_o$"}>
  <rect class="b" x="4" y="44" width="28" height="22" rx="4" /><Tex x={18} y={59} anchor="middle" tex="x" />
  <path class="arr" d="M 32 55 H 46" /><rect class="b attn" x="46" y="40" width="44" height="30" rx="5" /><Tex x={68} y={59} anchor="middle" tex={"W_q"} />
  <path class="arr" d="M 90 50 C 100 50 100 24 112 24" /><path class="arr" d="M 90 60 C 100 60 100 86 112 86" />
  <rect class="b attn" x="112" y="12" width="84" height="24" rx="5" /><text x="154" y="28" text-anchor="middle">Attention(q, k, v)</text>
  <rect class="b norm" x="112" y="74" width="40" height="24" rx="5" /><Tex x={132} y={90} anchor="middle" tex={"\\sigma(g)"} />
  <text x="160" y="104" class="m">0 ~ 1 的閘門</text>
  <path class="arr" d="M 196 24 H 222 V 44" /><path class="arr" d="M 152 86 H 222 V 66" />
  <circle cx="222" cy="55" r="10" class="b" /><Tex x={222} y={59} anchor="middle" tex={"\\odot"} />
  <path class="arr" d="M 232 55 H 252" /><rect class="b attn" x="252" y="43" width="40" height="24" rx="5" /><Tex x={272} y={59} anchor="middle" tex={"W_o"} />
</Figure>
