<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 320 110" caption="SwiGLU：gate 分支過 SiLU，和 up 分支逐元素相乘，再投影回 hidden">
  <rect class="b" x="4" y="42" width="34" height="24" rx="5" /><Tex x={21} y={58} anchor="middle" tex="x" />
  <path class="arr" d="M 38 54 H 52 V 24 H 66" /><path class="arr" d="M 52 54 V 84 H 66" />
  <rect class="b mlp" x="66" y="12" width="62" height="24" rx="5" /><Tex x={97} y={28} anchor="middle" tex={"W_{gate}"} />
  <rect class="b mlp" x="66" y="72" width="62" height="24" rx="5" /><Tex x={97} y={88} anchor="middle" tex={"W_{up}"} />
  <path class="arr" d="M 128 24 H 142" /><rect class="b" x="142" y="12" width="46" height="24" rx="5" /><text x="165" y="28" text-anchor="middle">SiLU</text>
  <path class="arr" d="M 188 24 H 206 V 44" /><path class="arr" d="M 128 84 H 206 V 66" />
  <circle cx="206" cy="55" r="10" class="b" /><Tex x={206} y={59} anchor="middle" tex={"\\odot"} />
  <path class="arr" d="M 216 55 H 234" /><rect class="b mlp" x="234" y="43" width="66" height="24" rx="5" /><Tex x={267} y={59} anchor="middle" tex={"W_{down}"} />
</Figure>
