<!-- MTP：主模型猜 t+1，MTP 模組接著猜 t+2、t+3 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 320 112" caption={"主模型預測下一個字 $t_{+1}$；MTP 模組用主模型的 hidden 再猜 $t_{+2}$、$t_{+3}$。推論時先一次猜好幾個，再讓主模型一次檢查"}>
  <rect class="b emb" x="8" y="40" width="80" height="32" rx="6" /><text x="48" y="60" text-anchor="middle">主模型</text>
  <path class="arr" d="M 88 56 H 110" /><rect class="b mlp" x="110" y="44" width="40" height="24" rx="4" /><Tex x={130} y={60} anchor="middle" tex={"t_{+1}"} />
  <path class="arr" d="M 48 72 V 92 H 166" />
  <rect class="b attn" x="166" y="80" width="46" height="24" rx="4" /><text x="189" y="96" text-anchor="middle">MTP 1</text>
  <path class="arr" d="M 189 80 V 64" /><rect class="b off" x="169" y="40" width="40" height="24" rx="4" /><Tex x={189} y={56} anchor="middle" tex={"t_{+2}"} />
  <path class="arr" d="M 212 92 H 232" /><rect class="b attn" x="232" y="80" width="46" height="24" rx="4" /><text x="255" y="96" text-anchor="middle">MTP 2</text>
  <path class="arr" d="M 255 80 V 64" /><rect class="b off" x="235" y="40" width="40" height="24" rx="4" /><Tex x={255} y={56} anchor="middle" tex={"t_{+3}"} />
  <text x="222" y="22" text-anchor="middle" class="m">草稿：之後由主模型一次驗證</text>
</Figure>
