<!-- GDN 圖 3：同一個 key 先存貓、再存狗；單純累加會混在一起，delta rule 只寫差 -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
</script>
<Figure viewBox="0 0 352 112" title="為什麼要 delta rule：同一個 key 寫兩次"
  caption={"同一個 key 先存了「貓」，後來要改成「狗」。單純累加（一般 linear attention）會把兩個疊在一起；delta rule 先讀出記得的值，只寫入差 $e=v-S^\\top k$，舊的就被改掉。$\\beta$ 決定改多少：1 是整個換掉，0.5 是改一半"}>
  <text x="4" y="40">單純累加</text><text x="4" y="52" class="m">一般做法</text>
  <rect class="b mlp" x="64" y="28" width="52" height="22" rx="4" /><text x="90" y="43" text-anchor="middle">記著「貓」</text>
  <text x="124" y="43" text-anchor="middle">+</text>
  <rect class="b attn" x="132" y="28" width="60" height="22" rx="4" /><text x="162" y="43" text-anchor="middle">寫入「狗」</text>
  <text x="200" y="43" text-anchor="middle">=</text>
  <rect class="b" x="208" y="28" width="64" height="22" rx="4" /><text x="240" y="43" text-anchor="middle">貓 + 狗</text>
  <text x="280" y="43" class="m">✗ 讀出來</text><text x="280" y="55" class="m">混在一起</text>

  <text x="4" y="86">delta rule</text><text x="4" y="98" class="m">GDN</text>
  <rect class="b mlp" x="64" y="74" width="52" height="22" rx="4" /><text x="90" y="89" text-anchor="middle">記著「貓」</text>
  <path class="arr" d="M 116 85 H 132" />
  <rect class="b mlp" x="132" y="74" width="60" height="22" rx="4" /><text x="162" y="89" text-anchor="middle">先讀出：貓</text>
  <path class="arr" d="M 192 85 H 208" />
  <rect class="b attn" x="208" y="74" width="64" height="22" rx="4" /><text x="240" y="89" text-anchor="middle">差 = 狗 − 貓</text>
  <path class="arr" d="M 272 85 H 286" />
  <rect class="b attn" x="286" y="74" width="62" height="22" rx="4" /><text x="317" y="89" text-anchor="middle">貓 + 差 = 狗</text>
  <text x="317" y="108" text-anchor="middle" class="m">✓ 讀出就是狗</text>
  <Tex x={240} y={70} anchor="middle" muted tex={"e=v-S^\\top k"} />
</Figure>
