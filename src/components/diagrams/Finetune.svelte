<!-- 微調：LoRA、DoRA、aLoRA -->
<script>
  import Figure from "./Figure.svelte";
  import Tex from "./Tex.svelte";
  let { name } = $props();
</script>

{#if name === "lora"}
  <Figure title="凍結的大矩陣 + 可訓練的兩個窄矩陣" viewBox="0 0 320 124" caption="原本的權重 $W_0$（$d\times d$）凍結不動。旁邊加一條路：$A$ 先把輸入壓到 $r$ 維，$B$ 再展開回來，兩條路的結果相加。只訓練 $A$、$B$：$d=4096$、$r=16$ 時是 13 萬個參數，原本的 $W_0$ 有 1677 萬個">
    <rect x="8" y="48" width="28" height="24" rx="3" class="b emb" /><Tex x={22} y={64} anchor="middle" tex={"x"} />
    <path d="M 36 60 C 50 60 50 30 64 30" class="arr" /><path d="M 36 60 C 50 60 50 92 64 92" class="arr" />
    <rect x="66" y="8" width="80" height="44" rx="4" class="b off" /><Tex x={106} y={34} anchor="middle" tex={"W_0"} /><text x="106" y="48" text-anchor="middle" class="m">凍結（不訓練）</text>
    <rect x="66" y="80" width="40" height="24" rx="3" class="b attn" /><Tex x={86} y={96} anchor="middle" tex={"A"} />
    <rect x="114" y="86" width="12" height="12" rx="2" class="b norm" /><Tex x={120} y={116} anchor="middle" muted tex={"r"} />
    <rect x="134" y="80" width="40" height="24" rx="3" class="b attn" /><Tex x={154} y={96} anchor="middle" tex={"B"} />
    <path d="M 106 92 h 6" class="ln" /><path d="M 126 92 h 6" class="ln" />
    <path d="M 146 30 C 190 30 190 60 210 60" class="arr" /><path d="M 174 92 C 190 92 190 60 210 60" class="arr" />
    <circle cx="218" cy="60" r="8" class="b" /><text x="218" y="64" text-anchor="middle">+</text>
    <path d="M 226 60 h 20" class="arr" /><Tex x={250} y={64} tex={"h"} />
    <text x="154" y="118" text-anchor="middle" class="m">只訓練這兩個（B 一開始是 0）</text>
  </Figure>

{:else if name === "dora"}
  <Figure title="權重 = 長度 × 方向" viewBox="0 0 320 112" caption="DoRA 把權重的每一欄拆成「方向」（單位向量）和「長度」$m$。方向由 $W_0+BA$ 決定（用 LoRA 更新），長度是另外一組可訓練的數字。兩者可以分開調整，例如只轉方向而不改長度">
    <line x1="40" y1="92" x2="300" y2="92" class="ln" stroke-opacity=".3" />
    <path d="M 60 92 L 150 30" class="arr" stroke="var(--edge)" stroke-width="2" /><Tex x={146} y={24} anchor="end" muted tex={"W_0"} />
    <path d="M 60 92 L 190 52" class="arr" stroke="var(--attn)" stroke-width="2" /><Tex x={196} y={50} tex={"W_0+BA"} />
    <path d="M 60 92 L 106 78" stroke="var(--mlp)" stroke-width="4" stroke-linecap="round" />
    <text x="112" y="96" class="m">取方向（長度 1）</text>
    <text x="214" y="80" class="m">實際權重 = m × 方向</text>
    <text x="214" y="94" class="m">m：另外學的長度</text>
  </Figure>

{:else if name === "alora"}
  <Figure title="觸發之前的 token 和原始模型完全相同" viewBox="0 0 320 112" caption="一段已經在進行的對話（灰），KV cache 是原始模型算好的。呼叫 aLoRA adapter 時，只有觸發序列（橘）和之後產生的 token（紫）才套用 adapter，前面的 KV cache 直接重用，不用重新 prefill">
    {#each Array(12) as _, i}
      {@const kind = i < 7 ? 0 : i < 9 ? 1 : 2}
      <rect x={10 + i * 25} y="20" width="22" height="22" rx="3" class={["b off", "b mlp", "b attn"][kind]} />
    {/each}
    <text x="10" y="14" class="m">對話歷史（原始權重）</text><text x="185" y="14" class="m">觸發序列</text><text x="235" y="14" class="m">adapter 的回答</text>
    <path d="M 10 52 h 172" class="ln" /><path d="M 10 48 v 8 M 182 48 v 8" class="ln" /><text x="96" y="68" text-anchor="middle" class="m">KV cache 直接重用</text>
    <path d="M 185 52 h 122" class="ln" stroke="var(--attn)" /><path d="M 185 48 v 8 M 307 48 v 8" class="ln" stroke="var(--attn)" /><text x="246" y="68" text-anchor="middle" class="m">套用 LoRA</text>
    <text x="160" y="96" text-anchor="middle" class="m">一般 LoRA：整段都要套 adapter，從頭重新 prefill</text>
  </Figure>
{/if}
