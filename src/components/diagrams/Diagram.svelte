<!-- 依名稱選擇圖解（glossary.js 的 diagram 欄位；一個術語可以有多張，diagram 寫成陣列） -->
<script>
  import Attention from "./Attention.svelte";
  import Gqa from "./Gqa.svelte";
  import KvCache from "./KvCache.svelte";
  import Mask from "./Mask.svelte";
  import Delta from "./Delta.svelte";
  import Qsa from "./Qsa.svelte";
  import Rope from "./Rope.svelte";
  import Mrope from "./Mrope.svelte";
  import Glu from "./Glu.svelte";
  import Moe from "./Moe.svelte";
  import PrePost from "./PrePost.svelte";
  import Gr from "./Gr.svelte";
  import Ngram from "./Ngram.svelte";
  import Patch from "./Patch.svelte";
  import Mla from "./Mla.svelte";
  import Softcap from "./Softcap.svelte";
  import GatedAttn from "./GatedAttn.svelte";
  import QkNorm from "./QkNorm.svelte";
  import PartialRope from "./PartialRope.svelte";
  import AbsPos from "./AbsPos.svelte";
  import RmsNorm from "./RmsNorm.svelte";
  import Embedding from "./Embedding.svelte";
  import LmHead from "./LmHead.svelte";
  import Tied from "./Tied.svelte";
  import Mlm from "./Mlm.svelte";
  import Projector from "./Projector.svelte";
  import WindowAttn from "./WindowAttn.svelte";
  import DeepStack from "./DeepStack.svelte";
  import Speculative from "./Speculative.svelte";
  import Quant from "./Quant.svelte";
  import Muon from "./Muon.svelte";
  import GdnMemory from "./GdnMemory.svelte";
  import GdnRw from "./GdnRw.svelte";
  import GdnDelta from "./GdnDelta.svelte";
  import GdnGate from "./GdnGate.svelte";
  import AttnMatrix from "./AttnMatrix.svelte";
  import GqaCache from "./GqaCache.svelte";
  import KvGrowth from "./KvGrowth.svelte";
  import Receptive from "./Receptive.svelte";
  import MoeBalance from "./MoeBalance.svelte";
  import ResidualStream from "./ResidualStream.svelte";
  import SinkProb from "./SinkProb.svelte";
  import ConvWindow from "./ConvWindow.svelte";
  import NopeLayers from "./NopeLayers.svelte";
  import Mxfp4Block from "./Mxfp4Block.svelte";
  import KQuantBlock from "./KQuantBlock.svelte";
  import KQuantMix from "./KQuantMix.svelte";
  import SharedKvLayers from "./SharedKvLayers.svelte";
  import CsaHca from "./CsaHca.svelte";
  import PleTable from "./PleTable.svelte";
  import MhcStreams from "./MhcStreams.svelte";
  import MambaState from "./MambaState.svelte";
  const MAP = { attention: Attention, gqa: Gqa, kvcache: KvCache, mask: Mask, delta: Delta, qsa: Qsa, rope: Rope, mrope: Mrope,
    glu: Glu, moe: Moe, prepost: PrePost, gr: Gr, ngram: Ngram, patch: Patch, mla: Mla,
    "softcap": Softcap, "gated-attn": GatedAttn, "qknorm": QkNorm, "partial-rope": PartialRope, "abspos": AbsPos, "rmsnorm": RmsNorm, "embedding": Embedding, "lmhead": LmHead, "tied": Tied, "mlm": Mlm, "projector": Projector, "window-attn": WindowAttn, "deepstack": DeepStack, "quant": Quant, "muon": Muon,
    "speculative": Speculative, "mtp-gemma4": Speculative, "mtp-qwen3-next": Speculative, "dflash": Speculative, "dflash2": Speculative, "dspark": Speculative, "eagle1": Speculative, "eagle2": Speculative, "eagle3": Speculative, "eagle31": Speculative, "eagle4": Speculative, "p-eagle": Speculative,
    "gdn-memory": GdnMemory, "gdn-rw": GdnRw, "gdn-delta": GdnDelta, "gdn-gate": GdnGate,
    "attn-matrix": AttnMatrix, "gqa-cache": GqaCache, "kv-growth": KvGrowth, "receptive": Receptive, "moe-balance": MoeBalance, "residual-stream": ResidualStream, "attention-sink": SinkProb, "short-conv": ConvWindow, "nope": NopeLayers, "mxfp4": Mxfp4Block, "kquant-block": KQuantBlock, "kquant-mix": KQuantMix, "shared-kv": SharedKvLayers, "compressed-attn": CsaHca, "per-layer-embedding": PleTable, "mhc": MhcStreams, "mamba2": MambaState };
  let { name } = $props();
  const C = $derived(MAP[name]);
</script>

{#if C === Speculative}<Speculative {name} />{:else if C}<C />{/if}
