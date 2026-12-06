<!-- 提示區塊：左邊一條色線 + 淡底色。detail 有內容時可以展開看細節。 -->
<script>
  /** @type {{kind?: "warn"|"info"|"err", title: string, children?: import("svelte").Snippet, detail?: import("svelte").Snippet, actions?: import("svelte").Snippet, open?: boolean}} */
  let { kind = "warn", title, children, detail, actions, detailLabel = "哪些資料受影響", open = $bindable(false) } = $props();
</script>

<div class="callout {kind}" role={kind === "err" ? "alert" : "note"}>
  <div class="head">
    <svg class="ic" viewBox="0 0 16 16" aria-hidden="true">
      {#if kind === "info"}<circle cx="8" cy="8" r="6.5" /><path d="M8 7.2v4M8 4.8v.1" />
      {:else}<path d="M8 1.8 15 14H1z" /><path d="M8 6.3v3.6M8 11.6v.1" />{/if}
    </svg>
    <div class="body">
      <span class="title">{title}</span>
      {#if children}<span class="text">{@render children()}</span>{/if}
    </div>
    {#if actions}<div class="actions">{@render actions()}</div>{/if}
  </div>
  {#if detail}
    <details bind:open>
      <summary>{open ? "收起" : detailLabel}</summary>
      <div class="detail">{@render detail()}</div>
    </details>
  {/if}
</div>

<style>
  .callout{border-left:3px solid var(--c);background:var(--cb);border-radius:0 6px 6px 0;padding:7px 12px;font-size:.82rem;display:flex;flex-direction:column;gap:2px}
  .warn{--c:var(--warn);--cb:color-mix(in srgb,var(--warn-bg) 70%,var(--panel))}
  .err{--c:var(--err);--cb:var(--err-bg)}
  .info{--c:var(--edge);--cb:var(--panel)}
  .head{display:flex;gap:8px;align-items:flex-start;flex-wrap:wrap}
  .ic{width:15px;height:15px;flex:none;margin-top:2px;fill:none;stroke:var(--c);stroke-width:1.5;stroke-linecap:round;stroke-linejoin:round}
  .body{flex:1 1 260px;min-width:0}
  .title{font-weight:600;color:var(--c);margin-right:6px}
  .text{color:var(--fg)}
  .actions{display:flex;gap:6px;flex-wrap:wrap}
  details{margin-left:23px}
  summary{cursor:pointer;color:var(--muted);width:fit-content;font-size:.78rem}
  .detail{padding:4px 0 2px;color:var(--fg)}
</style>
