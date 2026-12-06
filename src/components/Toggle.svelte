<!-- 開關（checkbox 外觀換成 switch） -->
<script>
  let { checked = $bindable(false), label, onchange } = $props();
</script>

<label class="tg">
  <input type="checkbox" role="switch" bind:checked onchange={() => onchange?.(checked)} />
  <span class="track" aria-hidden="true"></span>
  <span>{label}</span>
</label>

<style>
  .tg{display:inline-flex;align-items:center;gap:8px;cursor:pointer;font-size:var(--fs-ui);color:var(--muted);user-select:none}
  input{position:absolute;opacity:0;width:1px;height:1px}
  .track{width:30px;height:17px;border-radius:var(--r-pill);background:var(--line);position:relative;flex:none;transition:background .15s}
  .track::after{content:"";position:absolute;left:2px;top:2px;width:13px;height:13px;border-radius:50%;background:var(--panel);box-shadow:0 1px 2px #0003;transition:transform .15s}
  input:checked+.track{background:var(--accent)}
  input:checked+.track::after{transform:translateX(13px)}
  input:focus-visible+.track{outline:2px solid var(--accent);outline-offset:2px}
  input:checked~span:last-child{color:var(--fg)}
</style>
