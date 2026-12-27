<!--
  兩層的心智圖：中心 → nodes → children。寬的時候往左右兩邊展開，窄的時候只往右。
  nodes：[{label, color, onclick, children: [{label, n, href 或 onclick, title, strong}]}]。節點是真的連結 / 按鈕，連線用 SVG 畫在後面。
-->
<script>
  let { root, nodes, label } = $props();
  let W = $state(0), coarse = $state(false);
  $effect(() => { const m = matchMedia("(pointer:coarse)"); coarse = m.matches; });

  const PX = 13, GAP = 44;
  const est = s => [...s].reduce((n, c) => n + (c.charCodeAt(0) > 0x2e7f ? 1 : .58), 0) * PX;   // 估計字寬
  const rh = $derived(coarse ? 34 : 24), pad = $derived(coarse ? 12 : 10);
  const two = $derived(W >= 820);
  const map = $derived.by(() => {
    if (!W) return null;
    const size = n => Math.max(n.children.length, 1.5) * rh + pad, total = nodes.reduce((s, n) => s + size(n), 0);
    // 依原本順序切成兩半：右邊放前半（由上到下），左邊放後半
    const sides = [[], []]; let acc = 0;
    for (const n of nodes) { sides[two && acc + size(n) / 2 > total / 2 ? 1 : 0].push(n); acc += size(n); }
    const rw = two ? Math.min(150, est(root) + 28) : 0, w1 = Math.min(Math.max(...nodes.map(n => est(n.label))) + 22, two ? 190 : W * .42);
    const H = Math.max(...sides.map(l => l.reduce((s, n) => s + size(n), 0)));
    const x1 = two ? W / 2 + rw / 2 + GAP : 0, x2 = x1 + w1 + (two ? GAP : 24), out = [], links = [];
    const flip = (x, left) => left ? W - x : x;
    const curve = (a, ay, b, by, left) => { const m = (a + b) / 2; return `M${flip(a, left)},${ay} C${flip(m, left)},${ay} ${flip(m, left)},${by} ${flip(b, left)},${by}`; };
    sides.forEach((l, left) => {
      let y = (H - l.reduce((s, n) => s + size(n), 0)) / 2;
      for (const n of l) {
        const h = size(n), cy = y + h / 2;
        if (two) links.push({ d: curve(W / 2 + rw / 2, H / 2, x1, cy, left), c: n.color, w: 2 });
        n.children.forEach((k, i) => {
          const ky = cy + (i - (n.children.length - 1) / 2) * rh;
          links.push({ d: curve(x1 + w1, cy, x2 - 6, ky, left), c: n.color, w: 1 });
          out.push({ k, left, y: ky, x: x2, w: W - x2, lv: 2, c: n.color });
        });
        out.push({ k: n, left, y: cy, x: x1, w: w1, lv: 1, c: n.color });
        y += h;
      }
    });
    // 讀的順序：每一支先唸名稱，再唸底下的項目
    return { H, rw, links, out: out.sort((a, b) => a.left - b.left || a.y - b.y) };
  });
</script>

<div class="mm" class:narrow={!two} role="group" aria-label={label} bind:clientWidth={W} style:height="{map?.H ?? 400}px">
  {#if map}
    <svg width={W} height={map.H} aria-hidden="true">{#each map.links as l}<path d={l.d} stroke="var(--{l.c})" stroke-width={l.w} />{/each}</svg>
    {#if two}<div class="root" style:width="{map.rw}px" style:left="{(W - map.rw) / 2}px" style:top="{map.H / 2}px">{root}</div>{/if}
    {#each map.out as o}
      <svelte:element this={o.k.href ? "a" : "button"} type={o.k.href ? undefined : "button"} href={o.k.href} target={o.k.href ? "_blank" : undefined} rel={o.k.href ? "noopener noreferrer" : undefined}
        role={o.k.href ? "link" : "button"} class="n l{o.lv}" class:left={o.left} class:strong={o.k.strong} title={o.k.title} onclick={o.k.onclick}
        style:--c="var(--{o.c})" style:top="{o.y}px" style:height="{o.lv === 1 ? Math.max(rh, 26) : rh}px" style:max-width="{o.w}px" style:width={o.lv === 1 ? o.w + "px" : undefined}
        style:left={o.left ? undefined : o.x + "px"} style:right={o.left ? o.x + "px" : undefined}><span>{o.k.label}</span>{#if o.k.n}<small>{o.k.n}</small>{/if}</svelte:element>
    {/each}
  {/if}
</div>

<style>
  .mm{position:relative;min-width:0;font-size:13px}
  svg{position:absolute;inset:0;pointer-events:none}
  path{fill:none;opacity:.5}
  .root,.n{position:absolute;transform:translateY(-50%)}
  .root{background:var(--fg);color:var(--bg);border-radius:var(--r-lg);padding:9px 8px;text-align:center;font-weight:600;line-height:1.35}
  .n{all:unset;position:absolute;transform:translateY(-50%);box-sizing:border-box;cursor:pointer;display:flex;align-items:center;gap:5px;white-space:nowrap}
  .n span{overflow:hidden;text-overflow:ellipsis}
  .n small{color:var(--muted);font-size:var(--fs-meta);font-variant-numeric:tabular-nums}
  .l1{border:1.5px solid var(--c);background:var(--panel);border-radius:var(--r);padding:0 9px;justify-content:center;font-weight:600}
  .narrow .l1{height:auto!important;padding-block:4px;white-space:normal;line-height:1.3;text-align:center}
  .l1:hover{background:var(--sh-bg)}
  .l2{color:var(--muted)}
  .l2.strong{color:var(--fg)}
  .l2:hover span{text-decoration:underline;text-underline-offset:3px;color:var(--fg)}
  .left.l2{flex-direction:row-reverse}
  .n:focus-visible{outline:2px solid var(--accent);outline-offset:1px;border-radius:var(--r-sm)}
</style>
