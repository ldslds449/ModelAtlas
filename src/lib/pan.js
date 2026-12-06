/*
 * 拖曳平移（Svelte action）：<div class="canvas" use:pan>
 *   - 左鍵或中鍵按住拖曳就能平移可捲動的容器；右鍵保留給瀏覽器選單
 *   - 移動超過 THRESHOLD px 才算拖曳，所以點方塊展開、點 ? 都照常運作；拖曳結束後那一次 click 會被吃掉
 *   - 容器已經捲到上 / 下邊緣時，剩下的垂直移動改成捲動整個頁面
 *   - 觸控不處理：手機本來就可以用手指捲動
 */
const THRESHOLD = 4;

export function pan(node) {
  let start = null;      // {x, y, id, button}
  let dragging = false;

  const swallowClick = e => { e.stopPropagation(); e.preventDefault(); };

  function down(e) {
    if (e.pointerType !== "mouse" || (e.button !== 0 && e.button !== 1)) return;
    // 輸入框、連結、文字選取中的元素不搶
    if (e.target.closest("input, textarea, select, a[href]")) return;
    if (e.button === 1) e.preventDefault();            // 關掉中鍵的自動捲動
    start = { x: e.clientX, y: e.clientY, id: e.pointerId, button: e.button };
    dragging = false;
  }

  function move(e) {
    if (!start || e.pointerId !== start.id) return;
    const dx = e.clientX - start.x, dy = e.clientY - start.y;
    if (!dragging) {
      if (Math.abs(dx) < THRESHOLD && Math.abs(dy) < THRESHOLD) return;
      dragging = true;
      node.setPointerCapture(e.pointerId);
      node.classList.add("panning");
      window.getSelection()?.removeAllRanges();
    }
    e.preventDefault();
    start.x = e.clientX; start.y = e.clientY;
    node.scrollLeft -= dx;
    // 垂直：先捲容器，捲不動的部分交給頁面
    const before = node.scrollTop;
    node.scrollTop -= dy;
    const rest = -dy - (node.scrollTop - before);
    if (Math.abs(rest) >= 1) window.scrollBy(0, rest);
  }

  function up(e) {
    if (!start || e.pointerId !== start.id) return;
    if (dragging) {
      node.classList.remove("panning");
      if (node.hasPointerCapture(e.pointerId)) node.releasePointerCapture(e.pointerId);
      // 拖曳後放開會觸發一次 click（例如在群組標題上），把它吃掉
      node.addEventListener("click", swallowClick, { capture: true, once: true });
      setTimeout(() => node.removeEventListener("click", swallowClick, { capture: true }), 0);
    }
    start = null; dragging = false;
  }

  // 中鍵在某些瀏覽器會觸發 auxclick 開新分頁（在連結上）；拖曳中一律擋掉
  const aux = e => { if (e.button === 1) e.preventDefault(); };

  node.addEventListener("pointerdown", down);
  node.addEventListener("pointermove", move);
  node.addEventListener("pointerup", up);
  node.addEventListener("pointercancel", up);
  node.addEventListener("auxclick", aux);
  node.classList.add("pannable");
  return {
    destroy() {
      node.removeEventListener("pointerdown", down);
      node.removeEventListener("pointermove", move);
      node.removeEventListener("pointerup", up);
      node.removeEventListener("pointercancel", up);
      node.removeEventListener("auxclick", aux);
    },
  };
}
