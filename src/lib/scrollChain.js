/*
 * 滾輪在內部區塊上時，要不要接著捲動整個網頁。
 *
 * CSS 的 overscroll-behavior:contain 會讓「是捲動容器、但垂直方向根本不能捲」的區塊
 * （例如只會橫向捲動的表格、內容還不夠長的側欄）把垂直的滾輪整個吃掉，網頁捲不動。
 * 所以 app.css 只全域限制橫向；垂直方向在游標移進區塊時才判斷：
 * 真的能垂直捲的區塊設成 contain（捲到底不帶著整頁跑），其他一律 auto（滾輪直接捲網頁）。
 */
const scrollableY = el => {
  const o = getComputedStyle(el).overflowY;
  return (o === "auto" || o === "scroll") && el.scrollHeight > el.clientHeight + 1;
};

function mark(target) {
  for (let el = target; el && el !== document.body && el.nodeType === 1; el = el.parentElement) {
    const o = getComputedStyle(el).overflowY;
    if (o === "auto" || o === "scroll" || el.style.overscrollBehaviorY) el.style.overscrollBehaviorY = scrollableY(el) ? "contain" : "auto";
  }
}

export function installScrollChain() {
  // 滾輪事件發生前游標一定先移進來；觸控則在手指放下時判斷
  document.addEventListener("pointerover", e => mark(e.target), { capture: true, passive: true });
  document.addEventListener("touchstart", e => mark(e.target), { capture: true, passive: true });
}
