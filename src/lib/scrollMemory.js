/*
 * 上一頁 / 下一頁回到原本捲到的位置；打開新的頁面從頂端開始。
 *
 * 這是單頁應用：換頁只是 pushState 換網址，畫面由 Svelte 重畫，內容（計算圖、術語）又常是非同步畫出來的，
 * 瀏覽器內建的捲動還原常常在內容還沒長出來時就執行，結果停在最上面。
 * 所以改成自己記：每一筆歷史紀錄在 history.state 裡有一個 key，捲動位置存在 sessionStorage；
 * popstate 時等頁面長到夠高再捲回去。
 */
const STORE = "scroll-memory";
let pos = {};
try { pos = JSON.parse(sessionStorage.getItem(STORE) || "{}"); } catch (_) {}
const persist = () => { try { sessionStorage.setItem(STORE, JSON.stringify(pos)); } catch (_) {} };
const newKey = () => Math.random().toString(36).slice(2, 10);
const keyOf = () => history.state?.scrollKey;
const save = () => { const k = keyOf(); if (k) { pos[k] = [scrollX, scrollY]; persist(); } };

let restoring = 0;
function restore() {
  const target = pos[keyOf()] ?? [0, 0], token = ++restoring;
  let start = performance.now();
  // 內容可能還在載入：每一格畫面試一次，直到頁面夠高、捲到位，或超過 1.5 秒（頁面還在下載的時間不算）
  const step = () => {
    if (token !== restoring) return;
    if (document.querySelector("[data-page-loading]")) start = performance.now();
    scrollTo(target[0], target[1]);
    const done = Math.abs(scrollY - target[1]) < 2;
    if (!done && performance.now() - start < 1500) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

export function installScrollMemory() {
  if (!("scrollRestoration" in history)) return;
  history.scrollRestoration = "manual";
  const push = history.pushState.bind(history), replace = history.replaceState.bind(history);
  // 新增歷史（打開新的頁面、模型、術語）前先記住目前這一頁的位置；新的紀錄拿新的 key，從頂端開始
  history.pushState = (state, title, url) => {
    save(); restoring++;
    push({ ...(state || {}), scrollKey: newKey() }, title, url);
    scrollTo(0, 0);
  };
  // 只換網址（例如調整設定）時沿用同一個 key 和這筆紀錄原本的其他資料
  history.replaceState = (state, title, url) => replace({ ...(history.state || {}), ...(state || {}), scrollKey: keyOf() ?? newKey() }, title, url);
  if (!keyOf()) history.replaceState(null, "", location.href);

  let t = 0;
  addEventListener("scroll", () => { clearTimeout(t); t = setTimeout(save, 120); }, { passive: true });
  addEventListener("pagehide", save);
  // 使用者自己開始上下捲動時，停止還原。
  // 觸控板左右滑回上一頁、滑鼠側鍵、Cmd+[ 也會送出 wheel / keydown 事件，這些不算：只看垂直的滾輪和捲動用的按鍵
  const stop = () => { restoring++; };
  addEventListener("wheel", e => { if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && Math.abs(e.deltaY) > 4) stop(); }, { passive: true });
  addEventListener("touchmove", stop, { passive: true });
  addEventListener("keydown", e => { if (!e.metaKey && !e.ctrlKey && !e.altKey && /^(Arrow(Up|Down)|Page(Up|Down)|Home|End| )$/.test(e.key)) stop(); }, { passive: true });
  addEventListener("popstate", restore);
  if (pos[keyOf()]) restore();   // 重新整理後也回到原本的位置
}
