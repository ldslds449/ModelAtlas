/*
 * 每一頁的程式和資料分開打包，打開那一頁才下載（入口頁不需要先下載幾千篇論文）。
 * 已經載入過的頁面留在 views 裡，切換時直接畫出來。
 */
const LOAD = {
  graph: () => import("../components/GraphPage.svelte"),
  glossary: () => import("../components/GlossaryPage.svelte"),
  papers: () => import("../components/PapersPage.svelte"),
  trends: () => import("../components/TrendsPage.svelte"),
  terms: () => import("../components/TermLayer.svelte"),    // 術語的提示框和側邊抽屜
  library: () => import("./paperStore.js"),                 // 全部論文；論文庫首頁只需要主題和篇數，畫好之後才下載
  card: () => import("../components/termParts.js"),         // 論文庫裡「研究中的方法」用的術語、卡片和數學式
};
class Pages {
  views = $state.raw({});
  /** 下載失敗的頁面：{名稱: true}（例如斷線，或網站更新後舊檔案已經不在） */
  failed = $state.raw({});
}
export const pages = new Pages();
const jobs = {};
/** 載入一頁；已經載入或正在載入時不會重複下載。失敗時 reject */
export function loadPage(k) {
  if (!LOAD[k]) return Promise.resolve();
  return jobs[k] ??= LOAD[k]().then(m => { pages.views = { ...pages.views, [k]: m.default }; pages.failed = { ...pages.failed, [k]: false }; },
    e => { delete jobs[k]; pages.failed = { ...pages.failed, [k]: true }; throw e; });
}
/** 先載入，失敗也沒關係（滑鼠移到按鈕上時用；真的打開時會再試一次） */
export const preload = k => { loadPage(k).catch(() => {}); };
