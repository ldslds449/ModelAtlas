/**
 * role="radiogroup" 的鍵盤操作（WAI-ARIA radio group）：整組只佔一個 Tab 停點（選中的那個），
 * 方向鍵 / Home / End 移動並選取。用法：<div role="radiogroup" {@attach radios}>
 */
export function radios(node) {
  const list = () => [...node.querySelectorAll('[role="radio"]')].filter(r => !r.disabled);
  const sync = () => {
    const rs = list(), cur = rs.find(r => r.getAttribute("aria-checked") === "true") || rs[0];
    for (const r of node.querySelectorAll('[role="radio"]')) r.tabIndex = r === cur ? 0 : -1;
  };
  const key = e => {
    const rs = list(), i = rs.indexOf(document.activeElement);
    if (i < 0) return;
    const j = e.key === "ArrowRight" || e.key === "ArrowDown" ? (i + 1) % rs.length
      : e.key === "ArrowLeft" || e.key === "ArrowUp" ? (i - 1 + rs.length) % rs.length
      : e.key === "Home" ? 0 : e.key === "End" ? rs.length - 1 : -1;
    if (j < 0) return;
    e.preventDefault();
    rs[j].focus();
    if (rs[j].getAttribute("aria-checked") !== "true") rs[j].click();
  };
  sync();
  const mo = new MutationObserver(sync);
  mo.observe(node, { subtree: true, childList: true, attributes: true, attributeFilter: ["aria-checked", "disabled"] });
  node.addEventListener("keydown", key);
  return () => { mo.disconnect(); node.removeEventListener("keydown", key); };
}
