/*
 * 螢幕實體像素（device pixel）。Windows 125% / 150% 縮放或瀏覽器縮放時，
 * 1 CSS px ≠ 1 實體像素，2px 的間距會被畫成 2 或 3 個實體像素，看起來忽大忽小。
 * 需要「每格一樣寬、間距一樣」的地方（LayerStrip、MoE 格子）用實體像素算尺寸。
 */
const read = () => (typeof window !== "undefined" && window.devicePixelRatio) || 1;
export const px = $state({ dpr: read() });

if (typeof window !== "undefined") {
  // 縮放或拖到另一個螢幕時 devicePixelRatio 會變；resize 事件涵蓋大部分情況，matchMedia 補上其他
  const update = () => { px.dpr = read(); watch(); };
  let mq;
  const watch = () => {
    mq?.removeEventListener("change", update);
    mq = matchMedia(`(resolution: ${px.dpr}dppx)`);
    mq.addEventListener("change", update);
  };
  addEventListener("resize", update);
  watch();
}

/** CSS px → 整數個實體像素（至少 min 個） */
export const dev = (cssPx, min = 1) => Math.max(min, Math.round(cssPx * px.dpr));
