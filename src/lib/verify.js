/*
 * 拿實際權重檔（safetensors header，量化的已用 logicalize 還原）和架構模板推算的權重比對名稱與 shape。
 * 網頁（摘要卡的核對標章）和 npm run check（tools/check-archs.mjs）共用。
 */

/** 不列入比對的權重：MTP（多 token 預測）模組；ignore 可以再加條件（例如沒畫視覺部分時的 vision 權重） */
export const isMtp = name => /(^|\.)mtp(?:_dspark|_layers)?\.|^mtp_(?:norm|norm_e|norm_h|linear)\./.test(name);

/**
 * exp：模板的權重 [{name, shape}]；real：實際的邏輯權重 [{name, shape}]
 * 回傳 {n, match, miss（模板有、檔案沒有）, extra（檔案有、模板沒有）, bad（同名但 shape 不同：{name, exp, real}）}
 */
export function compareTensors(exp, real, ignore = () => false) {
  const hm = new Map(real.map(t => [t.name, t.shape.join("x")]));
  const en = new Set(exp.map(t => t.name));
  const miss = exp.filter(t => !hm.has(t.name));
  const extra = real.filter(t => !en.has(t.name) && !isMtp(t.name) && !ignore(t.name));
  const bad = exp.filter(t => hm.has(t.name) && hm.get(t.name) !== t.shape.join("x"))
    .map(t => ({ name: t.name, exp: t.shape.join("×"), real: hm.get(t.name).replace(/x/g, "×") }));
  return { n: exp.length, match: exp.length - miss.length - bad.length, miss, extra, bad };
}

/** 把一串權重名稱的層號換成 N 再去重，方便看出是哪一種權重不同：model.layers.N.self_attn.qkv_proj.weight（× 28） */
export function namePatterns(list, max = 4) {
  const m = new Map();
  for (const t of list) { const k = (t.name ?? t).replace(/\.\d+\./g, ".N."); m.set(k, (m.get(k) || 0) + 1); }
  const all = [...m].sort((a, b) => b[1] - a[1]);
  return { shown: all.slice(0, max).map(([k, n]) => n > 1 ? `${k}（× ${n}）` : k), more: Math.max(0, all.length - max) };
}

/** shape 不同的權重：同一種（層號換成 N、shape 一樣）合併成一行 */
export function badPatterns(bad, max = 3) {
  const m = new Map();
  for (const b of bad) { const k = b.name.replace(/\.\d+\./g, ".N.") + "|" + b.exp + "|" + b.real; const o = m.get(k); if (o) o.n++; else m.set(k, { ...b, name: b.name.replace(/\.\d+\./g, ".N."), n: 1 }); }
  const all = [...m.values()].sort((a, b) => b.n - a.n);
  return { shown: all.slice(0, max), more: Math.max(0, all.length - max) };
}
