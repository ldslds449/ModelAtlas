import fs from "node:fs";
import path from "node:path";
import { createServer, defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { viteSingleFile } from "vite-plugin-singlefile";

/**
 * `import x from "./data.js?computed"`：打包時就執行 data.js，網頁裡只放它 default export 的結果（JSON）。
 * 給「只需要大份資料裡的一小部分」的頁面用，例如入口頁的篇數和標題（src/lib/homeData.js）。
 * `?computed&split`：default export 是 {名稱: 資料}，每一份分開打包，拿到的是 {名稱: () => import(…)}。
 */
function computed() {
  let root, dev, own;
  // 用 Vite 執行，資料檔裡才能用 import.meta.glob；打包時另外開一個只在這裡用的 server
  const run = async file => (await (dev ?? (own ??= createServer({ configFile: false, root, appType: "custom", logLevel: "error", server: { middlewareMode: true, ws: false, watch: null }, optimizeDeps: { noDiscovery: true } })))).ssrLoadModule(file);
  return {
    name: "computed",
    enforce: "pre",
    configResolved(c) { root = c.root; },
    configureServer(s) { dev = s; },
    async load(id) {
      const [file, query = ""] = id.split("?"), q = new URLSearchParams(query);
      if (!q.has("computed")) return;
      const data = (await run(file)).default;
      if (dev) for (const f of fs.readdirSync(path.dirname(file))) if (f.endsWith(".js")) this.addWatchFile(path.join(path.dirname(file), f));
      const code = q.has("split")
        ? `export default {${Object.keys(data).map(k => `${JSON.stringify(k)}: () => import(${JSON.stringify(`./${path.basename(file)}?computed&key=${encodeURIComponent(k)}`)})`).join(", ")}};`
        : `export default JSON.parse(${JSON.stringify(JSON.stringify(q.has("key") ? data[q.get("key")] : data))});`;
      return { code, map: null, moduleType: "js" };
    },
    async buildEnd() { await (await own)?.close(); own = null; },
  };
}

/**
 * index.html 開頭放一小段程式：照網址的 page / model 參數，先下載那一頁的檔案，
 * 不用等主程式下載、執行完才開始（少排隊一輪）。
 */
function earlyLoad() {
  const PAGES = { graph: ["GraphPage.svelte", "lib/model.js"], glossary: ["GlossaryPage.svelte", "cardParts.js"], papers: ["PapersPage.svelte", "paperStore.js"], trends: ["TrendsPage.svelte"] };
  return {
    name: "early-load",
    apply: "build",
    transformIndexHtml: { order: "post", handler(html, { bundle }) {
      const chunks = Object.values(bundle).filter(c => c.type === "chunk"), entry = chunks.find(c => c.isEntry), skip = new Set([entry.fileName, ...entry.imports]);
      const collect = (c, out) => { if (!c || skip.has(c.fileName) || out.has(c.fileName)) return out; out.add(c.fileName); for (const f of c.viteMetadata?.importedCss ?? []) out.add(f); for (const i of c.imports) collect(bundle[i], out); return out; };
      const files = Object.fromEntries(Object.entries(PAGES).map(([k, names]) => {
        const out = new Set();
        for (const n of names) {
          const c = chunks.find(c => c.facadeModuleId?.endsWith("/" + n)) ?? chunks.find(c => c.moduleIds.some(m => m.endsWith("/" + n)));
          if (!c) this.error(`early-load：找不到 ${n}`);
          collect(c, out);
        }
        return [k, [...out]];
      }));
      // 放在 charset 後面：瀏覽器只在檔案開頭找 charset
      const meta = '<meta charset="utf-8">', code = `(()=>{const q=new URLSearchParams(location.search),f=${JSON.stringify(files)}[q.get("page")||(q.get("model")?"graph":"")];for(const u of f||[]){const l=document.createElement("link"),c=u.endsWith(".css");l.rel=c?"preload":"modulepreload";if(c)l.as="style";l.crossOrigin="";l.href="./"+u;document.head.append(l)}})()`;
      if (!html.includes(meta)) this.error("early-load：index.html 找不到 charset");
      return html.replace(meta, () => `${meta}\n<script>${code}</script>`);
    } },
  };
}

// `npm run build`        → dist/（GitHub Pages 用，graphs/ 從 public/ 複製過去）
// `npm run build:single` → dist-single/index.html（所有 JS/CSS 內嵌成一個檔案）
export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [computed(), svelte(), ...(mode === "single" ? [viteSingleFile()] : [earlyLoad()])],
  build: mode === "single"
    ? { outDir: "dist-single", copyPublicDir: false, chunkSizeWarningLimit: 4000 }
    : { outDir: "dist", chunkSizeWarningLimit: 4000 },
}));
