import path from "node:path";
import { pathToFileURL } from "node:url";
import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { viteSingleFile } from "vite-plugin-singlefile";

/**
 * `import x from "./data.js?computed"`：打包時就執行 data.js，網頁裡只放它 default export 的結果（JSON）。
 * 給「只需要大份資料裡的一小部分」的頁面用，例如入口頁的篇數和標題（src/lib/homeData.js）。
 */
function computed() {
  let server;
  return {
    name: "computed",
    enforce: "pre",
    configureServer(s) { server = s; },
    async load(id) {
      if (!id.endsWith("?computed")) return;
      const file = id.slice(0, -"?computed".length);
      const m = server ? await server.ssrLoadModule(file) : await import(pathToFileURL(file).href);
      if (server) for (const f of ["glossary", "glossaryNav", "comparisons", "research", "papers", "papersMeta", "paperMap", "paperTags", "trends"]) this.addWatchFile(path.join(path.dirname(file), f + ".js"));
      return { code: `export default JSON.parse(${JSON.stringify(JSON.stringify(m.default))});`, map: null, moduleType: "js" };
    },
  };
}

// `npm run build`        → dist/（GitHub Pages 用，graphs/ 從 public/ 複製過去）
// `npm run build:single` → dist-single/index.html（所有 JS/CSS 內嵌成一個檔案）
export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [computed(), svelte(), ...(mode === "single" ? [viteSingleFile()] : [])],
  build: mode === "single"
    ? { outDir: "dist-single", copyPublicDir: false, chunkSizeWarningLimit: 4000 }
    : { outDir: "dist", chunkSizeWarningLimit: 4000 },
}));
