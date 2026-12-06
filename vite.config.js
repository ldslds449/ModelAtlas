import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { viteSingleFile } from "vite-plugin-singlefile";

// `npm run build`        → dist/（GitHub Pages 用，graphs/ 從 public/ 複製過去）
// `npm run build:single` → dist-single/index.html（所有 JS/CSS 內嵌成一個檔案）
export default defineConfig(({ mode }) => ({
  base: "./",
  plugins: [svelte(), ...(mode === "single" ? [viteSingleFile()] : [])],
  build: mode === "single"
    ? { outDir: "dist-single", copyPublicDir: false, chunkSizeWarningLimit: 4000 }
    : { outDir: "dist", chunkSizeWarningLimit: 4000 },
}));
