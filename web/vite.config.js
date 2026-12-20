import { defineConfig } from "vite";
import wasm from "vite-plugin-wasm";

// Builds the page straight into ../site, which is what gets deployed (with site/api and site/media beside it).
export default defineConfig(({ command }) => ({
  plugins: [wasm()],
  build: { outDir: "../site", emptyOutDir: false, target: "es2022", modulePreload: { polyfill: false }, chunkSizeWarningLimit: 8000 },
  publicDir: command === "serve" ? "../site" : false,   // dev: serve site/media and runs.json
  server: { port: 48214, strictPort: true, proxy: {
    "/api/koios": { target: "https://preprod.koios.rest", changeOrigin: true, rewrite: (p) => p.replace(/^\/api\/koios/, "/api/v1") },
  } },
}));
