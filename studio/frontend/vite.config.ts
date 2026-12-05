import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: { outDir: "../../src/microdet/server/static", emptyOutDir: true },
  server: { fs: { allow: ["../.."] }, proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: false } } },
});
