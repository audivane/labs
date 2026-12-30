import { readFileSync } from "node:fs";
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// The built page ships inside the Python package (roomcal/web/dist), which
// `roomcal ui` serves. `npm run dev` uses the mock transport; set
// VITE_RC_TRANSPORT=http to talk to a running `roomcal ui` through the proxy.
const backend = process.env.ROOMCAL_URL ?? "http://127.0.0.1:8790";

export default defineConfig({
  plugins: [
    react(),
    {
      name: "roomcal-font-notices",
      apply: "build",
      generateBundle() {
        for (const fileName of ["OFL-Geist.txt", "OFL-IBM-Plex.txt"]) {
          const source = readFileSync(new URL(`./src/assets/fonts/${fileName}`, import.meta.url));
          this.emitFile({ type: "asset", fileName, source });
        }
      },
    },
  ],
  base: "./",
  clearScreen: false,
  server: {
    port: 5790,
    strictPort: false,
    host: "127.0.0.1",
    proxy: { "/api": backend, "/files": backend },
  },
  preview: { port: 5791, strictPort: false, host: "127.0.0.1" },
  build: {
    target: "es2022",
    outDir: "../roomcal/web/dist",
    emptyOutDir: true,
    sourcemap: false,
    license: { fileName: "THIRD_PARTY_NOTICES.md" },
    chunkSizeWarningLimit: 800,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
