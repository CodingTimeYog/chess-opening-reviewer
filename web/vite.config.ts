import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// GitHub Pages serves the site under /<repo>/, so the Pages build sets VITE_BASE.
// Locally the app lives at the root of http://localhost:5173.
export default defineConfig({
  base: process.env.VITE_BASE ?? "/",
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  test: { environment: "node" },
});
