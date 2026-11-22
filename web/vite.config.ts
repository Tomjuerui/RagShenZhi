import vue from "@vitejs/plugin-vue";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, ".", "");
  return {
    plugins: [vue()],
    server: {
      port: 5173,
      proxy: {
        "/api": env.VITE_API_PROXY || "http://127.0.0.1:8000",
      },
    },
  };
});
