import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#0B1221",
          900: "#111C33",
          800: "#1B2A4A",
          700: "#24375E",
        },
        brand: {
          700: "#5B21B6",
          600: "#6D28D9",
          500: "#7C3AED",
          400: "#A78BFA",
          100: "#EDE9FE",
          50: "#F5F3FF",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
