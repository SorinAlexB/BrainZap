import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  poweredByHeader: false,
  reactStrictMode: true,
  // The packed book (content/generated) is read with fs at request time: ship it with every server function.
  outputFileTracingIncludes: { "/**": ["./content/generated/**/*"] },
  turbopack: { root: import.meta.dirname },
};

export default nextConfig;
