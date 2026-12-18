import { defineConfig } from 'vitest/config';

export default defineConfig({
  build: { target: 'esnext' },
  test: { include: ['tests/**/*.test.ts'] },
});
