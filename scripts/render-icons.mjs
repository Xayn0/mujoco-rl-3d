#!/usr/bin/env node
/**
 * Renders public/icon.svg into real RGBA PNG icons (192 + 512) with Playwright Chromium.
 * Usage: node scripts/render-icons.mjs
 */
import { readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const PUBLIC_DIR = join(ROOT, 'public');
const SVG_PATH = join(PUBLIC_DIR, 'icon.svg');
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const TARGETS = [
  { size: 192, file: 'icon-192.png' },
  { size: 512, file: 'icon-512.png' },
];

async function main() {
  const svgMarkup = readFileSync(SVG_PATH, 'utf8');
  const html = `<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <style>
      html, body { margin: 0; padding: 0; width: 100%; height: 100%; background: transparent; overflow: hidden; }
      svg { display: block; width: 100%; height: 100%; }
    </style>
  </head>
  <body>${svgMarkup}</body>
</html>`;

  const browser = await chromium.launch();
  try {
    for (const { size, file } of TARGETS) {
      const page = await browser.newPage({ viewport: { width: size, height: size }, deviceScaleFactor: 1 });
      await page.setContent(html, { waitUntil: 'load' });
      const outPath = join(PUBLIC_DIR, file);
      // omitBackground keeps the rounded corners transparent (real RGBA output).
      await page.screenshot({ path: outPath, type: 'png', omitBackground: true });
      await page.close();
      const head = readFileSync(outPath).subarray(0, 8);
      if (!head.equals(PNG_SIGNATURE)) throw new Error(`${file} is not a valid PNG`);
      console.log(`[render-icons] wrote public/${file} (${size}x${size})`);
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error('[render-icons] failed:', err);
  process.exit(1);
});
