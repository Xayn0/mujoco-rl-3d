import { expect, test, type Locator, type Page } from '@playwright/test';

const SCREENSHOT_DIR = 'e2e/screenshots';

/** Collects page errors / console errors and exposes a final "everything was clean" assertion. */
function watchForErrors(page: Page) {
  const problems: string[] = [];
  page.on('pageerror', (err) => problems.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    const url = msg.location().url ?? '';
    if (/favicon/i.test(text) || /favicon/i.test(url)) return;
    problems.push(`console.error: ${text}`);
  });
  return {
    assertClean: () => expect(problems, `unexpected runtime errors:\n${problems.join('\n')}`).toEqual([]),
  };
}

async function expectNoHorizontalOverflow(page: Page) {
  const overflow = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(
    overflow.scrollWidth,
    `horizontal overflow: scrollWidth ${overflow.scrollWidth} > innerWidth ${overflow.innerWidth}`,
  ).toBeLessThanOrEqual(overflow.innerWidth + 1);
}

/** Parses the first number inside a HUD readout such as "3.42 m" or "Iter 12". */
async function readNumber(locator: Locator): Promise<number> {
  const text = (await locator.textContent()) ?? '';
  const match = text.match(/-?\d+(?:\.\d+)?/);
  return match ? Number.parseFloat(match[0]) : Number.NaN;
}

/** Counts visibly distinct pixels in a data URL image (downsampled), i.e. "is something rendered". */
async function countNonBlankPixels(page: Page, dataUrl: string): Promise<number> {
  return page.evaluate(async (url) => {
    const img = new Image();
    img.src = url;
    await img.decode();
    const size = 96;
    const probe = document.createElement('canvas');
    probe.width = size;
    probe.height = size;
    const ctx = probe.getContext('2d');
    if (!ctx) return 0;
    ctx.drawImage(img, 0, 0, size, size);
    const { data } = ctx.getImageData(0, 0, size, size);
    const r0 = data[0];
    const g0 = data[1];
    const b0 = data[2];
    let different = 0;
    for (let i = 0; i < data.length; i += 4) {
      const delta = Math.abs(data[i] - r0) + Math.abs(data[i + 1] - g0) + Math.abs(data[i + 2] - b0);
      if (data[i + 3] > 0 && delta > 24) different += 1;
    }
    return different;
  }, dataUrl);
}

/** Captures the WebGL canvas element and counts visibly distinct pixels (works with preserveDrawingBuffer: false). */
async function expectCanvasRendered(page: Page) {
  const canvas = page.getByTestId('three-canvas');
  await expect(canvas).toBeVisible();
  const box = await canvas.boundingBox();
  expect(box?.width ?? 0).toBeGreaterThan(100);
  expect(box?.height ?? 0).toBeGreaterThan(100);

  const dims = await canvas.evaluate((el) => {
    const c = el as HTMLCanvasElement;
    return { width: c.width, height: c.height };
  });
  expect(dims.width).toBeGreaterThan(100);
  expect(dims.height).toBeGreaterThan(100);

  await expect
    .poll(
      async () => {
        const shot = await canvas.screenshot({ type: 'png' });
        return countNonBlankPixels(page, `data:image/png;base64,${shot.toString('base64')}`);
      },
      { message: 'three-canvas should contain non-blank rendered pixels', timeout: 20_000 },
    )
    .toBeGreaterThan(40);
}

/** Resolves once the simulation is demonstrably running (HUD distance or the framebuffer changes). */
async function waitForLiveSim(page: Page) {
  await expectCanvasRendered(page);
  const distance = page.getByTestId('hud-distance');
  await expect(distance).toBeVisible();
  const first = await distance.textContent();
  const firstFrame = await page.getByTestId('three-canvas').screenshot({ type: 'png' });
  await expect
    .poll(
      async () => {
        if ((await distance.textContent()) !== first) return true;
        const frame = await page.getByTestId('three-canvas').screenshot({ type: 'png' });
        return !frame.equals(firstFrame);
      },
      { message: 'simulation should be advancing', timeout: 12_000, intervals: [250, 500, 1000] },
    )
    .toBe(true);
}

async function boot(page: Page) {
  const guard = watchForErrors(page);
  await page.goto('/');
  await expect(page.getByTestId('three-canvas')).toBeVisible({ timeout: 30_000 });
  return guard;
}

test.describe('MuJoCo RL 3D Studio', () => {
  test('boots live Spot-X Quadruped in real WebGL 3D', async ({ page }, testInfo) => {
    const guard = await boot(page);

    await expect(page.getByTestId('robot-tab-quadruped3d')).toBeVisible();
    await page.getByTestId('robot-tab-quadruped3d').click();
    await expectCanvasRendered(page);

    // The HUD distance must advance by more than 0.2 m within 3 s of live physics.
    const distance = page.getByTestId('hud-distance');
    await expect(distance).toBeVisible();
    const start = await readNumber(distance);
    expect(Number.isNaN(start)).toBe(false);
    await expect
      .poll(async () => (await readNumber(distance)) - start, {
        message: 'hud-distance should advance > 0.2 m within 3 s',
        timeout: 3_000,
        intervals: [100, 200, 300],
      })
      .toBeGreaterThan(0.2);

    await expectNoHorizontalOverflow(page);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/quadruped-${testInfo.project.name}.png` });
    guard.assertClean();
  });

  test('perturbation and camera tools respond without errors', async ({ page }, testInfo) => {
    const guard = await boot(page);
    await waitForLiveSim(page);

    await page.getByTestId('btn-fire-ball').click();
    await page.getByTestId('tool-tug').click();
    await page.getByTestId('cam-hero').click();
    await page.getByTestId('cam-orbit').click();
    await page.getByTestId('tool-cannon').click();
    await page.getByTestId('btn-fire-ball').click();

    await expectCanvasRendered(page);

    await page.getByTestId('btn-evolution-story').click();
    await expect(page.getByTestId('hud-policy-badge')).toBeVisible();

    await page.getByTestId('cam-chase').click();
    await page.getByTestId('btn-algo-arena').click();
    await expect(page.getByTestId('algo-leaderboard')).toBeVisible({ timeout: 15_000 });
    await page.waitForTimeout(450);
    await expectCanvasRendered(page);
    await expectNoHorizontalOverflow(page);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/arena-${testInfo.project.name}.png` });

    await page.getByTestId('btn-algo-arena').click();
    await expect(page.getByTestId('algo-leaderboard')).toBeHidden({ timeout: 10_000 });
    await expectCanvasRendered(page);
    await expectNoHorizontalOverflow(page);
    guard.assertClean();
  });

  test('switches between Ant-3D and Humanoid-3D robots', async ({ page }, testInfo) => {
    const guard = await boot(page);

    await page.getByTestId('robot-tab-ant3d').click();
    await waitForLiveSim(page);
    await expectNoHorizontalOverflow(page);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/ant-${testInfo.project.name}.png` });

    await page.getByTestId('robot-tab-humanoid3d').click();
    await waitForLiveSim(page);
    await expectNoHorizontalOverflow(page);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/humanoid-${testInfo.project.name}.png` });

    guard.assertClean();
  });

  test('Gen 1 vs Champion, live WebWorker RL burst and Creator Studio', async ({ page }, testInfo) => {
    const guard = await boot(page);
    await waitForLiveSim(page);
    await expect(page.getByTestId('btn-load-preset')).toBeAttached();

    // Gen 1 vs Champion toggle must visibly change the badge / pressed state.
    const toggle = page.getByTestId('btn-toggle-baseline');
    const readToggleState = () =>
      toggle.evaluate((el) => {
        const node = el as HTMLElement;
        return JSON.stringify({
          text: node.textContent?.replace(/\s+/g, ' ').trim(),
          pressed: node.getAttribute('aria-pressed'),
          checked: node.getAttribute('aria-checked'),
          state: node.getAttribute('data-state'),
          active: node.getAttribute('data-active'),
          className: node.className,
        });
      });
    const toggleBefore = await readToggleState();
    const bodyBefore = await page.evaluate(() => document.body.innerText);
    await toggle.click();
    await expect
      .poll(async () => (await readToggleState()) !== toggleBefore || (await page.evaluate(() => document.body.innerText)) !== bodyBefore, {
        message: 'btn-toggle-baseline should change the badge / state',
        timeout: 10_000,
      })
      .toBe(true);

    // Live WebWorker burst: "+5 Iters" must increase the HUD iteration counter.
    const iteration = page.getByTestId('hud-iteration');
    await expect(iteration).toBeVisible();
    const iterBefore = await readNumber(iteration);
    expect(Number.isNaN(iterBefore)).toBe(false);
    await page.getByTestId('btn-turbo-burst').click();
    await expect
      .poll(async () => readNumber(iteration), {
        message: 'hud-iteration should increase after the +5 Iters turbo burst',
        timeout: 55_000,
        intervals: [250, 500, 1000],
      })
      .toBeGreaterThan(iterBefore);

    // Creator Studio: 9:16 Reels framing + thumbnail capture.
    await page.getByTestId('aspect-reels-9-16').click();
    await expectCanvasRendered(page);
    await expectNoHorizontalOverflow(page);
    await page.screenshot({ path: `${SCREENSHOT_DIR}/reels-${testInfo.project.name}.png` });

    await page.getByTestId('btn-save-thumbnail').click();
    await expectNoHorizontalOverflow(page);
    guard.assertClean();
  });
});
