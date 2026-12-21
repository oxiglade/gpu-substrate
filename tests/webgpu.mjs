import assert from 'node:assert/strict';
import { chromium } from 'playwright-core';

const browser = await chromium.launch({
    channel: 'chrome',
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=vulkan'],
});
try {
    const page = await browser.newPage();
    page.on('pageerror', console.error);
    await page.route('https://gpu.test/*', route => {
        const path = new URL(route.request().url()).pathname;
        return route.fulfill({path: `target/browser${path}`});
    });
    await page.goto('https://gpu.test/rebind.html');
    await page.waitForFunction(() => document.querySelector('#result').textContent !== 'Running');
    const result = await page.locator('#result').textContent();
    console.log(result);
    assert.match(result, /^PASS /);
} finally {
    await browser.close();
}
