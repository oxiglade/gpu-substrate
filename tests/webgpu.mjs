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

    // A closed page must not stay in memory because it borrowed a device that lives on.
    assert(await page.evaluate(async () => {
        window.device = await (await navigator.gpu.requestAdapter()).requestDevice();
        const frame = document.createElement('iframe');
        frame.src = '/rebind.html#frame';
        document.body.append(frame);
        while (!frame.contentWindow.visit) await new Promise(r => setTimeout(r, 20));
        const right = await frame.contentWindow.visit(device);
        window.visited = new WeakRef(frame.contentWindow.visit);
        frame.remove();
        return right;
    }));
    const session = await page.context().newCDPSession(page);
    let kept = true;
    for (let i = 0; i < 20 && kept; i++) {
        await session.send('HeapProfiler.collectGarbage');
        kept = await page.evaluate(() => window.visited.deref() !== undefined);
    }
    assert(!kept, 'the closed page is still in memory');
} finally {
    await browser.close();
}
