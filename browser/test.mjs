// Runs WebGPU tests in Chrome on its software graphics driver, so every machine gives the same
// result. Uses the playwright-core installed in the directory the test runs from.
import { createRequire } from 'node:module';
import { extname } from 'node:path';

const { chromium } = createRequire(`${process.cwd()}/`)('playwright-core');

// CHROME_CHANNEL picks another build than the installed Chrome, such as Playwright's `chromium`.
export const launch = () => chromium.launch({
    channel: process.env.CHROME_CHANNEL ?? 'chrome',
    args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=vulkan', '--use-webgpu-adapter=swiftshader'],
});

// Opens a path on https://gpu.test/. `file` maps the paths with an extension to files, and the
// others get `html`.
export async function open(browser, path, file, html = '<canvas></canvas>') {
    const page = await browser.newPage();
    page.on('pageerror', console.error);
    await page.addInitScript(() => {
        window.gpuDevices = [];
        window.gpuErrors = [];
        const request = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = async function (info) {
            const device = await request.call(this, info);
            device.addEventListener('uncapturederror', ({ error }) => gpuErrors.push(error.message));
            gpuDevices.push(device);
            return device;
        };
    });
    await page.route('https://gpu.test/**', (route) => {
        const { pathname } = new URL(route.request().url());
        return route.fulfill(extname(pathname) ? { path: file(pathname) } : { contentType: 'text/html', body: html });
    });
    await page.goto(`https://gpu.test${path}`);
    return page;
}

// The errors that no error scope caught, from every device the page requested itself.
export const errors = (page) => page.evaluate(async () => {
    if (!gpuDevices.length) throw Error('the page requested no device');
    await Promise.all(gpuDevices.map((device) => device.queue.onSubmittedWorkDone()));
    return gpuErrors;
});

// Whether the browser frees what the page's global `name`, a WeakRef, points to.
export async function freed(page, name) {
    const session = await page.context().newCDPSession(page);
    for (let i = 0; i < 20; i++) {
        await session.send('HeapProfiler.collectGarbage');
        if (await page.evaluate((name) => window[name].deref() === undefined, name)) return true;
    }
    return false;
}
