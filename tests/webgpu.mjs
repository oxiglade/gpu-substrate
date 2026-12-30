import assert from 'node:assert/strict';
import { errors, freed, launch, open } from '../browser/test.mjs';

const browser = await launch();
try {
    const page = await open(browser, '/rebind.html', path => `target/browser${path}`);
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
    assert(await freed(page, 'visited'), 'the closed page is still in memory');

    // An error that no scope catches fails a test.
    const other = await open(browser, '/');
    await other.evaluate(async () => { window.device = await (await navigator.gpu.requestAdapter()).requestDevice(); });
    assert.deepEqual(await errors(other), []);
    await other.evaluate(() => { device.createBuffer({size: 4, usage: 0}); });
    assert.equal((await errors(other)).length, 1);
} finally {
    await browser.close();
}
