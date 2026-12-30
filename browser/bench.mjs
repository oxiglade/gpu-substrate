// Times a page in any browser on any machine, with nothing but Node installed.
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';

const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };

// Serves `root`, starts `command` with the page's address in place of `{url}`, and returns the JSON
// that the page posts back. `slow` divides the speed of the page's main thread, and needs a Chromium
// browser with --remote-debugging-port=0. For Safari's engine, compile webkit.m on a Mac and use it
// as the browser. After `timeout` seconds, or if the browser exits, the result only has `failed`.
export async function run([command, ...args], { root, query, slow, timeout }) {
    let finish;
    const finished = new Promise((resolve) => (finish = resolve));
    const server = createServer(async (request, response) => {
        const { pathname } = new URL(request.url, 'http://localhost');
        if (request.method === 'POST') {
            const chunks = [];
            for await (const chunk of request) chunks.push(chunk);
            response.end();
            return finish(JSON.parse(Buffer.concat(chunks)));
        }
        // Isolation gives the page a finer clock.
        const isolated = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };
        try {
            const file = join(root, normalize(pathname === '/' ? '/index.html' : pathname));
            const body = readFileSync(file);
            response.writeHead(200, { 'Content-Type': types[extname(file)] ?? 'text/plain', ...isolated }).end(body);
        } catch {
            response.writeHead(404).end();
        }
    });
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const url = `http://localhost:${server.address().port}/?${new URLSearchParams(query)}`;

    args = args.map((a) => a.replace('{url}', slow > 1 ? 'about:blank' : url));
    const browser = spawn(command, args, { stdio: ['ignore', 'inherit', 'pipe'], detached: true });
    let log = '';
    const debug = new Promise((resolve) =>
        browser.stderr.on('data', (data) => {
            log += data;
            const address = log.match(/DevTools listening on (\S+)/);
            if (address) resolve(address[1]);
        }));
    browser.on('exit', (code) => finish({ failed: `the browser exited with ${code}\n${log.slice(-4000)}` }));
    if (slow > 1) debug.then((address) => throttle(address, slow, url));
    const timer = setTimeout(() => finish({ failed: `timed out\n${log.slice(-4000)}` }), 1000 * timeout);
    const result = await finished;
    clearTimeout(timer);
    try {
        process.kill(-browser.pid, 'SIGKILL');
    } catch {}
    server.close();
    return { result, log: log.slice(-4000) };
}

async function throttle(address, rate, url) {
    const pages = await (await fetch(`http://${new URL(address).host}/json/list`)).json();
    const socket = new WebSocket(pages.find((p) => p.type === 'page').webSocketDebuggerUrl);
    await new Promise((resolve) => (socket.onopen = resolve));
    const send = (id, method, params) =>
        new Promise((resolve) => {
            socket.addEventListener('message', ({ data }) => JSON.parse(data).id === id && resolve());
            socket.send(JSON.stringify({ id, method, params }));
        });
    await send(1, 'Emulation.setCPUThrottlingRate', { rate });
    await send(2, 'Page.navigate', { url });
}

// The median and a 95% interval for it, from resampling the values.
export function middle(values) {
    const median = (v) => v.toSorted((a, b) => a - b)[v.length >> 1];
    const draws = Array.from({ length: 2000 }, () => median(values.map(() => values[Math.floor(Math.random() * values.length)])));
    draws.sort((a, b) => a - b);
    return [median(values), draws[50], draws[1949]].map((v) => v.toFixed(3));
}
