// Offline check of the phone page's browser check and "Open in Chrome" link (site/index.html):
// runs the page's own browserKind / chromeIntentUrl in a sandbox.
//   node open-in-chrome.test.mjs
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';

const html = readFileSync(new URL('./site/index.html', import.meta.url), 'utf8');
const code = html.slice(html.indexOf('// browser check'), html.indexOf('const BROWSER'));
assert.ok(code.includes('function chromeIntentUrl'), 'browser check section not found in site/index.html');
const ctx = { URL, encodeURIComponent };
vm.createContext(ctx);
vm.runInContext(code + ';this.browserKind = browserKind; this.chromeIntentUrl = chromeIntentUrl;', ctx);
const { browserKind, chromeIntentUrl } = ctx;

const UA = {
  chrome: 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Mobile Safari/537.36',
  samsung: 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/29.0 Chrome/136.0.0.0 Mobile Safari/537.36',
  firefox: 'Mozilla/5.0 (Android 15; Mobile; rv:145.0) Gecko/145.0 Firefox/145.0',
  edge: 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Mobile Safari/537.36 EdgA/142.0.0.0',
  opera: 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Mobile Safari/537.36 OPR/92.0.0.0',
  ddg: 'Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/142.0.0.0 Mobile Safari/537.36 DuckDuckGo/5',
  webview: 'Mozilla/5.0 (Linux; Android 15; K; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/142.0.0.0 Mobile Safari/537.36',
  iphone: 'Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.6 Mobile/15E148 Safari/604.1',
  desktop: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36',
};
const chromeBrands = [{ brand: 'Chromium', version: '142' }, { brand: 'Google Chrome', version: '142' }, { brand: 'Not_A Brand', version: '99' }];
const samsungBrands = [{ brand: 'Chromium', version: '136' }, { brand: 'Samsung Internet', version: '29' }, { brand: 'Not.A/Brand', version: '99' }];

assert.equal(browserKind(UA.chrome), 'android-chrome');
assert.equal(browserKind(UA.chrome, chromeBrands), 'android-chrome');
assert.equal(browserKind(UA.chrome, samsungBrands), 'android-other', 'brands win over a Chrome-looking UA');
assert.equal(browserKind(UA.samsung), 'android-other');
assert.equal(browserKind(UA.samsung, samsungBrands), 'android-other');
for (const k of ['firefox', 'edge', 'opera', 'ddg', 'webview']) assert.equal(browserKind(UA[k]), 'android-other', k);
assert.equal(browserKind(UA.iphone), 'ios');
assert.equal(browserKind(UA.desktop, chromeBrands), 'other');

const room = '0123456789abcdef0123456789abcdef';
assert.equal(
  chromeIntentUrl(`https://headcam.example.com/?room=${room}&relay=x#frag`),
  `intent://headcam.example.com/?room=${room}&relay=x#Intent;scheme=https;package=com.android.chrome;`
    + `S.browser_fallback_url=https%3A%2F%2Fheadcam.example.com%2F%3Froom%3D${room}%26relay%3Dx%26nochrome%3D1;end`,
);
assert.equal(chromeIntentUrl(`https://h.example.com/p/index.html?room=${room}`).split('#Intent;')[0], `intent://h.example.com/p/index.html?room=${room}`);
console.log('open-in-chrome: ok');
