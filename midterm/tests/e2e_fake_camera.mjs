// 端對端測試：用 Edge/Chrome 的假相機模擬手機推流到 UNO Q，再開第二個分頁從 UNO Q 觀看。
// 不需要安裝任何套件（Node 22 以上內建 fetch 與 WebSocket）。
//
//   node tests/e2e_fake_camera.mjs
//   set UNOQ_URL=https://192.168.0.7:8889  （可選，預設就是這個）
//   set HOLD_SECONDS=30                    （可選，測完後繼續推流幾秒，方便同時測 pc/rtsp_viewer.py）
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const HOST = process.env.UNOQ_URL || 'https://192.168.0.7:8889';
const PATH_NAME = process.env.STREAM_PATH || 'e2e';
const HOLD = Number(process.env.HOLD_SECONDS || 0);
const candidates = [
  process.env.BROWSER,
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  '/usr/bin/chromium', '/usr/bin/google-chrome',
].filter(Boolean);
const browser = candidates.find(p => existsSync(p));
if (!browser) { console.error('找不到 Edge 或 Chrome，請用 BROWSER 環境變數指定路徑'); process.exit(2); }

const port = 9333;
const prof = mkdtempSync(join(tmpdir(), 'unoq-e2e-'));
const proc = spawn(browser, [
  '--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${prof}`,
  '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream',
  // 板子用的是自簽憑證，測試時略過憑證檢查
  '--ignore-certificate-errors', '--autoplay-policy=no-user-gesture-required', 'about:blank',
], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function devtools(path, method = 'GET') {
  for (let i = 0; i < 30; i++) {
    try { return await (await fetch(`http://127.0.0.1:${port}${path}`, { method })).json(); } catch { await sleep(500); }
  }
  throw new Error('連不到瀏覽器的 DevTools');
}

async function openTab(url) {
  const t = await devtools(`/json/new?${encodeURIComponent(url)}`, 'PUT');
  const ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise(r => (ws.onopen = r));
  let id = 0;
  const pending = new Map();
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
  };
  const evalJs = expr => new Promise(r => {
    const i = ++id;
    pending.set(i, m => r(m.result?.result?.value));
    ws.send(JSON.stringify({ id: i, method: 'Runtime.evaluate', params: { expression: expr, awaitPromise: true, returnByValue: true } }));
  });
  return { evalJs };
}

let code = 1;
try {
  console.log(`瀏覽器：${browser}`);
  console.log(`推流到 ${HOST}/${PATH_NAME}/publish`);
  const pub = await openTab(`${HOST}/${PATH_NAME}/publish`);
  await sleep(4000);
  // 選 H264，和手機上建議的設定一致
  await pub.evalJs(`(() => { const s = document.getElementById('video-codec'); const o = [...s.options].find(o => /h264/i.test(o.value)); if (o) s.value = o.value; return s.value; })()`)
    .then(v => console.log(`影像編碼：${v}`));
  await pub.evalJs(`document.getElementById('publish-button').click(), 'ok'`);
  await sleep(5000);

  console.log(`從 ${HOST}/${PATH_NAME} 觀看`);
  const view = await openTab(`${HOST}/${PATH_NAME}`);
  await sleep(8000);
  const r = JSON.parse(await view.evalJs(`JSON.stringify((() => { const v = document.querySelector('video'); return v ? { w: v.videoWidth, h: v.videoHeight, t: v.currentTime, paused: v.paused } : null; })())`));
  console.log('觀看端：', r);

  if (r && r.w > 0 && r.t > 1 && !r.paused) { console.log('通過：畫面有經過 UNO Q 傳到觀看端'); code = 0; }
  else console.log('失敗：觀看端沒有收到畫面');

  if (HOLD > 0) { console.log(`繼續推流 ${HOLD} 秒…`); await sleep(HOLD * 1000); }
} catch (e) {
  console.error('錯誤：', e.message);
} finally {
  proc.kill();
  await sleep(500);
  process.exit(code);
}
