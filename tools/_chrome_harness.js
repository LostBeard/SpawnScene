// Isolated Chrome for SpawnScene browser gates.
//
// Gates must NOT run in the developer's own browser. Doing so leaks tabs into it, competes for
// the GPU they are using, requires them to have launched with --remote-debugging-port, and a
// publish mid-run white-pages whatever they had open. This launches a separate Chrome with its
// own profile and debug port, and kills exactly the PID it started (never by image name - that
// would take down the daily browser).
//
// Uses the INSTALLED Chrome, not a bundled Chromium: bundled Chromium falls back to SOFTWARE
// WebGPU, which makes every timing and some behaviour unrepresentative.

const http = require('http');
const os = require('os');
const path = require('path');
const fs = require('fs');
const { spawn } = require('child_process');

const CHROME = process.env.SPAWNSCENE_CHROME
  || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
// Agent split on one machine: Trip 9223, Tuvok 9224 (set SPAWNSCENE_CDP_PORT). Sharing a
// port used to silently attach and then one agent would kill or starve the other's GPU run.
const PORT = parseInt(process.env.SPAWNSCENE_CDP_PORT || '9223', 10);
// Opt-in only. Default is launch-our-own: attaching to "whatever is on 9223" is how Trip and
// Tuvok ended up driving the same Chrome (and blaming each other when it died).
const ATTACH = process.env.SPAWNSCENE_CDP_ATTACH === '1';
// The static app server. Same agent split as the CDP port: a second agent's server on 8080 is
// not yours to kill, so serve your own publish on another port and point the tools at it.
const APP_PORT = parseInt(process.env.SPAWNSCENE_APP_PORT || '8080', 10);
// SPAWNSCENE_APP_URL: a full origin instead (e.g. an HTTPS test subdomain through the LAN proxy).
const APP = process.env.SPAWNSCENE_APP_URL || `http://127.0.0.1:${APP_PORT}`;

function probe(port) {
  return new Promise((res) => {
    const req = http.get(`http://127.0.0.1:${port}/json/version`, r => {
      let d = ''; r.on('data', c => d += c);
      r.on('end', () => { try { res(JSON.parse(d)); } catch { res(null); } });
    });
    req.on('error', () => res(null));
    req.setTimeout(700, () => { req.destroy(); res(null); });
  });
}

/**
 * PIDs of the LIVE Chrome processes whose command line uses this exact profile directory (WMI; Windows). Live = also seen by
 * Get-Process: an exited Chrome can stay listed by WMI while another process (its crash handler) holds a handle to it, and such
 * a zombie holds no profile lock - counting it would refuse every later launch (measured 2026-11-28).
 */
function profileHolders(profile) {
  if (process.platform !== 'win32') return [];
  const needle = `--user-data-dir=${profile}`.toLowerCase();
  try {
    const out = require('child_process').execFileSync('powershell.exe', ['-NoProfile', '-Command',
      "$live = @(Get-Process chrome -ErrorAction SilentlyContinue | ForEach-Object { $_.Id }); " +
      "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $live -contains $_.ProcessId } | " +
      "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"],
      { encoding: 'utf8', windowsHide: true, timeout: 30000 });
    return out.split(/\r?\n/).filter(Boolean).map(l => l.split('\t'))
      .filter(([, cmd]) => (cmd || '').toLowerCase().replace(/"/g, '').includes(needle))
      .map(([pid]) => Number(pid)).filter(Boolean);
  } catch { return []; }
}

/** Kill a process and its descendants by PID (never by image name). */
function killTree(pid) {
  try {
    if (process.platform === 'win32')
      require('child_process').execFileSync('taskkill', ['/F', '/T', '/PID', String(pid)], { stdio: 'ignore', windowsHide: true });
    else process.kill(pid);
  } catch { /* already gone */ }
}

/**
 * Ensure a debuggable Chrome is available.
 * Returns { port, endpoint, close() }. close() is a no-op if we attached to an existing one:
 * never kill a browser this process did not start.
 */
async function ensureChrome({ headless = false } = {}) {
  const existing = await probe(PORT);
  if (existing) {
    if (ATTACH) {
      console.log(`[chrome] attaching to existing instance on ${PORT} (SPAWNSCENE_CDP_ATTACH=1)`);
      return { port: PORT, endpoint: existing.webSocketDebuggerUrl, close: async () => {} };
    }
    throw new Error(
      `Chrome already answers on CDP port ${PORT}. Another agent (or a leftover harness) owns ` +
      `it - do NOT attach by default. Free that port, or set SPAWNSCENE_CDP_PORT to a free one ` +
      `(Trip=9223, Tuvok=9224). SPAWNSCENE_CDP_ATTACH=1 only when you mean to share.`);
  }

  // The profile holds OPFS: downloaded models (DAv3, LaMa, MI-GAN, matchers) and saved projects, GBs over a run. Never on C:
  // (TJ 2026-11-27: the OS drive nearly filled from browser model data). SPAWNSCENE_PROFILE_ROOT picks the folder; the default is
  // T:\_harness_profiles on TJ's machines, falling back to the temp dir only where T: does not exist.
  const profileRoot = process.env.SPAWNSCENE_PROFILE_ROOT
    || (fs.existsSync('T:\\') ? 'T:\\_harness_profiles' : os.tmpdir());
  const profile = path.join(profileRoot, `spawnscene-harness-${PORT}`);
  console.log(`[chrome] profile ${profile}`);
  // A Chrome still running on this profile (a previous run's process that outlived its close) makes a second launch hit
  // "profile error" - a dialog on TJ's desktop (2026-11-28). Refuse instead; the leftovers are named so they can be killed.
  // A process still EXITING is normal right after a previous run's close (2026-11-29: the gate's last Chrome process left ~6 s
  // after its close sweep gave up, and the next four runs of the chain were refused). Give it 15 s before calling it stuck.
  let holders = profileHolders(profile);
  for (let i = 0; holders.length > 0 && i < 30; i++) {
    await new Promise(r => setTimeout(r, 500));
    holders = profileHolders(profile);
  }
  if (holders.length > 0)
    throw new Error(`[chrome] ${holders.length} Chrome process(es) still run on ${profile} (PIDs ${holders.join(', ')}) - ` +
      'a previous harness run did not exit cleanly. Kill those PIDs (they use only this harness profile) and rerun.');
  fs.mkdirSync(profile, { recursive: true });

  const args = [
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-background-timer-throttling',
    '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows',
    // Keep OPFS across runs in this profile so a generated scene can be reused.
    'about:blank',
  ];
  if (headless) args.unshift('--headless=new');
  // SPAWNSCENE_CHROME_EXTENSION=<unpacked dir>: load an extension, e.g. Meta's Immersive Web Emulator
  // (_scratch/iwe/ext) for WebXR without a headset. Branded Chrome ignores --load-extension since 137 unless the
  // DisableLoadExtensionCommandLineSwitch feature is turned off. Use its own CDP port: the profile is per port.
  const extension = process.env.SPAWNSCENE_CHROME_EXTENSION;
  if (extension) {
    args.unshift(`--load-extension=${path.resolve(extension)}`, '--disable-features=DisableLoadExtensionCommandLineSwitch');
    console.log(`[chrome] loading extension ${path.resolve(extension)}`);
  }
  // SPAWNSCENE_CHROME_HIGH_GPU_MEM=1: lift Chrome's GPU-process job memory limit. On Windows it scales with system RAM -
  // 8 GB at <= 16 GB RAM (this box: 15.7 GB), 16/32/64 GB above - and WebGPU allocations count against it (the GPU
  // process's private bytes track VRAM 1:1). Past it the GPU process is killed: "GpuProcessHost: The GPU process died
  // due to out of memory" in chrome://gpu, "A valid external Instance reference no longer exists" in the page. Every
  // device loss on record (b17..c4) was this, at ~8.0 GB, on a 12 GB card. Off by default: users have the limit.
  // (sandbox/policy/win/sandbox_win.cc GetJobMemoryLimit, Chrome 151: kWinSboxHighGPUJobMemoryLimits -> 1 TB.)
  if (process.env.SPAWNSCENE_CHROME_HIGH_GPU_MEM === '1') {
    args.unshift('--enable-features=WinSboxHighGPUJobMemoryLimits');
    console.log('[chrome] GPU process job memory limit lifted (WinSboxHighGPUJobMemoryLimits)');
  }
  // SPAWNSCENE_CHROME_UNCAPPED=1: no vsync, no frame-rate cap, so requestAnimationFrame runs as fast as the GPU
  // allows and the app's FPS measures render cost (the &fpslog=1 line), not the display's refresh.
  if (process.env.SPAWNSCENE_CHROME_UNCAPPED === '1') {
    args.unshift('--disable-gpu-vsync', '--disable-frame-rate-limit');
    console.log('[chrome] vsync and the frame-rate limit are off');
  }
  // SPAWNSCENE_CHROME_LOG=<file>: Chrome's own log (browser + GPU process). The page only ever sees
  // "A valid external Instance reference no longer exists" when the GPU process drops its Dawn
  // instance; WHY (D3D12 DEVICE_REMOVED hresult, GPU process exit code, Dawn OOM) is logged
  // GPU-process-side and is unreachable from CDP. --v=1 is what makes GpuProcessHost say why.
  const chromeLog = process.env.SPAWNSCENE_CHROME_LOG;
  if (chromeLog) {
    args.unshift('--enable-logging', `--log-file=${path.resolve(chromeLog)}`, '--v=1');
    console.log(`[chrome] logging to ${path.resolve(chromeLog)}`);
  }

  console.log(`[chrome] launching ${path.basename(CHROME)} on ${PORT} (profile ${profile})`);
  const child = spawn(CHROME, args, { detached: false, stdio: 'ignore' });

  const deadline = Date.now() + 30000;
  while (Date.now() < deadline) {
    const v = await probe(PORT);
    if (v) {
      console.log(`[chrome] ready: ${v.Browser}`);
      return {
        port: PORT,
        endpoint: v.webSocketDebuggerUrl,
        close: async () => {
          try {
            // Ask politely first so the profile is flushed, then make sure it is gone.
            await new Promise(res => http.get(`http://127.0.0.1:${PORT}/json/close`, r => { r.resume(); r.on('end', res); }).on('error', () => res()));
          } catch { /* ignore */ }
          // The whole tree, then anything still on this run's profile: killing only child.pid left a second browser process of
          // the same profile alive (2026-11-28), and the next run's launch on that profile raised Chrome's "profile error"
          // dialog. Every process on this profile is this harness's own (the profile is per port and per harness).
          killTree(child.pid);
          for (let i = 0; i < 40; i++) {   // 10 s: a GPU process can take several seconds to exit after its browser
            const left = profileHolders(profile);
            if (left.length === 0) break;
            left.forEach(killTree);
            await new Promise(r => setTimeout(r, 250));
          }
          const stuck = profileHolders(profile);
          console.log(stuck.length === 0
            ? '[chrome] closed the instance this run launched (no process left on its profile)'
            : `[chrome] WARNING: ${stuck.length} process(es) still on ${profile}: ${stuck.join(', ')}`);
        },
      };
    }
    await new Promise(r => setTimeout(r, 400));
  }
  killTree(child.pid);
  profileHolders(profile).forEach(killTree);
  throw new Error(`Chrome did not expose CDP on ${PORT} within 30s`);
}

module.exports = { ensureChrome, probe, PORT, APP, APP_PORT };
