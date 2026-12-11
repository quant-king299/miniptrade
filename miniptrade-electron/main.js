// MiniPTrade Electron 外壳主进程
// 对齐 SimTradeDesk 技术路线：Electron 主进程 spawn Python 后端 + 打开后端 URL
const { app, BrowserWindow, dialog, ipcMain, Menu } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

// ============ 配置 ============
const BACKEND = path.join(process.resourcesPath, 'backend', 'miniptrade-server',
  process.platform === 'win32' ? 'miniptrade-server.exe' : 'miniptrade-server');
const PYTHON = app.isPackaged ? BACKEND : process.env.MINIPTRADE_PYTHON || path.join(__dirname, '..', '.venv',
  ...(process.platform === 'win32' ? ['Scripts', 'python.exe'] : ['bin', 'python']));
const SERVER = path.join(__dirname, '..', 'miniptrade-server', 'server.py');
const PORT = Number(process.env.MINIPTRADE_PORT || 8902);
const APP_ORIGIN = 'http://127.0.0.1:' + PORT;

function isAppUrl(url) {
  try { return new URL(url).origin === APP_ORIGIN; }
  catch { return false; }
}

let serverProcess = null;
let serverShouldRun = false;
let isQuitting = false;
let mainWindow = null;

ipcMain.handle('choose-duckdb', async (event) => {
  if (event.sender !== mainWindow?.webContents ||
      event.senderFrame !== event.sender.mainFrame || !isAppUrl(event.senderFrame?.url)) return null;
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openFile'],
    filters: [{ name: 'DuckDB', extensions: ['duckdb', 'ddb'] }]
  });
  return result.filePaths[0] || null;
});

// ---------- 端口检查 ----------
async function waitServerReady(port, timeoutMs = 60000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (await isServerReady(port)) return true;
    await new Promise(r => setTimeout(r, 500));
  }
  return false;
}

// 通过 HTTP /api/health 探测后端真就绪(而非端口只被占用)
function isServerReady(port) {
  return new Promise((resolve) => {
    const req = require('http').request({
      host: '127.0.0.1', port, path: '/api/health', timeout: 1500, method: 'GET'
    }, (res) => {
      res.setEncoding('utf8');
      let body = '';
      res.on('data', chunk => {
        body += chunk;
        if (body.length > 4096) { res.destroy(); resolve(false); }
      });
      res.on('error', () => resolve(false));
      res.on('end', () => {
        try {
          const health = JSON.parse(body);
          resolve(res.statusCode === 200 && health.engine === 'miniptrade' && health.status === 'ok');
        } catch { resolve(false); }
      });
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => { req.destroy(); resolve(false); });
    req.end();
  });
}

function startServer() {
  serverShouldRun = true;
  console.log('[mini] 启动 Python 后端...');
  const args = ['--port', String(PORT)];
  if (!app.isPackaged) args.unshift(SERVER);
  serverProcess = spawn(PYTHON, args, {
    cwd: app.isPackaged ? app.getPath('userData') : path.dirname(SERVER),
    windowsHide: true,
    stdio: ['ignore', 'pipe', 'pipe']
  });
  serverProcess.stdout.on('data', d => console.log('[server]', d.toString().trim()));
  serverProcess.once('error', error => {
    serverShouldRun = false;
    console.error('[server]', error.message);
  });
  serverProcess.stderr.on('data', d => console.log('[server-err]', d.toString().trim()));
  serverProcess.on('exit', (code) => {
    console.log('[server] 退出 code=', code);
    if (!isQuitting && serverShouldRun) {
      console.log('[server] 意外退出, 2 秒后重启...');
      setTimeout(() => { if (!isQuitting && serverShouldRun) startServer(); }, 2000);
    }
  });
}

function killServer() {
  serverShouldRun = false;
  if (serverProcess && !serverProcess.killed) {
    try { serverProcess.kill(); } catch (e) {}
  }
  serverProcess = null;
}

// ---------- 窗口 ----------
function createWindow() {
  const version = app.getVersion();
  const title = 'MiniPTrade 本地回测客户端 · v' + version;
  mainWindow = new BrowserWindow({
    icon: path.join(__dirname, 'icon.png'),
    width: 1400,
    height: 900,
    show: false,
    title,
    autoHideMenuBar: true,
    webPreferences: {
      nodeIntegration: false,
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true
    }
  });
  mainWindow.once('ready-to-show', () => mainWindow.show());
  mainWindow.webContents.on('context-menu', (_event, params) => {
    if (!params.isEditable) return;
    Menu.buildFromTemplate([{ role: 'paste', label: '粘贴' }]).popup({ window: mainWindow });
  });
  mainWindow.webContents.on('before-input-event', (event, input) => {
    if (input.type !== 'keyDown' || input.key.toLowerCase() !== 'v' ||
        !(process.platform === 'darwin' ? input.meta : input.control) ||
        input.alt || input.shift) return;
    event.preventDefault();
    mainWindow.webContents.paste();
  });
  mainWindow.on('closed', () => { mainWindow = null; });
  // 只允许导航到后端地址, 拦截外部导航
  const guardNavigation = (event, url) => {
    if (!isAppUrl(url)) event.preventDefault();
  };
  mainWindow.webContents.on('will-navigate', guardNavigation);
  mainWindow.webContents.on('will-redirect', guardNavigation);
  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  // 打开后端 HTTP 页面(前端已用相对路径 /api 连后端)
  mainWindow.on('page-title-updated', event => event.preventDefault());
  mainWindow.loadURL(APP_ORIGIN + '/?desktopVersion=' + encodeURIComponent(version));
  return mainWindow;
}

// ---------- 生命周期 ----------
app.whenReady().then(async () => {
  if (app.dock) app.dock.setIcon(path.join(__dirname, 'icon.png'));
  // 若端口已被占用(如用户已手动启动后端), 直接复用, 不重复 spawn
  const alreadyUp = await isServerReady(PORT);
  if (!alreadyUp) {
    if (!fs.existsSync(PYTHON)) {
      dialog.showErrorBox('MiniPTrade 启动失败', '找不到 Python 环境。请按 README 创建 .venv 并安装依赖。');
      app.quit();
      return;
    }
    startServer();
    const ok = await waitServerReady(PORT);
    if (!ok) {
      dialog.showErrorBox('MiniPTrade 启动失败', '后端未就绪。请检查依赖安装和端口占用。');
      app.quit();
      return;
    }
  }
  createWindow();
});

app.on('window-all-closed', () => {
  isQuitting = true;
  killServer();
  app.quit();
});

app.on('before-quit', () => {
  isQuitting = true;
  killServer();
});
