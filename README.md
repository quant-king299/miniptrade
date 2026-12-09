# MiniPTrade

MiniPTrade 是面向 PTrade 风格 Python 策略的本地研究和回测工作台。用真实行情验证策略、查看交易明细和调参，再把兼容的源码复制到 PTrade 做平台验证。支持 Windows 和 macOS 桌面端。

## 功能

| 功能 | 能做什么 |
| --- | --- |
| 策略编辑 | 在客户端新建、打开、编辑和保存 Python 策略 |
| 本地回测 | 选择起止日期、资金、周期与基准，使用 DuckDB 中的真实行情运行；缺少行情时需先准备数据 |
| 结果、历史和对比 | 查看净值、收益、回撤、夏普、持仓与成交明细，重开新保存的完整历史，并比较多次回测 |
| 参数优化 | 在优化页填写候选值，网格策略可自动填入建议；按夏普、总收益或年化收益排序，用后续留存期验证选出的参数，可一键应用到编辑器并确认保存 |
| 行情下载 | 从[支持的数据源](#支持的数据源)下载真实行情和复权因子，写入设置中选定的 DuckDB |
| AI 助手 | 配置模型提供商、接口地址和 Key 后，可在线验证模型、切换模型、生成或修改策略、解释代码和排查回测问题 |
| 策略转换 | 将聚宽策略转换为 PTrade 风格源码，在本机审阅并回测 |

## 五步跑通

1. 从 [GitHub Releases](https://github.com/quant-king299/miniptrade/releases) 下载对应平台的安装包（Windows x64 EXE、Apple 芯片 Mac DMG）。安装包内含本地 Python 后端。
2. 打开「设置」，选择已有真实行情的 DuckDB。日线回测使用 `stock_daily` 和 `adj_factor`，保存时会做只读检查。
3. 点击「用真实行情运行示例」，或打开策略，配置区间和本金后点击「运行回测」。
4. 查看净值和成交明细。需要调参时，在「优化」页配置候选值和留存期，检查结果后可把最优参数应用到编辑器。
5. 保存审核过的策略。在 MiniPTrade 编辑器复制完整 Python 源码，到 PTrade 新建策略并粘贴。先在 PTrade 自带回测或模拟环境核对运行结果，再决定后续用途。

### 复制到 PTrade 前

使用 PTrade 支持的接口和依赖。把本机路径、DuckDB 读取、仅本地引擎提供的兼容函数等替换成平台可用的写法。两端的调度、行情、复权及成交规则可能不同，建议用相同区间、标的和初始资金，对照信号日期和成交明细。本地回测不会发送实盘委托。

## 首次配置

- **DuckDB**：已有可用行情库时，回测无需伊瓦 Key 或 AI Key。下载和回测使用同一份选定的库。
- **伊瓦行情**：用默认接口时，每次请求优先读取本机伊瓦 AI 配置文件 `~/.iwaos/storage/db-connections.json` 中 `iwaos-cloud-default` 的 `yuhuToken`。伊瓦重新登录会更新 Token。找不到本机 Token 时可在设置中手工填写。HTTP 请求会明文传输 Key。
- **AI 模型**：在「设置」选择模型提供商，填写对应接口和 Key，再在线验证。配置留在本机。

## 支持的数据源

在「设置」中选择下载服务商并保存所需凭据，再到「数据」页下载。以下为 MiniPTrade 当前接入的能力，实际可下载范围取决于服务商和账号权限。

### 依瓦 AI

依瓦 AI（应用内称「伊瓦」）是量化投研工具。MiniPTrade 可通过依瓦的行情接口获取日线、复权因子和分钟行情，保存到选定的 DuckDB，供本地回测使用。[依瓦官网](https://myiwa.com/)

**注册入口**　用微信扫描下方小程序码，按小程序提示完成注册。

<img src="docs/assets/iwa-registration.jpg" alt="依瓦微信小程序注册入口" width="220">

### Tushare

支持 A 股日线和复权因子。注册后在个人中心获取 Token。
[Tushare 邀请注册](https://tushare.pro/weborder/#/login?reg=344724)

### FTShare

支持指定沪深股票的日线和复权因子。注册并登录后，在个人中心获取 API Key。
[FTShare 邀请注册](https://ftai.chat/invite?referral=LKWP8CYYW4&product_scope=ft_share)

### QuantBuddy

支持指定沪深股票的近期日线。注册后获取 API Key。
[QuantBuddy 邀请注册](https://www.quantbuddy.cn/register?aff=Hnu5Qn7M)

### BaoStock

支持指定沪深股票的日线、复权因子，以及 5、15、30、60 分钟行情。客户端无需填写 API Key。
[BaoStock 官网](https://www.baostock.com/)

## 示例策略

| 源码 | 用途 |
| --- | --- |
| [first_backtest.py](miniptrade-server/examples/first_backtest.py) | 最小真实行情回测 |
| [moving_average.py](miniptrade-server/examples/moving_average.py) | 双均线趋势信号 |
| [weekly_momentum.py](miniptrade-server/examples/weekly_momentum.py) | 每周调仓与动量判断 |

安装版首次启动会把示例复制到 `~/.miniptrade/strategies/`。源码运行时可以把所需示例复制到 `miniptrade-server/strategies/`。

## 安装与启动

在仓库根目录运行以下命令。需要 Python 3.11 或更新版本及 Node.js/npm。

macOS：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cd miniptrade-electron
npm ci
npm start
```

Windows PowerShell：

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd miniptrade-electron
npm ci
npm start
```

如果 Windows 上 `npm ci` 完成后仍提示 Electron 未正确安装，在 `miniptrade-electron` 目录运行以下命令，重新下载 Electron 二进制文件。

```powershell
node .\node_modules\electron\install.js
```

如果官方下载地址不可达，可以在当前 PowerShell 会话设置 `$env:ELECTRON_MIRROR = 'https://npmmirror.com/mirrors/electron/'` 后重试，再用 `npm start` 启动。

## 本机数据与策略

源码模式下，可以通过 `MINIPTRADE_STRATEGIES_DIR` 指定自己的策略目录。策略以当前用户权限运行，请在执行前审阅导入或 AI 生成的源码。
