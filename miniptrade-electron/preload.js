const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('miniPTrade', {
  chooseDuckDB: () => ipcRenderer.invoke('choose-duckdb')
});
