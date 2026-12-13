// 统一 API 客户端：相对路径走 Vite proxy（dev）或同源静态托管（prod）
const BASE = ""

async function req<T = any>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
  })
  if (!res.ok) {
    let msg = res.statusText
    try { const d = await res.json(); msg = d.detail || d.error || msg } catch {}
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  health: () => req("/api/health"),
  catalog: () => req("/api/catalog"),
  systemStatus: () => req("/api/system/status"),

  parse: (expression: string) =>
    req("/api/expression/parse", { method: "POST", body: JSON.stringify({ expression }) }),
  evaluate: (payload: { expression: string; data?: string; target_horizon?: number; train_end?: string; ic_period?: number; max_backtrack_days?: number }) =>
    req("/api/expression/evaluate", { method: "POST", body: JSON.stringify(payload) }),

  getConfig: () => req("/api/config"),
  setConfig: (config: Record<string, any>) =>
    req("/api/config", { method: "POST", body: JSON.stringify(config) }),
  resetConfig: () => req("/api/config/reset", { method: "POST" }),

  dataList: () => req("/api/data/list"),
  dataPreview: (name: string, rows = 30) =>
    req(`/api/data/preview?name=${encodeURIComponent(name)}&rows=${rows}`),
  generateData: (payload: Record<string, any>) =>
    req("/api/data/generate", { method: "POST", body: JSON.stringify(payload) }),
  uploadData: async (file: File) => {
    const fd = new FormData()
    fd.append("file", file)
    const res = await fetch(`${BASE}/api/data/upload`, { method: "POST", body: fd })
    if (!res.ok) throw new Error((await res.json()).detail || "上传失败")
    return res.json()
  },

  trainStart: (payload: { method: string; params: Record<string, any>; dry_run?: boolean }) =>
    req("/api/train/start", { method: "POST", body: JSON.stringify(payload) }),
  trainList: () => req("/api/train/list"),
  trainStatus: (id: string) => req(`/api/train/status/${id}`),
  trainStop: (id: string) => req(`/api/train/stop/${id}`, { method: "POST" }),

  poolList: () => req("/api/pool/list"),
  poolDetail: (path: string) => req(`/api/pool/detail?path=${encodeURIComponent(path)}`),

  backtest: (payload: { expression: string; data?: string; params: Record<string, any> }) =>
    req("/api/backtest/run", { method: "POST", body: JSON.stringify(payload) }),

  compare: () => req("/api/methods/compare"),
}

export type Catalog = {
  operators: { name: string; arity: number; kind: string; desc: string; enabled: boolean }[]
  features: { name: string; key: string; desc: string }[]
  delta_times: number[]
  constants: number[]
  global_config: Record<string, any>
  pool_types: { key: string; name: string; desc: string }[]
  methods: MethodDef[]
  backtest_params: ParamDef[]
  data_gen_params: ParamDef[]
  evaluate_params: ParamDef[]
  expression_presets: { name: string; expr: string }[]
  project: Record<string, string>
}

export type GlobalConfigItem = {
  type: string; default: any; value: any; desc: string; editable: boolean
  min?: number; max?: number; step?: number
}

export type ParamDef = {
  key: string; label: string; type: string; default: any; desc: string
  required?: boolean; options?: string[]; option_labels?: Record<string, string>
  showWhen?: Record<string, any[]>; sensitive?: boolean
  min?: number; max?: number; step?: number
}

export type MethodDef = {
  key: string; name: string; tag: string; color: string; desc: string; entry: string; params: ParamDef[]
}
