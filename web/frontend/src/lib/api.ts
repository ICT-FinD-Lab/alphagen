// 统一 API 客户端：相对路径走 Vite proxy（dev）或同源静态托管（prod）
const BASE = ""

async function req<T = any>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options?.headers || {}) },
  })
  if (!res.ok) {
    let msg = res.statusText
    let report: any = null
    try {
      const d = await res.json()
      // 上传校验失败时 detail 是对象：{ detail, report }
      if (d && typeof d.detail === "object" && d.detail !== null) {
        msg = d.detail.detail || msg
        report = d.detail.report ?? d.report ?? null
      } else {
        msg = d.detail || d.error || msg
        report = d.report ?? null
      }
    } catch {}
    const err: any = new Error(typeof msg === "string" ? msg : res.statusText)
    err.report = report
    err.status = res.status
    throw err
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
  // fuyao 所有参数（含 API Key）均由前端本次 POST 传入，后端不读环境变量、key 不进 URL
  fuyaoSearch: (q: string, api_key: string, limit = 10) =>
    req("/api/data/fuyao/search", {
      method: "POST", body: JSON.stringify({ q, api_key, limit }),
    }),
  fuyaoFetch: (payload: Record<string, any>) =>
    req("/api/data/fuyao/fetch", { method: "POST", body: JSON.stringify(payload) }),
  uploadData: async (file: File) => {
    const fd = new FormData()
    fd.append("file", file)
    const res = await fetch(`${BASE}/api/data/upload`, { method: "POST", body: fd })
    if (!res.ok) {
      let msg = "上传失败", report: any = null
      try {
        const d = await res.json()
        if (d && typeof d.detail === "object" && d.detail !== null) {
          msg = d.detail.detail || msg
          report = d.detail.report ?? null
        } else { msg = d.detail || msg }
      } catch {}
      const err: any = new Error(msg); err.report = report; err.status = res.status
      throw err
    }
    return res.json()
  },
  validateData: (name: string, mode: "auto" | "single" | "cross" = "auto") =>
    req(`/api/data/validate?name=${encodeURIComponent(name)}&mode=${mode}`),

  trainStart: (payload: { method: string; params: Record<string, any>; dry_run?: boolean }) =>
    req("/api/train/start", { method: "POST", body: JSON.stringify(payload) }),
  trainList: () => req("/api/train/list"),
  trainStatus: (id: string) => req(`/api/train/status/${id}`),
  trainStop: (id: string) => req(`/api/train/stop/${id}`, { method: "POST" }),
  // 完整日志下载：返回 text/plain，用 blob 触发浏览器保存（不复用 req 的 JSON 解析）
  trainLog: async (id: string): Promise<string> => {
    const res = await fetch(`${BASE}/api/train/log/${encodeURIComponent(id)}`)
    if (!res.ok) throw new Error(`日志下载失败: HTTP ${res.status}`)
    return res.text()
  },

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
  policy_options: { value: string; label: string }[]
  methods: MethodDef[]
  backtest_params: ParamDef[]
  data_gen_params: ParamDef[]
  fuyao_fetch_params: ParamDef[]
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
  key: string; name: string; tag: string; category: "mining" | "baseline"
  color: string; desc: string; entry: string; params: ParamDef[]
}
