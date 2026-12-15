/**
 * api.ts 单元测试：守护"非法数据校验报告"能从后端结构化透传到前端错误对象。
 * 这是第三铁律的前端半环——上传被 400 拒绝时，report 必须挂在 Error 上，
 * Data.tsx 才能展示具体错误，而不是 [object Object]。
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { api } from './api'

function mockFetch(res: Response) {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(res))
}

function resp(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'HTTP ' + status,
    json: async () => body,
  } as Response
}

describe('api.req 错误解析', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('普通字符串 detail → Error.message', async () => {
    mockFetch(resp({ detail: '表达式为空' }, 400))
    await expect(api.parse('')).rejects.toMatchObject({ message: '表达式为空', status: 400 })
  })

  it('校验失败的对象 detail → 提取 detail.detail 并挂载 report', async () => {
    const report = { ok: false, recommend: 'none', single: { usable: false }, cross: { usable: false } }
    mockFetch(resp({ detail: { detail: '数据校验未通过', report } }, 400))
    try {
      await api.dataList() // 复用 req 路径；实际触发点同 req
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toBe('数据校验未通过')
      expect(e.report).toEqual(report)
      expect(e.status).toBe(400)
    }
  })

  it('report 在顶层 detail 为字符串时也能透传', async () => {
    const report = { ok: false, summary: '两种口径均不可用' }
    mockFetch(resp({ detail: '上传失败', report }, 400))
    try {
      await api.parse('x')
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toBe('上传失败')
      expect(e.report).toEqual(report)
    }
  })

  it('边界：detail 为字符串且无 report → report 为 null', async () => {
    mockFetch(resp({ detail: '普通错误' }, 500))
    try {
      await api.parse('x')
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toBe('普通错误')
      expect(e.report).toBeNull()
      expect(e.status).toBe(500)
    }
  })

  it('边界：非 JSON body → 回退到 statusText', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false, status: 503, statusText: 'Service Unavailable',
      json: async () => { throw new Error('not json') },
    } as unknown as Response))
    try {
      await api.parse('x')
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toBe('Service Unavailable')
      expect(e.report).toBeNull()
      expect(e.status).toBe(503)
    }
  })

  it('边界：report 显式为 null → 保持 null 而非抛错', async () => {
    mockFetch(resp({ detail: '校验未过', report: null }, 400))
    try {
      await api.parse('x')
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toBe('校验未过')
      expect(e.report).toBeNull()
    }
  })

  it('边界：成功响应 ok=false 业务失败不进入 catch（由调用方判断）', async () => {
    // evaluate 等业务失败是 200 + ok:false，req 原样返回，调用方自行处理
    mockFetch(resp({ ok: false, error: '表达式语法错误' }, 200))
    const d = await api.evaluate({ expression: 'BAD(' })
    expect(d.ok).toBe(false)
    expect(d.error).toContain('表达式')
  })
})

describe('api.uploadData 校验报告透传', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('上传被拒 → Error.report 携带诊断报告', async () => {
    const report = {
      ok: false,
      usable_modes: [],
      single: { usable: false, errors: ['缺少必要列'], warnings: [] },
      cross: { usable: false, errors: ['缺少 instrument'], warnings: [] },
    }
    mockFetch(resp({ detail: { detail: '数据校验未通过，已拒绝导入', report } }, 400))
    const file = new File(['bad'], 'bad.csv', { type: 'text/csv' })
    try {
      await api.uploadData(file)
      throw new Error('应当 reject')
    } catch (e: any) {
      expect(e.message).toContain('数据校验未通过')
      expect(e.report.ok).toBe(false)
      expect(e.report.single.errors[0]).toBe('缺少必要列')
    }
  })

  it('上传成功 → 返回带 report 的结果', async () => {
    const report = { ok: true, recommend: 'single' }
    mockFetch(resp({ ok: true, name: 'good.csv', rows: 300, report }))
    const file = new File(['ok'], 'good.csv', { type: 'text/csv' })
    const d = await api.uploadData(file)
    expect(d.ok).toBe(true)
    expect(d.report.recommend).toBe('single')
  })
})

describe('api.validateData 路径构造', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('正确编码文件名与 mode 参数', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, report: {} }))
    vi.stubGlobal('fetch', fetchSpy)
    await api.validateData('my data.csv', 'cross')
    const url = fetchSpy.mock.calls[0][0] as string
    expect(url).toContain('/api/data/validate?name=my%20data.csv&mode=cross')
  })
})

describe('api fuyao 同花顺取数封装', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('fuyaoSearch 走 POST body，key 不进 URL', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, items: [] }))
    vi.stubGlobal('fetch', fetchSpy)
    await api.fuyaoSearch('贵州 茅台', 'k+ey', 5)
    const [url, init] = fetchSpy.mock.calls[0]
    expect(url).toBe('/api/data/fuyao/search')
    expect(init.method).toBe('POST')
    expect(url).not.toContain('k+ey')
    expect(JSON.parse(init.body)).toEqual({ q: '贵州 茅台', api_key: 'k+ey', limit: 5 })
  })

  it('fuyaoFetch POST 提交完整参数（含前端传入的 api_key）', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, rows: 2 }))
    vi.stubGlobal('fetch', fetchSpy)
    const payload = { thscode: '600519.SH', start: '2020-01-01', end: '2020-12-31', adjust: 'forward', api_key: 'front-key' }
    const d = await api.fuyaoFetch(payload)
    const [url, init] = fetchSpy.mock.calls[0]
    expect(url).toBe('/api/data/fuyao/fetch')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body)).toEqual(payload)
    expect(d.rows).toBe(2)
  })
})

describe('catalog 契约：$tr 特征与 ATR 预设（前端动态渲染的真相源）', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('catalog 原文含 $tr 特征与 ATR 模板', async () => {
    // 前端 Expression 页完全由 catalog 动态渲染，后端加 $tr / ATR 后前端零改动即可显示。
    // 这里守护契约： api.catalog() 原样透传后端字段，不再额外硬编码特征/预设清单。
    const catalog = {
      features: [
        { name: '$close', key: 'close', desc: '收盘价' },
        { name: '$tr', key: 'tr', desc: '真实波幅' },
      ],
      expression_presets: [
        { name: 'ATR-14 (真实波幅均值)', expr: 'Mean($tr,14)' },
      ],
    }
    const fetchSpy = vi.fn().mockResolvedValue(resp(catalog))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.catalog()
    const [url] = fetchSpy.mock.calls[0]
    expect(url).toBe('/api/catalog')
    expect(d.features.some((f: any) => f.key === 'tr')).toBe(true)
    expect(d.expression_presets.some((p: any) => p.expr === 'Mean($tr,14)')).toBe(true)
  })

  it('catalog 方法含 mining/baseline 分类与 naive 基线，前端零硬编码透传', async () => {
    const methods = [
      { key: 'single_asset_rl', category: 'mining', name: 'RL' },
      { key: 'gp', category: 'mining', name: 'GP' },
      { key: 'llm_only', category: 'mining', name: 'LLM' },
      { key: 'alpha158_lgbm', category: 'baseline', name: 'Alpha158+LGBM' },
      { key: 'naive', category: 'baseline', name: '买入持有' },
    ]
    const fetchSpy = vi.fn().mockResolvedValue(resp({ methods }))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.catalog()
    expect(d.methods.filter((m: any) => m.category === 'mining')).toHaveLength(3)
    expect(d.methods.filter((m: any) => m.category === 'baseline')).toHaveLength(2)
    expect(d.methods.some((m: any) => m.key === 'naive' && m.category === 'baseline')).toBe(true)
  })

  it('compare 的 Naive 项带基线标记与零 IC，供图表正确排除混口径', async () => {
    // Compare/Overview 图表依赖 category/is_baseline/tag 排除 Naive 的 0 IC 柱，
    // 守护后端不得回退这些字段，否则 Naive 又被误画成「表现最差」。
    const items = [
      { tag: 'single_asset', category: 'mining', is_baseline: false, ic: 0.1345, rank_ic: 0.1644, total_return: 0.231, max_drawdown: -0.0921, color: '#2563eb', method: 'RL' },
      { tag: 'alpha158_lgbm', category: 'baseline', is_baseline: true, ic: 0.12, rank_ic: 0.0922, total_return: 0.1842, max_drawdown: -0.0831, color: '#c2410c', method: 'LGBM' },
      { tag: 'naive', category: 'baseline', is_baseline: true, ic: 0, rank_ic: 0, total_return: 0.115, max_drawdown: -0.16, color: '#64748b', method: 'Naive' },
    ]
    const fetchSpy = vi.fn().mockResolvedValue(resp({ note: '示意', items }))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.compare()
    expect(d.items).toHaveLength(3)
    const naive = d.items.find((x: any) => x.tag === 'naive')
    expect(naive.is_baseline).toBe(true)
    expect(naive.category).toBe('baseline')
    // 三项指标齐全：IC / 总收益率 / 最大回撤；回撤恒为负
    for (const it of d.items) {
      expect(typeof it.ic).toBe('number')
      expect(typeof it.total_return).toBe('number')
      expect(it.max_drawdown).toBeLessThanOrEqual(0)
    }
    // 图表应只画 ic>0 的有信号方法
    expect(d.items.filter((x: any) => x.tag !== 'naive')).toHaveLength(2)
  })

  it('poolDetail 透传真实收益/回撤指标，供详情页展示', async () => {
    const detail = {
      name: 'rl_pool.json', kind: 'pool', method: 'single_asset_rl', best_ic: 0.1345,
      trade_metrics: { total_return: 0.31, max_drawdown: -0.12, sharpe: 1.4, annual_return: 0.29 },
      rows: [],
    }
    const fetchSpy = vi.fn().mockResolvedValue(resp(detail))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.poolDetail('/some/path')
    expect(d.trade_metrics.total_return).toBeCloseTo(0.31)
    expect(d.trade_metrics.max_drawdown).toBeCloseTo(-0.12)
    const [url] = fetchSpy.mock.calls[0]
    expect(url).toContain('/api/pool/detail?path=')
  })

  it('catalog 原样透传 158 条 Alpha158 预设，前端无需硬编码', async () => {
    const presets = Array.from({ length: 158 }, (_, i) => ({
      name: `Alpha158 · F${i}`,
      expr: `Mean($close,${i + 5})`,
    }))
    const fetchSpy = vi.fn().mockResolvedValue(resp({ expression_presets: presets }))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.catalog()
    expect(d.expression_presets).toHaveLength(158)
    expect(d.expression_presets[0].name).toBe('Alpha158 · F0')
    expect(d.expression_presets[157].expr).toBe('Mean($close,162)')
  })
})
