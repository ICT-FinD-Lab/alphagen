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

  it('fuyaoStatus 走 status 端点', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, configured: true, key_masked: 'ghp***' }))
    vi.stubGlobal('fetch', fetchSpy)
    const d = await api.fuyaoStatus()
    expect(fetchSpy.mock.calls[0][0]).toBe('/api/data/fuyao/status')
    expect(d.configured).toBe(true)
  })

  it('fuyaoSearch 正确编码查询词与 api_key', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, items: [] }))
    vi.stubGlobal('fetch', fetchSpy)
    await api.fuyaoSearch('贵州 茅台', 10, 'k+ey')
    const url = fetchSpy.mock.calls[0][0] as string
    expect(url).toContain('/api/data/fuyao/search?q=')
    expect(url).toContain(encodeURIComponent('贵州 茅台'))
    expect(url).toContain('api_key=k%2Bey')
  })

  it('fuyaoFetch POST 提交完整参数', async () => {
    const fetchSpy = vi.fn().mockResolvedValue(resp({ ok: true, rows: 2 }))
    vi.stubGlobal('fetch', fetchSpy)
    const payload = { thscode: '600519.SH', start: '2020-01-01', end: '2020-12-31', adjust: 'forward' }
    const d = await api.fuyaoFetch(payload)
    const [url, init] = fetchSpy.mock.calls[0]
    expect(url).toBe('/api/data/fuyao/fetch')
    expect(init.method).toBe('POST')
    expect(JSON.parse(init.body)).toEqual(payload)
    expect(d.rows).toBe(2)
  })
})
