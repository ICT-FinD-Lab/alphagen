/**
 * FuyaoCard 单元测试：守护"同花顺 fuyao 获取 OHLCV"前端入口。
 * 覆盖：API Key 由前端本地维护（不查后端/不读环境变量）、掩码展示、
 *       catalog 动态参数渲染、标的检索回写 thscode、拉取回调与错误展示、
 *       sensitive 字段用 password 输入、缺 key 时本地拦截。
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { FuyaoCard } from './Data'
import { api } from '@/lib/api'

vi.mock('@/lib/api', () => ({
  api: {
    fuyaoSearch: vi.fn(),
    fuyaoFetch: vi.fn(),
  },
}))

const params = [
  { key: 'thscode', label: '标的 thscode', type: 'str', default: '600519.SH' },
  { key: 'api_key', label: 'API Key（必填）', type: 'str', default: '', sensitive: true },
  { key: 'start', label: '起始日期', type: 'str', default: '2018-01-01' },
  { key: 'adjust', label: '复权方式', type: 'select', default: 'forward', options: ['forward', 'backward', 'none'], option_labels: { forward: '前复权' } },
  { key: 'fmt', label: '格式', type: 'select', default: 'csv', options: ['csv', 'parquet'] },
]

const baseValues = { thscode: '600519.SH', api_key: '', start: '2018-01-01', adjust: 'forward', fmt: 'csv' }

describe('FuyaoCard — API Key 前端本地维护', () => {
  beforeEach(() => vi.clearAllMocks())

  it('填入 key 时展示掩码，且提示仅本次使用', () => {
    const values = { ...baseValues, api_key: 'ghp_ABCDEF123456XYZ' }
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    expect(screen.getByText(/API Key 已填入/)).toBeInTheDocument()
    expect(screen.getByText(/ghp\*\*\*XYZ/)).toBeInTheDocument()
    expect(screen.getByText(/仅本次使用不保存/)).toBeInTheDocument()
  })

  it('未填 key 时提示前端填入，不提及环境变量名', () => {
    render(<FuyaoCard params={params as any} values={baseValues} onChange={vi.fn()} onFetched={vi.fn()} />)
    expect(screen.getByText(/请在下方填入 API Key/)).toBeInTheDocument()
    expect(screen.queryByText(/HITHINK_FINANCE_API_KEY/)).toBeNull()
  })

  it('短 key 掩码为 ***，不泄露原文', () => {
    render(<FuyaoCard params={params as any} values={{ ...baseValues, api_key: 'abc123' }} onChange={vi.fn()} onFetched={vi.fn()} />)
    expect(screen.getByText(/API Key 已填入（\*\*\*）/)).toBeInTheDocument()
    expect(screen.queryByText(/abc123/)).toBeNull()
  })

  it('sensitive 字段用 password 输入，placeholder 提示必填', () => {
    const { container } = render(<FuyaoCard params={params as any} values={baseValues} onChange={vi.fn()} onFetched={vi.fn()} />)
    const pw = container.querySelector('input[type="password"]') as HTMLInputElement
    expect(pw).not.toBeNull()
    expect(pw.placeholder).toContain('必填')
  })

  it('catalog 参数全部渲染（含 select 标签）', () => {
    render(<FuyaoCard params={params as any} values={baseValues} onChange={vi.fn()} onFetched={vi.fn()} />)
    expect(screen.getByText('标的 thscode')).toBeInTheDocument()
    expect(screen.getByText('起始日期')).toBeInTheDocument()
    expect(screen.getByText('复权方式')).toBeInTheDocument()
  })
})

describe('FuyaoCard — 交互', () => {
  beforeEach(() => vi.clearAllMocks())

  it('标的检索结果点击后回写 thscode', async () => {
    ;(api.fuyaoSearch as any).mockResolvedValue({
      items: [{ thscode: '600519.SH', name: '贵州茅台', asset_type: 'a-share' }],
    })
    const onChange = vi.fn()
    const values = { ...baseValues, api_key: 'front-key' }
    render(<FuyaoCard params={params as any} values={values} onChange={onChange} onFetched={vi.fn()} />)
    const input = screen.getByPlaceholderText('如：贵州茅台 / 600519')
    fireEvent.change(input, { target: { value: '茅台' } })
    fireEvent.click(screen.getByRole('button', { name: '' })) // search icon button
    await waitFor(() => expect(screen.getByText('贵州茅台')).toBeInTheDocument())
    expect(api.fuyaoSearch).toHaveBeenCalledWith('茅台', 'front-key', 10)
    fireEvent.click(screen.getByText('贵州茅台'))
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ thscode: '600519.SH' }))
  })

  it('未填 key 时点击检索被本地拦截，不发请求', () => {
    render(<FuyaoCard params={params as any} values={baseValues} onChange={vi.fn()} onFetched={vi.fn()} />)
    fireEvent.change(screen.getByPlaceholderText('如：贵州茅台 / 600519'), { target: { value: '茅台' } })
    fireEvent.click(screen.getByRole('button', { name: '' }))
    expect(api.fuyaoSearch).not.toHaveBeenCalled()
    expect(screen.getByText(/请先在下方填入 API Key/)).toBeInTheDocument()
  })

  it('拉取成功触发 onFetched 回调', async () => {
    ;(api.fuyaoFetch as any).mockResolvedValue({ ok: true, name: 'kline.csv', report: { ok: true } })
    const onFetched = vi.fn()
    render(<FuyaoCard params={params as any} values={{ ...baseValues, api_key: 'front-key' }} onChange={vi.fn()} onFetched={onFetched} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(onFetched).toHaveBeenCalledWith(expect.objectContaining({ name: 'kline.csv' })))
  })

  it('拉取失败展示后端错误消息', async () => {
    ;(api.fuyaoFetch as any).mockRejectedValue(new Error('上游业务错误 code=2001'))
    render(<FuyaoCard params={params as any} values={{ ...baseValues, api_key: 'front-key' }} onChange={vi.fn()} onFetched={vi.fn()} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(screen.getByText(/2001/)).toBeInTheDocument())
  })

  it('业务失败 ok=false 也展示错误', async () => {
    ;(api.fuyaoFetch as any).mockResolvedValue({ ok: false, error: '未配置 API Key' })
    render(<FuyaoCard params={params as any} values={{ ...baseValues, api_key: 'front-key' }} onChange={vi.fn()} onFetched={vi.fn()} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(screen.getByText(/未配置 API Key/)).toBeInTheDocument())
  })
})
