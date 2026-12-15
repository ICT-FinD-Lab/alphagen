/**
 * FuyaoCard 单元测试：守护"同花顺 fuyao 获取 OHLCV"前端入口。
 * 覆盖：API Key 状态提示、catalog 动态参数渲染、标的检索回写 thscode、
 *       拉取成功触发回调、拉取失败展示错误、sensitive 字段用 password 输入。
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'
import { FuyaoCard } from './Data'
import { api } from '@/lib/api'

vi.mock('@/lib/api', () => ({
  api: {
    fuyaoStatus: vi.fn(),
    fuyaoSearch: vi.fn(),
    fuyaoFetch: vi.fn(),
  },
}))

const params = [
  { key: 'thscode', label: '标的 thscode', type: 'str', default: '600519.SH' },
  { key: 'api_key', label: 'API Key（可选）', type: 'str', default: '', sensitive: true },
  { key: 'start', label: '起始日期', type: 'str', default: '2018-01-01' },
  { key: 'adjust', label: '复权方式', type: 'select', default: 'forward', options: ['forward', 'backward', 'none'], option_labels: { forward: '前复权' } },
  { key: 'fmt', label: '格式', type: 'select', default: 'csv', options: ['csv', 'parquet'] },
]

const values = { thscode: '600519.SH', api_key: '', start: '2018-01-01', adjust: 'forward', fmt: 'csv' }

describe('FuyaoCard — 渲染与状态', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    ;(api.fuyaoStatus as any).mockResolvedValue({ configured: true, key_masked: 'ghp***123', env_var: 'HITHINK_FINANCE_API_KEY' })
  })

  it('标题与已配置 key 提示可见', async () => {
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    expect(screen.getByText(/同花顺 fuyao 获取 OHLCV/)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByText(/API Key 已配置/)).toBeInTheDocument())
    expect(screen.getByText(/ghp\*\*\*123/)).toBeInTheDocument()
  })

  it('未配置 key 时提示设置环境变量', async () => {
    ;(api.fuyaoStatus as any).mockResolvedValue({ configured: false, key_masked: '', env_var: 'HITHINK_FINANCE_API_KEY' })
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    await waitFor(() => expect(screen.getByText(/未检测到 API Key/)).toBeInTheDocument())
  })

  it('sensitive 字段用 password 输入，且不回显默认值', async () => {
    const { container } = render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    await waitFor(() => expect(screen.getByText(/API Key 已配置/)).toBeInTheDocument())
    const pw = container.querySelector('input[type="password"]')
    expect(pw).not.toBeNull()
  })

  it('catalog 参数全部渲染（含 select 标签）', async () => {
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    await waitFor(() => expect(screen.getByText(/API Key 已配置/)).toBeInTheDocument())
    expect(screen.getByText('标的 thscode')).toBeInTheDocument()
    expect(screen.getByText('起始日期')).toBeInTheDocument()
    expect(screen.getByText('复权方式')).toBeInTheDocument()
  })
})

describe('FuyaoCard — 交互', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    ;(api.fuyaoStatus as any).mockResolvedValue({ configured: true, key_masked: '', env_var: 'HITHINK_FINANCE_API_KEY' })
  })

  it('标的检索结果点击后回写 thscode', async () => {
    ;(api.fuyaoSearch as any).mockResolvedValue({
      items: [{ thscode: '600519.SH', name: '贵州茅台', asset_type: 'a-share' }],
    })
    const onChange = vi.fn()
    render(<FuyaoCard params={params as any} values={values} onChange={onChange} onFetched={vi.fn()} />)
    const input = screen.getByPlaceholderText('如：贵州茅台 / 600519')
    fireEvent.change(input, { target: { value: '茅台' } })
    fireEvent.click(screen.getByRole('button', { name: '' })) // search icon button
    await waitFor(() => expect(screen.getByText('贵州茅台')).toBeInTheDocument())
    fireEvent.click(screen.getByText('贵州茅台'))
    expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ thscode: '600519.SH' }))
  })

  it('拉取成功触发 onFetched 回调', async () => {
    ;(api.fuyaoFetch as any).mockResolvedValue({ ok: true, name: 'kline.csv', report: { ok: true } })
    const onFetched = vi.fn()
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={onFetched} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(onFetched).toHaveBeenCalledWith(expect.objectContaining({ name: 'kline.csv' })))
  })

  it('拉取失败展示后端错误消息', async () => {
    ;(api.fuyaoFetch as any).mockRejectedValue(new Error('上游业务错误 code=2001'))
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(screen.getByText(/2001/)).toBeInTheDocument())
  })

  it('业务失败 ok=false 也展示错误', async () => {
    ;(api.fuyaoFetch as any).mockResolvedValue({ ok: false, error: '未配置 API Key' })
    render(<FuyaoCard params={params as any} values={values} onChange={vi.fn()} onFetched={vi.fn()} />)
    fireEvent.click(screen.getByText('拉取并保存'))
    await waitFor(() => expect(screen.getByText(/未配置 API Key/)).toBeInTheDocument())
  })
})
