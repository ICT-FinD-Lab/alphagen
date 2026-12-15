/**
 * 日志增强前端单测（第三铁律前端半环）：
 *  - 结构化日志按级别正确着色映射；
 *  - LogViewer 优先渲染 log_entries、兼容回退原始 log、显示下载按钮；
 *  - BacktestTrace 展示阶段耗时与信号/成本中间量。
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen } from '@testing-library/react'
import { LOG_LEVEL_STYLE, LogViewer } from './Mining'
import { BacktestTrace } from './Backtest'

afterEach(() => vi.unstubAllGlobals())

describe('LOG_LEVEL_STYLE 级别着色', () => {
  it('五个级别都映射到不同的 tailwind 文本色类', () => {
    expect(LOG_LEVEL_STYLE.ERROR).toContain('red')
    expect(LOG_LEVEL_STYLE.WARN).toContain('amber')
    expect(LOG_LEVEL_STYLE.OK).toContain('emerald')
    expect(LOG_LEVEL_STYLE.INFO).toContain('sky')
    expect(LOG_LEVEL_STYLE.RAW).toContain('zinc')
  })
})

describe('LogViewer 结构化日志渲染', () => {
  it('有 log_entries 时渲染结构化字段（级别/阶段/消息/耗时）', () => {
    const detail = {
      id: 'task_1',
      log_entries: [
        { ts: '2026-12-15T09:16:16.123', level: 'INFO', stage: 'policy', msg: '使用策略网络 lstm', elapsed_ms: 12, structured: true },
        { ts: '2026-12-15T09:16:17.000', level: 'WARN', stage: 'data', msg: '日期越界回退', elapsed_ms: 800, structured: true },
      ],
      log: ['原始旧行'],
    }
    render(<LogViewer detail={detail} />)
    expect(screen.getByText(/使用策略网络 lstm/)).toBeTruthy()
    expect(screen.getByText('[INFO]')).toBeTruthy()
    expect(screen.getByText('[policy]')).toBeTruthy()
    expect(screen.getByText('[WARN]')).toBeTruthy()
    // 结构化模式不应渲染原始旧行
    expect(screen.queryByText('原始旧行')).toBeNull()
  })

  it('无 log_entries 时回退渲染原始 log 字符串', () => {
    const detail = { id: 'task_2', log: ['line one', 'line two'] }
    render(<LogViewer detail={detail} />)
    expect(screen.getByText('line one')).toBeTruthy()
    expect(screen.getByText('line two')).toBeTruthy()
  })

  it('空日志显示等待提示', () => {
    render(<LogViewer detail={{ id: 'x', log: [], log_entries: [] }} />)
    expect(screen.getByText(/等待日志输出/)).toBeTruthy()
  })
})

describe('BacktestTrace 执行轨迹渲染', () => {
  const result = {
    ok: true,
    logs: ['[load_data] +12ms  n_days=100', '[compute_metrics] +1ms  {}'],
    trace: {
      expression: 'Sub($close,Mean($close,20))',
      n_days: 100,
      signal: { min: 0.1, max: 0.9, mean: 0.5, std: 0.2, n_finite: 100, n_total: 100 },
      position: { min: -1, max: 1, mean: 0.1, std: 0.5 },
      strategy_return: { min: -0.05, max: 0.05, mean: 0.001, std: 0.01 },
      turnover: { mean: 0.2, sum: 20 },
      cost: { mean: 0.0003, sum: 0.03 },
      events: [
        { stage: 'load_data', ms: 12, step_ms: 12, detail: '' },
        { stage: 'compute_metrics', ms: 40, step_ms: 28, detail: '' },
      ],
    },
  }

  it('展示阶段日志行', () => {
    render(<BacktestTrace result={result} />)
    expect(screen.getByText(/\[load_data\] \+12ms/)).toBeTruthy()
  })

  it('展示信号/成本中间量与阶段耗时', () => {
    render(<BacktestTrace result={result} />)
    expect(screen.getByText(/min 0.1 · max 0.9/)).toBeTruthy()
    expect(screen.getByText(/Σ 0.03/)).toBeTruthy()
    expect(screen.getByText('load_data')).toBeTruthy()
    expect(screen.getByText(/累计 40ms · 本步 28ms/)).toBeTruthy()
  })

  it('无 trace 与 logs 时不渲染', () => {
    const { container } = render(<BacktestTrace result={{ ok: true }} />)
    expect(container.firstChild).toBeNull()
  })
})
