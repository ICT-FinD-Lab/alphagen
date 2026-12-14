/**
 * Data.tsx 校验报告展示单元测试：守护非法数据的诊断能在前端完整呈现。
 * 覆盖：合格数据展示推荐口径、非法数据标红、逐口径错误/警告展开、统计画像。
 */
import { describe, it, expect } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'
import { ValidationCard, ModeBlock } from './Data'

const badReport = {
  ok: false,
  usable_modes: [],
  recommend: 'none',
  rows: 2,
  columns: ['date', 'open', 'close'],
  summary: '两种口径均不可用：缺少必要列；缺少 instrument',
  single: {
    usable: false,
    errors: ['缺少必要列 high/low/volume'],
    warnings: [],
    stats: { rows_valid: 2 },
  },
  cross: {
    usable: false,
    errors: ['横截面需要 long 格式，缺少列'],
    warnings: [],
    stats: { n_instruments: 0 },
  },
}

const goodReport = {
  ok: true,
  usable_modes: ['single'],
  recommend: 'single',
  rows: 300,
  columns: ['date', 'open', 'high', 'low', 'close', 'volume'],
  summary: '可作为单标的时间序列数据挖掘；横截面需要 instrument 列与多标的',
  single: {
    usable: true,
    errors: [],
    warnings: ['有效数据 300 行偏少'],
    stats: { rows_valid: 300, rows_dropped: 0 },
  },
  cross: {
    usable: false,
    errors: ['缺少列 instrument'],
    warnings: [],
    stats: {},
  },
}

describe('ValidationCard — 非法数据', () => {
  it('整体标为「不可挖掘」并展示结论', () => {
    render(<ValidationCard name="bad.csv" report={badReport as any} />)
    expect(screen.getByText('导入校验报告')).toBeInTheDocument()
    expect(screen.getByText('不可挖掘')).toBeInTheDocument()
    expect(screen.getByText(/两种口径均不可用/)).toBeInTheDocument()
    expect(screen.getByText(/bad.csv · 2 行 · 3 列/)).toBeInTheDocument()
  })

  it('两种口径都显示「不可用」', () => {
    render(<ValidationCard name="bad.csv" report={badReport as any} />)
    expect(screen.getAllByText('不可用').length).toBeGreaterThanOrEqual(2)
  })

  it('展开口径后显示具体错误原因', () => {
    render(<ValidationCard name="bad.csv" report={badReport as any} />)
    const buttons = screen.getAllByRole('button')
    // 第一、二个按钮是口径折叠按钮
    fireEvent.click(buttons[0])
    expect(screen.getByText(/缺少必要列 high\/low\/volume/)).toBeInTheDocument()
  })
})

describe('ValidationCard — 合格数据', () => {
  it('展示推荐口径「单标的」', () => {
    render(<ValidationCard name="good.csv" report={goodReport as any} />)
    expect(screen.getByText(/推荐：单标的/)).toBeInTheDocument()
  })

  it('展开单标的口径显示警告但标记可用', () => {
    render(<ValidationCard name="good.csv" report={goodReport as any} />)
    const buttons = screen.getAllByRole('button')
    fireEvent.click(buttons[0])
    expect(screen.getByText(/有效数据 300 行偏少/)).toBeInTheDocument()
  })

  it('report 为空时不渲染', () => {
    const { container } = render(<ValidationCard name="x" report={null as any} />)
    expect(container.firstChild).toBeNull()
  })

  it('边界：可用口径无错误无警告 → 展开后显示「无问题」', () => {
    const clean = {
      ...goodReport,
      single: { usable: true, errors: [], warnings: [], stats: {} },
    }
    render(<ValidationCard name="clean.csv" report={clean as any} />)
    fireEvent.click(screen.getAllByRole('button')[0])
    expect(screen.getByText('数据符合挖掘要求，无问题。')).toBeInTheDocument()
  })

  it('边界：stats 缺失时不渲染统计画像', () => {
    const noStats = {
      ...goodReport,
      single: { usable: true, errors: [], warnings: [] }, // 无 stats 字段
    }
    const { container } = render(<ValidationCard name="nostats.csv" report={noStats as any} />)
    // 单标的口径可展开且无 stats 区块崩溃
    fireEvent.click(screen.getAllByRole('button')[0])
    expect(container.textContent).not.toContain('undefined')
  })

  it('边界：未知 recommend 值回退为原值而非崩溃', () => {
    const weird = { ...goodReport, recommend: 'mystery' }
    render(<ValidationCard name="weird.csv" report={weird as any} />)
    expect(screen.getByText(/推荐：mystery/)).toBeInTheDocument()
  })

  it('边界：columns 为空 → 显示 0 列', () => {
    const noCols = { ...badReport, columns: [] }
    render(<ValidationCard name="noc.csv" report={noCols as any} />)
    expect(screen.getByText(/noc.csv · 2 行 · 0 列/)).toBeInTheDocument()
  })
})

// ---- ModeBlock 独立边界 ----
describe('ModeBlock — 单口径边界', () => {
  it('rep 为 undefined 时不渲染', () => {
    const { container } = render(
      <ModeBlock title="横截面" rep={undefined as any} bad={false} />
    )
    expect(container.firstChild).toBeNull()
  })

  it('统计字段超多时最多显示 8 项', () => {
    const stats: Record<string, number> = {}
    for (let i = 0; i < 15; i++) stats[`k${i}`] = i
    render(
      <ModeBlock
        title="单标的"
        rep={{ usable: true, errors: [], warnings: [], stats }}
        bad={false}
      />
    )
    fireEvent.click(screen.getByRole('button'))
    // Object.entries(...).slice(0,8)：应只渲染 8 个统计徽标
    const badges = screen.getAllByText(/^k\d+=\d+$/)
    expect(badges.length).toBe(8)
  })
})
