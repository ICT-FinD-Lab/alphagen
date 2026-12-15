/**
 * A 股涨跌配色工具守护：全站收益/权重/环比统一「涨红跌绿」，
 * 避免各页面内联各写一套而漂移（曾出现 Backtest 正绿负红与全站相反）。
 */
import { describe, it, expect } from "vitest"
import { pnlColorClass, pnlColorHex } from "./utils"

describe("A 股涨红跌绿配色", () => {
  it("class：正收益红、负收益绿", () => {
    expect(pnlColorClass(0.12)).toBe("text-red-600")
    expect(pnlColorClass(-0.08)).toBe("text-emerald-600")
    expect(pnlColorClass(0)).toBe("text-red-600")
  })

  it("hex：正收益红、负收益绿（图表与 Metric 用）", () => {
    expect(pnlColorHex(0.23)).toBe("#dc2626")
    expect(pnlColorHex(-0.16)).toBe("#059669")
    expect(pnlColorHex(0)).toBe("#dc2626")
  })

  it("null/undefined 视为 0（红），不产生 NaN 着色", () => {
    expect(pnlColorClass(null)).toBe("text-red-600")
    expect(pnlColorClass(undefined)).toBe("text-red-600") // undefined ?? 0 → 0 → 红
    expect(pnlColorHex(null)).toBe("#dc2626")
    expect(pnlColorHex(undefined)).toBe("#dc2626")
  })
})
