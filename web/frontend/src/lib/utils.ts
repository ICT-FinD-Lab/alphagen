import { type ClassValue, clsx } from "clsx"
import { twMerge } from "tailwind-merge"

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

/**
 * A 股涨跌配色约定：涨/正为红、跌/负为绿（与欧美相反）。
 * 全站收益、权重、环比的着色统一走这里，避免各页面各写一套而漂移。
 * - tailwindClass: 用于 className（text-red-600 / text-emerald-600）
 * - hex: 用于图表 Cell/Metric 的 color
 */
export const pnlColorClass = (value: number | null | undefined): string =>
  (value ?? 0) >= 0 ? "text-red-600" : "text-emerald-600"

export const pnlColorHex = (value: number | null | undefined): string =>
  (value ?? 0) >= 0 ? "#dc2626" : "#059669"

