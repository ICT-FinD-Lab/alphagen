import * as React from "react"
import { NavLink, useLocation } from "react-router-dom"
import {
  LayoutDashboard, FlaskConical, Braces, Layers3, Database,
  LineChart, GitCompareArrows, Settings2, ChevronLeft, PanelLeft,
  Search, Bell, ExternalLink, CircleHelp, Activity, Zap,
} from "lucide-react"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { ScrollArea } from "@/components/ui/scroll-area"

// 侧边栏按「架构闭环」顺序组织：入口总览 + 一条从数据到验证的工作流链路。
// step 表示闭环中的执行顺序；flow 为该阶段的简要说明。
const NAV = [
  { group: "工作台 · 入口", items: [
    { to: "/", label: "总览", icon: LayoutDashboard, sub: "全局状态与近期活动" },
  ]},
  { group: "挖掘闭环 · 数据 → 配置 → 挖掘 → 评估 → 验证 ↺", items: [
    { to: "/data",       label: "数据管理",     icon: Database,         step: 1, sub: "① 准备数据：上传 / 生成 / 预览 OHLCV" },
    { to: "/settings",   label: "全局配置",     icon: Settings2,        step: 2, sub: "② 设定参数：算子、常数、环境与依赖" },
    { to: "/mining",     label: "因子挖掘",     icon: FlaskConical,     step: 3, sub: "③ 启动训练：选择算法并配置超参" },
    { to: "/pool",       label: "因子池",       icon: Layers3,          step: 4, sub: "④ 查看产出：因子、权重与 IC 表现" },
    { to: "/expression", label: "表达式实验室", icon: Braces,           step: 5, sub: "⑤ 评估因子：编写 / 校验 / 实时 IC 分析" },
    { to: "/backtest",   label: "策略回测",     icon: LineChart,        step: 6, sub: "⑥ 验证有效性：用因子运行策略回测" },
    { to: "/compare",    label: "方法对比",     icon: GitCompareArrows, step: 7, sub: "⑦ 横向对比：挖掘方法的特性与表现" },
  ]},
]

const TITLES: Record<string, { title: string; sub: string }> = {
  "/": { title: "总览", sub: "因子挖掘平台运行状况与近期活动" },
  "/data": { title: "数据管理 · ① 准备", sub: "上传、生成与预览 OHLCV 数据" },
  "/settings": { title: "全局配置 · ② 设定", sub: "全局参数、依赖与运行环境" },
  "/mining": { title: "因子挖掘 · ③ 训练", sub: "配置算法与参数，启动训练任务" },
  "/pool": { title: "因子池 · ④ 产出", sub: "查看挖掘出的因子、权重与 IC 表现" },
  "/expression": { title: "表达式实验室 · ⑤ 评估", sub: "编写、校验并实时评估 Alpha 表达式" },
  "/backtest": { title: "策略回测 · ⑥ 验证", sub: "用选中的因子运行策略回测" },
  "/compare": { title: "方法对比 · ⑦ 对比", sub: "3 挖掘方法 + 2 基线的特性与表现对比" },
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = React.useState(false)
  const [mobileOpen, setMobileOpen] = React.useState(false)
  const loc = useLocation()
  const meta = TITLES[loc.pathname] || TITLES["/"]

  const SidebarInner = () => (
    <div className="flex h-full flex-col bg-sidebar text-sidebar-foreground">
      {/* Logo */}
      <div className={cn("flex h-14 items-center gap-2 border-b border-sidebar-border px-4", collapsed && "justify-center px-2")}>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-sidebar-primary text-sidebar-primary-foreground">
          <Activity className="h-5 w-5" />
        </div>
        {!collapsed && (
          <div className="flex flex-col leading-tight">
            <span className="text-sm font-semibold">AlphaGen Studio</span>
            <span className="text-[10px] text-sidebar-foreground/60">因子挖掘控制台</span>
          </div>
        )}
      </div>

      <ScrollArea className="flex-1 py-3">
        <nav className="flex flex-col gap-4 px-2">
          {NAV.map((section) => (
            <div key={section.group}>
              {!collapsed && (() => {
                const [name, flow] = section.group.split(" · ")
                return (
                  <div className="mb-1 px-2">
                    <p className="text-[10px] font-semibold uppercase tracking-wider text-sidebar-foreground/50">
                      {name}
                    </p>
                    {flow && (
                      <p className="mt-0.5 text-[9px] leading-tight tracking-wide text-sidebar-foreground/35">
                        {flow}
                      </p>
                    )}
                  </div>
                )
              })()}
              <div className="flex flex-col gap-0.5">
                {section.items.map((item) => {
                  const Icon = item.icon
                  const step = "step" in item ? (item as { step?: number }).step : undefined
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.to === "/"}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) =>
                        cn(
                          "group flex items-center gap-3 rounded-md px-2.5 py-2 text-sm font-medium transition-colors",
                          collapsed && "justify-center px-2",
                          isActive
                            ? "bg-sidebar-accent text-sidebar-accent-foreground"
                            : "text-sidebar-foreground/70 hover:bg-sidebar-accent/60 hover:text-sidebar-accent-foreground"
                        )
                      }
                      title={collapsed ? `${step ? step + ". " : ""}${item.label}` : undefined}
                    >
                      {({ isActive }) => (
                        <>
                          <Icon className="h-4 w-4 shrink-0" />
                          {!collapsed && (
                            <>
                              <span className="min-w-0 flex-1 truncate">{item.label}</span>
                              {step && (
                                <span
                                  className={cn(
                                    "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-[10px] font-semibold tabular-nums transition-colors",
                                    isActive
                                      ? "border-sidebar-primary/60 bg-sidebar-primary/20 text-sidebar-primary"
                                      : "border-sidebar-foreground/20 text-sidebar-foreground/45 group-hover:border-sidebar-foreground/40 group-hover:text-sidebar-foreground/70"
                                  )}
                                >
                                  {step}
                                </span>
                              )}
                            </>
                          )}
                        </>
                      )}
                    </NavLink>
                  )
                })}
              </div>
            </div>
          ))}
        </nav>
      </ScrollArea>

      {/* 底部用户卡片 */}
      <div className="border-t border-sidebar-border p-3">
        {!collapsed ? (
          <div className="flex items-center gap-2 rounded-md bg-sidebar-accent/50 p-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-violet-500 to-blue-500 text-xs font-bold text-white">
              AG
            </div>
            <div className="min-w-0 flex-1 leading-tight">
              <p className="truncate text-xs font-semibold">huyonghao</p>
              <p className="truncate text-[10px] text-sidebar-foreground/60">fork · master</p>
            </div>
            <a href="https://github.com/huyonghao/alphagen" target="_blank" rel="noreferrer">
              <ExternalLink className="h-4 w-4 text-sidebar-foreground/60 hover:text-sidebar-foreground" />
            </a>
          </div>
        ) : (
          <div className="flex justify-center">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-gradient-to-br from-violet-500 to-blue-500 text-xs font-bold text-white">AG</div>
          </div>
        )}
      </div>
    </div>
  )

  return (
    <div className="flex h-screen w-full overflow-hidden bg-background">
      {/* 桌面侧边栏 */}
      <aside className={cn("hidden shrink-0 border-r border-sidebar-border transition-all md:block", collapsed ? "w-16" : "w-60")}>
        <SidebarInner />
      </aside>

      {/* 移动端抽屉 */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 md:hidden">
          <div className="absolute inset-0 bg-black/50" onClick={() => setMobileOpen(false)} />
          <aside className="absolute left-0 top-0 h-full w-60 shadow-xl">
            <SidebarInner />
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Header */}
        <header className="flex h-14 shrink-0 items-center gap-3 border-b px-4">
          <Button variant="ghost" size="icon" className="md:hidden" onClick={() => setMobileOpen(true)}>
            <PanelLeft className="h-5 w-5" />
          </Button>
          <Button variant="ghost" size="icon" className="hidden md:inline-flex" onClick={() => setCollapsed((c) => !c)}>
            {collapsed ? <PanelLeft className="h-5 w-5" /> : <ChevronLeft className="h-5 w-5" />}
          </Button>
          <div className="min-w-0">
            <h1 className="truncate text-base font-semibold">{meta.title}</h1>
            <p className="hidden truncate text-xs text-muted-foreground sm:block">{meta.sub}</p>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <div className="hidden items-center gap-2 rounded-md border bg-muted/40 px-2.5 py-1.5 text-xs text-muted-foreground lg:flex">
              <Search className="h-3.5 w-3.5" />
              <span>搜索表达式、算子…</span>
              <kbd className="ml-2 rounded border bg-background px-1 font-mono text-[10px]">⌘K</kbd>
            </div>
            <Badge variant="info" className="hidden gap-1 sm:inline-flex">
              <Zap className="h-3 w-3" /> 3 挖掘 + 2 基线 · 双口径
            </Badge>
            <Button variant="ghost" size="icon"><Bell className="h-4 w-4" /></Button>
            <Button variant="ghost" size="icon"><CircleHelp className="h-4 w-4" /></Button>
          </div>
        </header>

        <main className="flex-1 overflow-auto">
          <div className="mx-auto w-full max-w-[1500px] p-4 md:p-6">{children}</div>
        </main>
      </div>
    </div>
  )
}
