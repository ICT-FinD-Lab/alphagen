import * as React from "react"
import { NavLink, useLocation } from "react-router-dom"
import {
  LayoutDashboard, FlaskConical, Braces, Layers3, Database,
  LineChart, GitCompareArrows, Settings2, ChevronLeft, PanelLeft,
  Search, Bell, Github, CircleHelp, Activity, Zap,
} from "lucide-react"
import { cn } from "@/lib/utils"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { ScrollArea } from "@/components/ui/scroll-area"

const NAV = [
  { group: "工作台", items: [
    { to: "/", label: "总览", icon: LayoutDashboard },
    { to: "/mining", label: "因子挖掘", icon: FlaskConical },
    { to: "/expression", label: "表达式实验室", icon: Braces },
  ]},
  { group: "资产", items: [
    { to: "/pool", label: "因子池", icon: Layers3 },
    { to: "/data", label: "数据管理", icon: Database },
  ]},
  { group: "分析", items: [
    { to: "/backtest", label: "回测", icon: LineChart },
    { to: "/compare", label: "方法对比", icon: GitCompareArrows },
  ]},
  { group: "系统", items: [
    { to: "/settings", label: "设置与状态", icon: Settings2 },
  ]},
]

const TITLES: Record<string, { title: string; sub: string }> = {
  "/": { title: "总览", sub: "因子挖掘平台运行状况与近期活动" },
  "/mining": { title: "因子挖掘", sub: "配置算法与参数，启动训练任务" },
  "/expression": { title: "表达式实验室", sub: "编写、校验并实时评估 Alpha 表达式" },
  "/pool": { title: "因子池", sub: "查看挖掘出的因子、权重与 IC 表现" },
  "/data": { title: "数据管理", sub: "上传、生成与预览 OHLCV 数据" },
  "/backtest": { title: "回测", sub: "用选中的因子运行策略回测" },
  "/compare": { title: "方法对比", sub: "四种挖掘方法的特性与表现对比" },
  "/settings": { title: "设置与状态", sub: "全局配置、依赖与运行环境" },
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
              {!collapsed && (
                <p className="mb-1 px-2 text-[10px] font-semibold uppercase tracking-wider text-sidebar-foreground/40">
                  {section.group}
                </p>
              )}
              <div className="flex flex-col gap-0.5">
                {section.items.map((item) => {
                  const Icon = item.icon
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      end={item.to === "/"}
                      onClick={() => setMobileOpen(false)}
                      className={({ isActive }) =>
                        cn(
                          "flex items-center gap-3 rounded-md px-2.5 py-2 text-sm font-medium transition-colors",
                          collapsed && "justify-center px-2",
                          isActive
                            ? "bg-sidebar-accent text-sidebar-accent-foreground"
                            : "text-sidebar-foreground/70 hover:bg-sidebar-accent/60 hover:text-sidebar-accent-foreground"
                        )
                      }
                      title={collapsed ? item.label : undefined}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      {!collapsed && <span>{item.label}</span>}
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
              <Github className="h-4 w-4 text-sidebar-foreground/60 hover:text-sidebar-foreground" />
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
              <Zap className="h-3 w-3" /> KDD'23 · HARLA'26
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
