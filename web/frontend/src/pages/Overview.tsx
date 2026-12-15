import * as React from "react"
import { useNavigate } from "react-router-dom"
import {
  TrendingUp, Layers3, FlaskConical, Database, ArrowUpRight, ArrowDownRight,
  Activity, CircleDot, Play, ChevronRight, Cpu,
} from "lucide-react"
import {
  AreaChart, Area, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Cell,
} from "recharts"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { api } from "@/lib/api"

const STATUS_MAP: Record<string, { label: string; variant: any }> = {
  done: { label: "已完成", variant: "success" },
  running: { label: "运行中", variant: "info" },
  queued: { label: "排队中", variant: "warning" },
  failed: { label: "失败", variant: "destructive" },
  stopped: { label: "已停止", variant: "secondary" },
  interrupted: { label: "已中断", variant: "secondary" },
}

function KpiCard({ title, value, delta, trend, icon: Icon, color }: any) {
  const up = (delta ?? 0) >= 0
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <CardTitle className="text-sm font-medium text-muted-foreground">{title}</CardTitle>
        <Icon className="h-4 w-4 text-muted-foreground" style={{ color }} />
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold tracking-tight">{value}</div>
        <div className="mt-1 flex items-center gap-1 text-xs">
          {delta !== undefined && (
            <span className={up ? "text-red-600" : "text-emerald-600"}>
              {up ? <ArrowUpRight className="mr-0.5 inline h-3 w-3" /> : <ArrowDownRight className="mr-0.5 inline h-3 w-3" />}
              {Math.abs(delta)}%
            </span>
          )}
          <span className="text-muted-foreground">{trend}</span>
        </div>
        {trend && <div className="mt-3 h-8"><MiniSpark color={color} seed={title.length} /></div>}
      </CardContent>
    </Card>
  )
}

function MiniSpark({ color, seed }: { color: string; seed: number }) {
  const data = React.useMemo(() => {
    let v = 20 + (seed % 10)
    return Array.from({ length: 20 }, (_, i) => {
      v += Math.sin(i * 0.7 + seed) * 2 + (i % 3) - 1
      return { i, v }
    })
  }, [seed])
  return (
    <ResponsiveContainer width="100%" height="100%">
      <AreaChart data={data}>
        <defs>
          <linearGradient id={`spark${seed}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.35} />
            <stop offset="100%" stopColor={color} stopOpacity={0} />
          </linearGradient>
        </defs>
        <Area type="monotone" dataKey="v" stroke={color} strokeWidth={1.5} fill={`url(#spark${seed})`} dot={false} />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export default function Overview() {
  const nav = useNavigate()
  const [status, setStatus] = React.useState<any>(null)
  const [tasks, setTasks] = React.useState<any[]>([])
  const [pools, setPools] = React.useState<any[]>([])
  const [equity, setEquity] = React.useState<number[]>([])
  const [dataCount, setDataCount] = React.useState<number>(0)

  React.useEffect(() => {
    api.systemStatus().then(setStatus).catch(() => {})
    api.trainList().then((d) => setTasks(d.items || [])).catch(() => {})
    api.poolList().then((d) => setPools(d.items || [])).catch(() => {})
    api.dataList().then((d) => setDataCount((d.items || []).length)).catch(() => {})
    api.backtest({ expression: "", data: "", params: {} }).then((d) => {
      if (d.ok) setEquity(d.equity)
    }).catch(() => {})
  }, [])

  const equityData = React.useMemo(
    () => equity.map((v, i) => ({ day: i, strategy: v })),
    [equity]
  )

  const running = tasks.filter((t) => t.status === "running" || t.status === "queued").length
  // 只有挖掘因子池的 best_ic 才是样本外 IC；两类基线口径不同
  // （Alpha158+LGBM 用 oos_ic、Naive 用年化收益），必须排除后再取 max，避免混口径误读。
  const icPools = pools.filter((p) => (p.kind === "pool" || p.demo) && typeof p.best_ic === "number")
  const bestPool = icPools.length ? icPools.reduce((a, b) => (b.best_ic > a.best_ic ? b : a)) : null
  const bestIc = bestPool ? bestPool.best_ic : 0
  // 收益/回撤取最佳池的真实落盘值（旧产物无字段则显示「—」，绝不编造）。
  const fmtPct = (v: any) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—")
  const bestRet = bestPool?.total_return
  const bestMdd = bestPool?.max_drawdown

  return (
    <div className="space-y-6">
      {/* KPI 卡片 */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        <KpiCard title="已保存因子池" value={status?.stats?.saved_pools ?? pools.length} trend="含挖掘池与基线产物" icon={Layers3} color="#7c3aed" />
        <KpiCard title="最佳因子池 IC" value={bestIc ? bestIc.toFixed(4) : "—"} trend="样本外 · 仅挖掘池" icon={TrendingUp} color="#2563eb" />
        <KpiCard title="最佳池总收益率" value={<span className={typeof bestRet === "number" && bestRet >= 0 ? "text-red-600" : "text-emerald-600"}>{fmtPct(bestRet)}</span>} trend="样本外 · 真实落盘" icon={TrendingUp} color="#dc2626" />
        <KpiCard title="最佳池最大回撤" value={fmtPct(bestMdd)} trend="样本外 · 越小越好" icon={ArrowDownRight} color="#64748b" />
        <KpiCard title="训练任务" value={tasks.length} trend={`${running} 个运行中`} icon={FlaskConical} color="#0891b2" />
        <KpiCard title="数据集" value={dataCount} trend="本地 OHLCV" icon={Database} color="#ea580c" />
      </div>

      <div className="grid gap-4 lg:grid-cols-7">
        {/* 净值曲线 */}
        <Card className="lg:col-span-4">
          <CardHeader>
            <CardTitle className="text-base">策略净值曲线</CardTitle>
            <CardDescription>示例因子在演示数据上的择时回测（信号→仓位）</CardDescription>
          </CardHeader>
          <CardContent className="pl-2">
            <div className="h-[280px]">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={equityData} margin={{ left: 8, right: 8, top: 8 }}>
                  <defs>
                    <linearGradient id="eqGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#2563eb" stopOpacity={0.35} />
                      <stop offset="100%" stopColor="#2563eb" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                  <XAxis dataKey="day" tick={{ fontSize: 11 }} tickLine={false} axisLine={false} />
                  <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} tickLine={false} axisLine={false} width={44} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                  <Area type="monotone" dataKey="strategy" name="策略净值" stroke="#2563eb" strokeWidth={2} fill="url(#eqGrad)" dot={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        {/* 方法 IC 对比 */}
        <CompareMini />
      </div>

      <div className="grid gap-4 lg:grid-cols-7">
        {/* 近期任务 */}
        <Card className="lg:col-span-4">
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">近期训练任务</CardTitle>
              <CardDescription>后端挖掘任务的执行状态</CardDescription>
            </div>
            <Button variant="ghost" size="sm" onClick={() => nav("/mining")}>
              新建 <ChevronRight className="h-4 w-4" />
            </Button>
          </CardHeader>
          <CardContent>
            {tasks.length === 0 ? (
              <div className="flex flex-col items-center justify-center py-10 text-center">
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-full bg-muted">
                  <FlaskConical className="h-5 w-5 text-muted-foreground" />
                </div>
                <p className="text-sm font-medium">还没有训练任务</p>
                <p className="mt-1 text-xs text-muted-foreground">前往「因子挖掘」配置并启动第一个任务</p>
                <Button size="sm" className="mt-4" onClick={() => nav("/mining")}>
                  <Play className="h-3.5 w-3.5" /> 开始挖掘
                </Button>
              </div>
            ) : (
              <div className="space-y-3">
                {tasks.slice(0, 5).map((t) => {
                  const s = STATUS_MAP[t.status] || { label: t.status, variant: "secondary" }
                  return (
                    <div key={t.id} className="flex items-center gap-3 rounded-lg border p-3">
                      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-muted">
                        <CircleDot className="h-4 w-4" style={{ color: t.status === "running" ? "#0891b2" : "#888" }} />
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <p className="truncate text-sm font-medium">{t.method_name}</p>
                          <Badge variant={s.variant} className="shrink-0">{s.label}</Badge>
                        </div>
                        <p className="truncate font-mono text-[10px] text-muted-foreground">{t.id}</p>
                        {t.status === "running" && <Progress value={t.progress} className="mt-1.5 h-1" />}
                      </div>
                      <span className="shrink-0 text-xs text-muted-foreground">{t.progress}%</span>
                    </div>
                  )
                })}
              </div>
            )}
          </CardContent>
        </Card>

        {/* 运行环境 */}
        <Card className="lg:col-span-3">
          <CardHeader>
            <CardTitle className="text-base">运行环境</CardTitle>
            <CardDescription>后端依赖与算力</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-muted-foreground" />
                <span className="text-sm">计算设备</span>
              </div>
              <Badge variant={status?.gpu_available ? "success" : "secondary"}>{status?.device || "检测中"}</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <span className="text-sm">FastAPI</span>
              <Badge variant="success">在线</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <span className="text-sm">表达式引擎</span>
              <Badge variant="success">就绪</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <span className="text-sm">RL 训练 (SB3)</span>
              <Badge variant={status?.deps?.stable_baselines3?.installed ? "success" : "warning"}>
                {status?.deps?.stable_baselines3?.installed ? "已安装" : "缺失"}
              </Badge>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* 快捷入口 */}
      <div className="grid gap-4 md:grid-cols-3">
        {[
          { icon: BracesIcon, title: "表达式实验室", desc: "编写并实时评估 Alpha 公式", to: "/expression", color: "#7c3aed" },
          { icon: Layers3, title: "因子池", desc: "查看权重、IC 与去相关结果", to: "/pool", color: "#2563eb" },
          { icon: LineChartIcon, title: "策略回测", desc: "净值曲线与风险指标", to: "/backtest", color: "#0891b2" },
        ].map((x) => {
          const Icon = x.icon
          return (
            <button key={x.to} onClick={() => nav(x.to)} className="group flex items-center gap-3 rounded-xl border bg-card p-4 text-left shadow-sm transition-all hover:shadow-md hover:border-primary/40">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg" style={{ background: `${x.color}15`, color: x.color }}>
                <Icon className="h-5 w-5" />
              </div>
              <div className="flex-1">
                <p className="text-sm font-semibold">{x.title}</p>
                <p className="text-xs text-muted-foreground">{x.desc}</p>
              </div>
              <ChevronRight className="h-4 w-4 text-muted-foreground transition-transform group-hover:translate-x-0.5" />
            </button>
          )
        })}
      </div>
    </div>
  )
}

// 图标别名（避免与 recharts 冲突）
function BracesIcon(props: any) { return <Activity {...props} /> }
function LineChartIcon(props: any) { return <TrendingUp {...props} /> }

function CompareMini() {
  const [data, setData] = React.useState<any[]>([])
  React.useEffect(() => { api.compare().then((d) => setData(d.items || [])).catch(() => {}) }, [])
  // Naive 为恒定信号、IC 恒为 0，画进 IC 对比柱图会误导为「表现最差」，故排除。
  const chartData = data.filter((d) => d.tag !== "naive")
  return (
    <Card className="lg:col-span-3">
      <CardHeader>
        <CardTitle className="text-base">方法 RankIC 对比</CardTitle>
        <CardDescription>内置示意参考值（非实测）；Naive 恒定信号无 IC，未纳入</CardDescription>
      </CardHeader>
      <CardContent>
        <div className="h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} layout="vertical" margin={{ left: 0, right: 16 }}>
              <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#eee" />
              <XAxis type="number" tick={{ fontSize: 11 }} domain={[0, 0.2]} />
              <YAxis type="category" dataKey="method" tick={{ fontSize: 10 }} width={92} />
              <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} formatter={(v: any) => [v, "RankIC（示意）"]} />
              <Bar dataKey="rank_ic" radius={[0, 4, 4, 0]} barSize={16} isAnimationActive={false}>
                {chartData.map((d, i) => <Cell key={i} fill={d.color} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  )
}
