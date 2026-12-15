import * as React from "react"
import { LineChart as LineChartIcon, Play, Loader2, TrendingUp, TrendingDown, Activity, Target } from "lucide-react"
import { Area, Line, ComposedChart, CartesianGrid, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from "recharts"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { api, type Catalog } from "@/lib/api"
import { pnlColorHex } from "@/lib/utils"

export default function Backtest() {
  const [catalog, setCatalog] = React.useState<Catalog | null>(null)
  const [expr, setExpr] = React.useState("Sub(Div(Ref($close,20),$close),1)")
  const [dataFile, setDataFile] = React.useState("")
  const [dataFiles, setDataFiles] = React.useState<string[]>([])
  const [params, setParams] = React.useState<Record<string, any>>({})
  const [result, setResult] = React.useState<any>(null)
  const [busy, setBusy] = React.useState(false)

  React.useEffect(() => {
    api.catalog().then((c) => {
      setCatalog(c)
      const p: Record<string, any> = {}
      c.backtest_params.forEach((x: any) => { p[x.key] = x.default })
      setParams(p)
    }).catch(() => {})
    api.dataList().then((d) => setDataFiles((d.items || []).map((i: any) => i.name))).catch(() => {})
  }, [])

  const data = React.useMemo(() => {
    const eq = result?.equity || []
    const bm = result?.benchmark || []
    return eq.map((v: number, i: number) => ({ i, strategy: v, benchmark: bm[i] }))
  }, [result])

  async function run() {
    setBusy(true)
    try { setResult(await api.backtest({ expression: expr, data: dataFile, params })) } finally { setBusy(false) }
  }

  const m = result?.metrics
  return (
    <div className="grid gap-4 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">回测配置</CardTitle>
            <CardDescription>单标的择时简化回测：信号 → 仓位（tanh）→ 净值</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <Label className="text-xs">信号表达式（空=默认动量因子）</Label>
              <Textarea className="mt-1.5 min-h-[64px] text-xs" value={expr} onChange={(e) => setExpr(e.target.value)} />
            </div>
            <div>
              <Label className="text-xs">回测数据</Label>
              <Select value={dataFile || "__demo"} onValueChange={(v) => setDataFile(v === "__demo" ? "" : v)}>
                <SelectTrigger className="mt-1.5 h-8 text-xs"><SelectValue /></SelectTrigger>
                <SelectContent>
                  <SelectItem value="__demo" className="text-xs">示例数据</SelectItem>
                  {dataFiles.map((f) => <SelectItem key={f} value={f} className="text-xs font-mono">{f}</SelectItem>)}
                </SelectContent>
              </Select>
            </div>
            {catalog?.backtest_params.map((p) => (
              <div key={p.key}>
                {p.type === "float" && p.min !== undefined && p.max ? (
                  <>
                    <div className="mb-1.5 flex items-center justify-between"><Label className="text-xs">{p.label}</Label><span className="font-mono text-[10px] text-muted-foreground">{params[p.key]}</span></div>
                    <Slider value={[params[p.key] ?? p.default]} min={p.min} max={p.max} step={p.step} onValueChange={([v]) => setParams({ ...params, [p.key]: v })} />
                  </>
                ) : p.type === "select" ? (
                  <>
                    <Label className="text-xs">{p.label}</Label>
                    <Select value={String(params[p.key] ?? p.default)} onValueChange={(v) => setParams({ ...params, [p.key]: v })}>
                      <SelectTrigger className="mt-1.5 h-8 text-xs"><SelectValue /></SelectTrigger>
                      <SelectContent>{p.options?.map((o) => <SelectItem key={o} value={o} className="text-xs">{o}</SelectItem>)}</SelectContent>
                    </Select>
                  </>
                ) : (
                  <>
                    <Label className="text-xs">{p.label}</Label>
                    <Input type={p.type === "int" || p.type === "float" ? "number" : "text"} className="mt-1.5 h-8 text-xs" value={params[p.key] ?? p.default} onChange={(e) => setParams({ ...params, [p.key]: p.type === "int" ? parseInt(e.target.value) : p.type === "float" ? parseFloat(e.target.value) : e.target.value })} />
                  </>
                )}
                <p className="mt-1 text-[10px] text-muted-foreground">{p.desc}</p>
              </div>
            ))}
            <Button className="w-full" onClick={run} disabled={busy}>
              {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} 运行回测
            </Button>
            <p className="text-[10px] leading-relaxed text-muted-foreground">
              注：本项目为单标的择时简化回测，未采用原项目 Qlib 的 TopkDropoutStrategy 多股票组合策略。图中「基准净值」为买入持有，即「方法对比」页的 Naive 基线（样本外起点买入后不动），可直观看出策略是否跑赢「不折腾」下限。
            </p>
          </CardContent>
        </Card>
      </div>

      <div className="space-y-4 lg:col-span-8">
        {result?.ok ? (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <Metric title="夏普比率" value={m.sharpe} icon={Activity} color="#2563eb" />
              <Metric title="年化收益" value={m.annual_return !== undefined ? `${(m.annual_return*100).toFixed(1)}%` : "—"} icon={TrendingUp} color={pnlColorHex(m.annual_return)} />
              <Metric title="累计收益" value={m.total_return !== undefined ? `${(m.total_return*100).toFixed(1)}%` : "—"} icon={TrendingUp} color={pnlColorHex(m.total_return)} />
              <Metric title="最大回撤" value={m.max_drawdown !== undefined ? `${(m.max_drawdown*100).toFixed(1)}%` : "—"} icon={TrendingDown} color="#dc2626" />
              <Metric title="胜率" value={m.win_rate !== undefined ? `${(m.win_rate*100).toFixed(1)}%` : "—"} icon={Target} color="#7c3aed" />
            </div>
            <Card>
              <CardHeader>
                <CardTitle className="text-base">净值曲线</CardTitle>
                <CardDescription>策略 vs 买入持有基准 · {result.n_days} 个交易日</CardDescription>
              </CardHeader>
              <CardContent className="pl-2">
                <div className="h-[340px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <ComposedChart data={data} margin={{ left: 8, right: 8, top: 8 }}>
                      <defs>
                        <linearGradient id="btGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#2563eb" stopOpacity={0.3} />
                          <stop offset="100%" stopColor="#2563eb" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                      <XAxis dataKey="i" tick={{ fontSize: 10 }} tickLine={false} axisLine={false} />
                      <YAxis tick={{ fontSize: 10 }} tickLine={false} axisLine={false} width={48} domain={["auto", "auto"]} />
                      <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Area type="monotone" dataKey="strategy" name="策略净值" stroke="#2563eb" strokeWidth={2} fill="url(#btGrad)" dot={false} />
                      <Line type="monotone" dataKey="benchmark" name="基准净值" stroke="#9ca3af" strokeWidth={1.5} dot={false} />
                    </ComposedChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
            <BacktestTrace result={result} />
          </>
        ) : result && !result.ok ? (
          <Card><CardContent className="pt-6"><div className="rounded-md bg-red-50 p-3 text-xs text-red-700">{result.error}</div></CardContent></Card>
        ) : (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-32 text-center">
              <LineChartIcon className="h-12 w-12 text-muted-foreground" />
              <p className="mt-3 text-sm font-medium">配置参数后点击「运行回测」</p>
              <p className="mt-1 text-xs text-muted-foreground">将展示夏普、年化、回撤、胜率与净值曲线</p>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  )
}

function Metric({ title, value, icon: Icon, color }: any) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-1"><CardTitle className="text-[11px] text-muted-foreground">{title}</CardTitle><Icon className="h-3.5 w-3.5" style={{ color }} /></CardHeader>
      <CardContent><div className="text-lg font-bold" style={{ color }}>{value ?? "—"}</div></CardContent>
    </Card>
  )
}

/** 回测执行轨迹：阶段耗时 + 关键中间量快照，让回测不再是黑盒。 */
export function BacktestTrace({ result }: { result: any }) {
  const trace = result?.trace
  const logs: string[] = result?.logs || []
  if (!trace && logs.length === 0) return null

  const statRow = (label: string, s: any) => (
    <div className="flex items-center justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono">
        {s ? `min ${s.min} · max ${s.max} · μ ${s.mean} · σ ${s.std}` : "—"}
      </span>
    </div>
  )

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-base">执行轨迹与诊断</CardTitle>
        <CardDescription>各阶段耗时与信号/成本中间量，便于核对回测过程</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {logs.length > 0 && (
          <div className="rounded-md bg-zinc-950 p-3 font-mono text-[10px] leading-relaxed text-zinc-300">
            {logs.map((line, i) => <div key={i} className="whitespace-pre-wrap break-all">{line}</div>)}
          </div>
        )}
        {trace && (
          <div className="grid gap-3 md:grid-cols-2">
            <div className="space-y-1.5 rounded-lg border p-3 text-[11px]">
              <p className="mb-1 font-semibold">信号与仓位</p>
              {statRow("信号 signal", trace.signal)}
              {statRow("仓位 position", trace.position)}
              {statRow("策略收益", trace.strategy_return)}
            </div>
            <div className="space-y-1.5 rounded-lg border p-3 text-[11px]">
              <p className="mb-1 font-semibold">成本与换手</p>
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">换手 turnover</span>
                <span className="font-mono">μ {trace.turnover?.mean} · Σ {trace.turnover?.sum}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">成本 cost</span>
                <span className="font-mono">μ {trace.cost?.mean} · Σ {trace.cost?.sum}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">交易日</span>
                <span className="font-mono">{trace.n_days}</span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-muted-foreground">表达式</span>
                <span className="truncate font-mono" title={trace.expression}>{trace.expression}</span>
              </div>
            </div>
          </div>
        )}
        {trace?.events?.length > 0 && (
          <div className="space-y-1 text-[11px]">
            <p className="mb-1 font-semibold">阶段耗时</p>
            {trace.events.map((e: any, i: number) => (
              <div key={i} className="flex items-center justify-between rounded bg-muted/40 px-2 py-1">
                <span className="font-mono text-muted-foreground">{e.stage}</span>
                <span className="font-mono">累计 {e.ms}ms · 本步 {e.step_ms}ms</span>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}
