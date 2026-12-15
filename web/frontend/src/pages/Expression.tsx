import * as React from "react"
import {
  Braces, Play, Check, X, Loader2, Copy, Wand2, Info,
  TrendingUp, Activity, Sigma,
} from "lucide-react"
import { AreaChart, Area, CartesianGrid, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Textarea } from "@/components/ui/textarea"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Separator } from "@/components/ui/separator"
import { cn } from "@/lib/utils"
import { api, type Catalog } from "@/lib/api"

const OP_COLORS: Record<string, string> = {
  unary: "#7c3aed", binary: "#2563eb", rolling: "#0891b2", pair_rolling: "#ea580c",
}
const OP_LABELS: Record<string, string> = {
  unary: "一元", binary: "二元", rolling: "滚动", pair_rolling: "双序列",
}

export default function Expression() {
  const [catalog, setCatalog] = React.useState<Catalog | null>(null)
  const [expr, setExpr] = React.useState("Sub(Div(Ref($close,20),$close),1)")
  const [horizon, setHorizon] = React.useState(5)
  const [icPeriod, setIcPeriod] = React.useState(20)
  const [backtrack, setBacktrack] = React.useState(60)
  const [trainEnd, setTrainEnd] = React.useState("")
  const [dataFile, setDataFile] = React.useState("")
  const [dataFiles, setDataFiles] = React.useState<string[]>([])
  const [parseState, setParseState] = React.useState<{ ok: boolean; msg: string } | null>(null)
  const [result, setResult] = React.useState<any>(null)
  const [evaluating, setEvaluating] = React.useState(false)
  const [copied, setCopied] = React.useState(false)

  React.useEffect(() => {
    api.catalog().then(setCatalog).catch(() => {})
    api.dataList().then((d) => setDataFiles((d.items || []).map((i: any) => i.name))).catch(() => {})
  }, [])

  function insertToken(t: string) {
    setExpr((e) => e + (e.trim() ? " " : "") + t)
  }

  async function validate() {
    const d = await api.parse(expr)
    setParseState({ ok: d.ok, msg: d.ok ? `合法：${d.expression}` : d.error })
  }

  async function evaluate() {
    setEvaluating(true)
    try {
      const v = await api.parse(expr)
      setParseState({ ok: v.ok, msg: v.ok ? `合法：${v.expression}` : v.error })
      if (!v.ok) return
      const r = await api.evaluate({ expression: expr, data: dataFile, target_horizon: horizon, ic_period: icPeriod, max_backtrack_days: backtrack, train_end: trainEnd })
      setResult(r)
    } finally {
      setEvaluating(false)
    }
  }

  const series = React.useMemo(
    () => (result?.ic_series || []).map((v: number, i: number) => ({ i, ic: v })),
    [result]
  )

  return (
    <div className="grid gap-4 lg:grid-cols-12">
      {/* 左：组件库 */}
      <div className="lg:col-span-4">
        <Card className="h-full">
          <CardHeader>
            <CardTitle className="text-base">组件库</CardTitle>
            <CardDescription>点击插入到表达式（前缀语法）</CardDescription>
          </CardHeader>
          <CardContent>
            <Tabs defaultValue="operators">
              <TabsList className="grid w-full grid-cols-3">
                <TabsTrigger value="operators" className="text-xs">算子</TabsTrigger>
                <TabsTrigger value="features" className="text-xs">字段</TabsTrigger>
                <TabsTrigger value="presets" className="text-xs">示例</TabsTrigger>
              </TabsList>

              <TabsContent value="operators" className="mt-3">
                <ScrollArea className="h-[420px] pr-2">
                  <div className="space-y-1">
                    {catalog?.operators.map((op) => (
                      <button
                        key={op.name}
                        onClick={() => insertToken(op.name)}
                        className="flex w-full items-center gap-2 rounded-md border p-2 text-left hover:bg-muted/60"
                      >
                        <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: OP_COLORS[op.kind] }} />
                        <span className="font-mono text-xs font-semibold">{op.name}</span>
                        <Badge variant="outline" className="ml-auto shrink-0 text-[9px]">{OP_LABELS[op.kind]}·{op.arity}</Badge>
                        <span className="sr-only">{op.desc}</span>
                      </button>
                    ))}
                  </div>
                </ScrollArea>
                <p className="mt-2 text-[10px] text-muted-foreground">注：当前 44 个算子已全部默认启用，均可直接点击插入；颜色区分算子类别（一元 / 二元 / 滚动 / 双序列滚动）。</p>
              </TabsContent>

              <TabsContent value="features" className="mt-3">
                <div className="grid grid-cols-2 gap-2">
                  {catalog?.features.map((f) => (
                    <button key={f.key} onClick={() => insertToken(f.name)} className="flex items-center gap-2 rounded-md border p-2 text-left hover:bg-muted/60">
                      <span className="font-mono text-xs font-semibold">{f.name}</span>
                      <span className="ml-auto text-[10px] text-muted-foreground">{f.desc}</span>
                    </button>
                  ))}
                </div>
                <Separator className="my-3" />
                <p className="mb-1 text-xs font-semibold">时间窗（d）</p>
                <div className="flex flex-wrap gap-1.5">
                  {catalog?.delta_times.map((d) => (
                    <button key={d} onClick={() => insertToken(String(d))} className="rounded border px-2 py-1 font-mono text-xs hover:bg-muted">{d}</button>
                  ))}
                </div>
                <p className="mb-1 mt-3 text-xs font-semibold">常数</p>
                <div className="flex flex-wrap gap-1.5">
                  {catalog?.constants.map((c, i) => (
                    <button key={i} onClick={() => insertToken(String(c))} className="rounded border px-2 py-1 font-mono text-xs hover:bg-muted">{c}</button>
                  ))}
                </div>
              </TabsContent>

              <TabsContent value="presets" className="mt-3">
                <div className="space-y-1.5">
                  {catalog?.expression_presets.map((p) => (
                    <button key={p.name} onClick={() => { setExpr(p.expr); setParseState(null); setResult(null) }} className="flex w-full flex-col gap-1 rounded-md border p-2.5 text-left hover:bg-muted/60">
                      <span className="text-xs font-semibold">{p.name}</span>
                      <code className="truncate font-mono text-[10px] text-muted-foreground">{p.expr}</code>
                    </button>
                  ))}
                </div>
              </TabsContent>
            </Tabs>
          </CardContent>
        </Card>
      </div>

      {/* 右：编辑器 + 结果 */}
      <div className="space-y-4 lg:col-span-8">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">表达式编辑器</CardTitle>
              <CardDescription>AlphaGen 用前缀函数式语法：Op(arg1, arg2)</CardDescription>
            </div>
            <Badge variant="outline"><Braces className="mr-1 h-3 w-3" />前缀语法</Badge>
          </CardHeader>
          <CardContent className="space-y-3">
            <Textarea
              value={expr}
              onChange={(e) => { setExpr(e.target.value); setParseState(null) }}
              className="min-h-[90px] text-sm"
              placeholder="例如：Sub(Div(Ref($close,20),$close),1)"
            />
            <div className="flex flex-wrap items-center gap-3 rounded-lg border bg-muted/20 p-2.5">
              <div className="flex items-center gap-2">
                <Label className="text-xs whitespace-nowrap">预测周期 h</Label>
                <Input type="number" className="h-8 w-16 text-xs" value={horizon} min={1} max={60} onChange={(e) => setHorizon(parseInt(e.target.value) || 5)} />
              </div>
              <div className="flex items-center gap-2">
                <Label className="text-xs whitespace-nowrap">IC 周期</Label>
                <Input type="number" className="h-8 w-16 text-xs" value={icPeriod} min={1} max={120} onChange={(e) => setIcPeriod(parseInt(e.target.value) || 20)} />
              </div>
              <div className="flex items-center gap-2">
                <Label className="text-xs whitespace-nowrap">回看天数</Label>
                <Input type="number" className="h-8 w-16 text-xs" value={backtrack} min={20} max={120} onChange={(e) => setBacktrack(parseInt(e.target.value) || 60)} />
              </div>
              <div className="flex items-center gap-2">
                <Label className="text-xs whitespace-nowrap">评价截止日</Label>
                <Input className="h-8 w-28 text-xs" placeholder="全区间" value={trainEnd} onChange={(e) => setTrainEnd(e.target.value)} />
              </div>
              <div className="flex items-center gap-2">
                <Label className="text-xs whitespace-nowrap">数据</Label>
                <Select value={dataFile || "__demo"} onValueChange={(v) => setDataFile(v === "__demo" ? "" : v)}>
                  <SelectTrigger className="h-8 w-40 text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__demo" className="text-xs">示例数据</SelectItem>
                    {dataFiles.map((f) => <SelectItem key={f} value={f} className="text-xs font-mono">{f}</SelectItem>)}
                  </SelectContent>
                </Select>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <Button variant="outline" size="sm" onClick={validate}><Check className="h-3.5 w-3.5" /> 校验语法</Button>
              <Button size="sm" onClick={evaluate} disabled={evaluating}>
                {evaluating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />} 运行评估
              </Button>
              <button onClick={() => { navigator.clipboard?.writeText(expr); setCopied(true); setTimeout(() => setCopied(false), 1200) }} className="rounded p-1.5 text-muted-foreground hover:bg-muted">
                {copied ? <Check className="h-4 w-4 text-emerald-500" /> : <Copy className="h-4 w-4" />}
              </button>
            </div>
            {parseState && (
              <div className={cn("flex items-start gap-2 rounded-md p-2.5 text-xs", parseState.ok ? "bg-emerald-50 text-emerald-700" : "bg-red-50 text-red-700")}>
                {parseState.ok ? <Check className="mt-0.5 h-3.5 w-3.5 shrink-0" /> : <X className="mt-0.5 h-3.5 w-3.5 shrink-0" />}
                <span className="break-all font-mono">{parseState.msg}</span>
              </div>
            )}
          </CardContent>
        </Card>

        {result && result.ok ? (
          <>
            <div className="grid gap-3 sm:grid-cols-3">
              <MetricCard title="IC" value={result.ic} color="#2563eb" icon={TrendingUp} hint="因子与未来收益相关系数" />
              <MetricCard title="Rank IC" value={result.rank_ic} color="#7c3aed" icon={Activity} hint="秩相关，抗异常值" />
              <MetricCard title="ICIR" value={result.icir} color="#0891b2" icon={Sigma} hint="IC 均值/标准差" />
            </div>
            <Card>
              <CardHeader>
                <CardTitle className="text-base">滚动 IC 序列</CardTitle>
                <CardDescription>周期 {icPeriod} · 共 {result.n_days} 个交易日 · 因子均值 {result.factor_mean}</CardDescription>
              </CardHeader>
              <CardContent className="pl-2">
                <div className="h-[240px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={series} margin={{ left: 8, right: 8 }}>
                      <defs>
                        <linearGradient id="icGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#7c3aed" stopOpacity={0.35} />
                          <stop offset="100%" stopColor="#7c3aed" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                      <XAxis dataKey="i" tick={{ fontSize: 10 }} tickLine={false} axisLine={false} />
                      <YAxis tick={{ fontSize: 10 }} tickLine={false} axisLine={false} width={48} />
                      <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                      <Area type="monotone" dataKey="ic" name="IC" stroke="#7c3aed" strokeWidth={1.5} fill="url(#icGrad)" dot={false} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </>
        ) : result && !result.ok ? (
          <Card><CardContent className="pt-6"><div className="rounded-md bg-red-50 p-3 text-xs text-red-700">{result.error}</div></CardContent></Card>
        ) : (
          <Card>
            <CardContent className="flex flex-col items-center justify-center py-16 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-muted"><Wand2 className="h-6 w-6 text-muted-foreground" /></div>
              <p className="text-sm font-medium">编写表达式并点击「运行评估」</p>
              <p className="mt-1 text-xs text-muted-foreground">将实时计算 IC、RankIC、ICIR 与滚动 IC 曲线</p>
              <div className="mt-4 flex items-center gap-1.5 rounded-md bg-muted/60 px-3 py-2 text-[10px] text-muted-foreground">
                <Info className="h-3 w-3" /> 提示：除法用 Div(a,b)，减法用 Sub(a,b)，引用用 Ref($close,20)
              </div>
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  )
}

function MetricCard({ title, value, color, icon: Icon, hint }: any) {
  return (
    <Card>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-1.5">
        <CardTitle className="text-xs font-medium text-muted-foreground">{title}</CardTitle>
        <Icon className="h-4 w-4" style={{ color }} />
      </CardHeader>
      <CardContent>
        <div className="text-2xl font-bold" style={{ color }}>{value ?? "—"}</div>
        <p className="mt-1 text-[10px] text-muted-foreground">{hint}</p>
      </CardContent>
    </Card>
  )
}
