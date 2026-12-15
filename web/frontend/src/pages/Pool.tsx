import * as React from "react"
import { Layers3, Trophy, Activity, RefreshCw, ChevronRight, TrendingUp, TrendingDown } from "lucide-react"
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from "recharts"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table"
import { api } from "@/lib/api"

export default function Pool() {
  const [pools, setPools] = React.useState<any[]>([])
  const [selected, setSelected] = React.useState<string>("")
  const [detail, setDetail] = React.useState<any>(null)
  const [loading, setLoading] = React.useState(false)

  const load = React.useCallback(() => {
    api.poolList().then((d) => {
      setPools(d.items || [])
      if (!selected && d.items?.length) setSelected(d.items[0].path)
    }).catch(() => {})
  }, [selected])
  React.useEffect(() => { load() }, [])

  React.useEffect(() => {
    if (!selected) return
    setLoading(true)
    api.poolDetail(selected).then(setDetail).finally(() => setLoading(false))
  }, [selected])

  const weightData = React.useMemo(
    () => (detail?.rows || []).map((r: any) => ({ name: `α${r.index}`, weight: Math.abs(r.weight || 0), expr: r.expr })),
    [detail]
  )

  return (
    <div className="space-y-4">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2"><CardTitle className="text-sm text-muted-foreground">因子池数量</CardTitle><Layers3 className="h-4 w-4 text-muted-foreground" /></CardHeader>
          <CardContent><div className="text-2xl font-bold">{pools.length}</div></CardContent>
        </Card>
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2"><CardTitle className="text-sm text-muted-foreground">{detail?.kind === "baseline" ? "样本外 IC（基线）" : "最佳组合 IC"}</CardTitle><Trophy className="h-4 w-4 text-amber-500" /></CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-emerald-600">{detail?.best_ic ?? "—"}</div>
            <p className="mt-1 text-[10px] text-muted-foreground">{detail?.kind === "baseline" ? "LGBM 基线的样本外 IC，与挖掘同口径" : "挖掘因子池组合的样本外 IC"}</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2"><CardTitle className="text-sm text-muted-foreground">样本外总收益率</CardTitle><TrendingUp className="h-4 w-4 text-red-500" /></CardHeader>
          <CardContent>
            <div className={`text-2xl font-bold ${(detail?.trade_metrics?.total_return ?? 0) >= 0 ? "text-red-600" : "text-emerald-600"}`}>
              {detail?.trade_metrics?.total_return !== undefined && detail?.trade_metrics?.total_return !== null ? `${(detail.trade_metrics.total_return * 100).toFixed(1)}%` : "—"}
            </div>
            <p className="mt-1 text-[10px] text-muted-foreground">与回测页同口径的真实落盘值</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2"><CardTitle className="text-sm text-muted-foreground">最大回撤</CardTitle><TrendingDown className="h-4 w-4 text-slate-500" /></CardHeader>
          <CardContent>
            <div className="text-2xl font-bold text-slate-700">
              {detail?.trade_metrics?.max_drawdown !== undefined && detail?.trade_metrics?.max_drawdown !== null ? `${(detail.trade_metrics.max_drawdown * 100).toFixed(1)}%` : "—"}
            </div>
            <p className="mt-1 text-[10px] text-muted-foreground">越小越好；旧产物无此值显示「—」</p>
          </CardContent>
        </Card>
        <Card>
          <CardHeader className="flex flex-row items-center justify-between pb-2"><CardTitle className="text-sm text-muted-foreground">当前池因子数</CardTitle><Activity className="h-4 w-4 text-sky-500" /></CardHeader>
          <CardContent><div className="text-2xl font-bold">{detail?.rows?.length ?? "—"}</div></CardContent>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-12">
        <Card className="lg:col-span-3">
          <CardHeader className="flex flex-row items-center justify-between">
            <CardTitle className="text-base">已保存因子池</CardTitle>
            <Button variant="ghost" size="icon" onClick={load}><RefreshCw className="h-4 w-4" /></Button>
          </CardHeader>
          <CardContent>
            <div className="space-y-1.5">
              {pools.map((p) => (
                <button key={p.path} onClick={() => setSelected(p.path)} className={`flex w-full items-center gap-2 rounded-md border p-2.5 text-left hover:bg-muted/50 ${selected === p.path ? "border-primary/40 bg-primary/5" : ""}`}>
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-[11px] font-medium">{p.name}</p>
                    <p className="text-[10px] text-muted-foreground">{p.size} 条 · {p.metric_label ?? "IC"} {p.best_ic}</p>
                    {(p.total_return !== undefined || p.max_drawdown !== undefined) && (
                      <p className="text-[10px] text-muted-foreground">
                        收益 <span className={((p.total_return ?? 0) >= 0) ? "text-red-600" : "text-emerald-600"}>{p.total_return !== undefined ? `${(p.total_return * 100).toFixed(1)}%` : "—"}</span>
                        {' · '}回撤 {p.max_drawdown !== undefined ? `${(p.max_drawdown * 100).toFixed(1)}%` : "—"}
                      </p>
                    )}
                  </div>
                  {p.demo && <Badge variant="outline" className="text-[9px]">示例</Badge>}
                  <ChevronRight className="h-3.5 w-3.5 text-muted-foreground" />
                </button>
              ))}
            </div>
          </CardContent>
        </Card>

        <div className="space-y-4 lg:col-span-9">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">{detail?.method === "naive" ? "买入持有指标" : detail?.kind === "baseline" ? "基线特征重要性" : "因子明细"}</CardTitle>
              <CardDescription>
                {detail?.name} · {detail?.method === "naive" ? "样本外交易日" : "评估次数"} {detail?.eval_cnt ?? "—"}
                {detail?.note && <span className="mt-1 block text-[10px]">{detail.note}</span>}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {loading ? (
                <div className="py-10 text-center text-sm text-muted-foreground">加载中…</div>
              ) : (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead className="w-12">#</TableHead>
                      <TableHead>{detail?.method === "naive" ? "指标" : detail?.kind === "baseline" ? "特征" : "表达式"}</TableHead>
                      <TableHead className="text-right">{detail?.method === "naive" ? "数值" : "权重"}</TableHead>
                      <TableHead className="text-right">IC</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {(detail?.rows || []).map((r: any) => (
                      <TableRow key={r.index}>
                        <TableCell className="font-mono text-xs text-muted-foreground">{r.index}</TableCell>
                        <TableCell><code className="text-xs">{r.expr}</code></TableCell>
                        <TableCell className={`text-right font-mono text-xs ${(r.weight||0) >= 0 ? "text-red-600" : "text-emerald-600"}`}>{r.weight}</TableCell>
                        <TableCell className="text-right font-mono text-xs">{r.ic}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">权重分布</CardTitle>
              <CardDescription>组合中每条因子的绝对权重</CardDescription>
            </CardHeader>
            <CardContent className="pl-2">
              <div className="h-[200px]">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={weightData} margin={{ left: 8, right: 8 }}>
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} width={40} />
                    <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} formatter={(v: any) => [v, "绝对权重"]} />
                    <Bar dataKey="weight" radius={[4, 4, 0, 0]} barSize={32}>
                      {weightData.map((_: any, i: number) => <Cell key={i} fill={["#7c3aed", "#2563eb", "#0891b2", "#ea580c", "#db2777"][i % 5]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
