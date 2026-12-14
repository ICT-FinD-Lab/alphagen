import * as React from "react"
import { Info, Check, X, Clock, Database } from "lucide-react"
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell, ReferenceLine } from "recharts"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table"
import { api } from "@/lib/api"

const METHOD_META: Record<string, { full: string; desc: string; pros: string; cons: string }> = {
  rl: { full: "AlphaGen (RL)", desc: "强化学习逐 token 构建表达式，按因子池组合表现给奖励", pros: "目标端到端、发现互补因子", cons: "需大量训练步数" },
  llm: { full: "HARLA (RL+LLM)", desc: "RL 与大模型交替迭代，LLM 改写因子", pros: "引入先验知识、样本效率高", cons: "依赖大模型 API，慢" },
  gp: { full: "遗传规划 GP", desc: "用 gplearn 做符号回归式搜索", pros: "实现简单、可并行", cons: "易早熟、表达式冗长" },
  dso: { full: "深度符号回归 DSO", desc: "用策略网络采样并优化表达式", pros: "兼顾深度与多样性", cons: "训练复杂、依赖多" },
  single_asset: { full: "单标的 RL", desc: "本项目新增适配层，时序 IC 评价，面向单标的", pros: "适配股/期/ETF/加密", cons: "需自行准备连续数据" },
  alpha158: { full: "Alpha158 基线", desc: "Qlib 经典手工因子集（158 个价量因子），非挖掘算法，直接计算作对比", pros: "权威基线、横截面+单标的双口径", cons: "固定因子集，无法发现新公式" },
  alpha158_lgbm: { full: "Alpha158 + LightGBM ★基线", desc: "158 个手工因子作特征训练 LightGBM 预测未来收益，是你需要超越的强对手", pros: "监督学习、样本外 IC 与挖掘同口径可直接比", cons: "固定因子集，非符号挖掘；训练集易过拟合" },
}

export default function Compare() {
  const [data, setData] = React.useState<any[]>([])
  const [note, setNote] = React.useState("")
  React.useEffect(() => { api.compare().then((d) => { setData(d.items || []); setNote(d.note) }).catch(() => {}) }, [])

  return (
    <div className="space-y-4">
      <div className="flex items-start gap-2 rounded-lg border bg-muted/30 p-3 text-xs text-muted-foreground">
        <Info className="mt-0.5 h-4 w-4 shrink-0" />
        <span>{note || "加载中…"}</span>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">IC / RankIC 对比</CardTitle>
            <CardDescription>各方法参考值</CardDescription>
          </CardHeader>
          <CardContent className="pl-2">
            <div className="h-[300px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data} margin={{ left: 8, right: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#eee" />
                  <XAxis dataKey="method" tick={{ fontSize: 9 }} interval={0} />
                  <YAxis tick={{ fontSize: 10 }} domain={[0, 0.2]} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <ReferenceLine y={0.12} stroke="#c2410c" strokeDasharray="4 3" label={{ value: "LGBM 基线", position: "right", fill: "#c2410c", fontSize: 9 }} />
                  <Bar dataKey="ic" name="IC" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    {data.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Bar>
                  <Bar dataKey="rank_ic" name="RankIC" radius={[4, 4, 0, 0]} fillOpacity={0.5} isAnimationActive={false}>
                    {data.map((d, i) => <Cell key={i} fill={d.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">方法特性矩阵</CardTitle>
            <CardDescription>速度、数据依赖与适用面</CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader><TableRow>
                <TableHead>方法</TableHead><TableHead>速度</TableHead><TableHead>单标的</TableHead><TableHead>横截面</TableHead><TableHead>IC</TableHead>
              </TableRow></TableHeader>
              <TableBody>
                {data.map((d) => (
                  <TableRow key={d.tag}>
                    <TableCell className="text-xs font-medium">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: d.color }} />{d.method}
                    </TableCell>
                    <TableCell><Badge variant={d.speed === "快" ? "success" : d.speed === "慢" ? "warning" : "info"} className="text-[10px]"><Clock className="mr-1 h-3 w-3" />{d.speed}</Badge></TableCell>
                    <TableCell>{d.single_asset ? <Check className="h-4 w-4 text-emerald-500" /> : <X className="h-4 w-4 text-red-500" />}</TableCell>
                    <TableCell>{d.cross_section ? <Check className="h-4 w-4 text-emerald-500" /> : <X className="h-4 w-4 text-red-500" />}</TableCell>
                    <TableCell className="font-mono text-xs">{d.ic}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
        {data.map((d) => {
          const meta = METHOD_META[d.tag] || { full: d.method, desc: "", pros: "", cons: "" }
          return (
            <Card key={d.tag}>
              <CardHeader>
                <div className="flex items-center gap-2">
                  <span className="h-3 w-3 rounded-full" style={{ background: d.color }} />
                  <CardTitle className="text-sm">{meta.full}</CardTitle>
                </div>
                <CardDescription className="text-xs">{meta.desc}</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                <div className="flex gap-2 rounded-md bg-emerald-50 p-2 text-emerald-700">
                  <Check className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span><b>优势：</b>{meta.pros}</span>
                </div>
                <div className="flex gap-2 rounded-md bg-amber-50 p-2 text-amber-700">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" /><span><b>注意：</b>{meta.cons}</span>
                </div>
                <div className="flex items-center gap-1.5 pt-1 text-muted-foreground">
                  <Database className="h-3.5 w-3.5" />
                  {d.cross_section
                    ? "CSV/Parquet 单标的 + long 面板横截面"
                    : d.needs_qlib ? "需要 Qlib 行情数据" : "无需 Qlib，CSV/Parquet 即可"}
                </div>
              </CardContent>
            </Card>
          )
        })}
      </div>
    </div>
  )
}
