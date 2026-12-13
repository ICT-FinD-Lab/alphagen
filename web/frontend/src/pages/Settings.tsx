import * as React from "react"
import { Settings2, Cpu, Package, RotateCcw, Github, FileText, Check, X } from "lucide-react"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Separator } from "@/components/ui/separator"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { api, type Catalog } from "@/lib/api"

export default function Settings() {
  const [status, setStatus] = React.useState<any>(null)
  const [catalog, setCatalog] = React.useState<Catalog | null>(null)
  const [maxLen, setMaxLen] = React.useState(15)
  React.useEffect(() => {
    api.systemStatus().then(setStatus).catch(() => {})
    api.catalog().then((c) => { setCatalog(c); setMaxLen(c.global_config.MAX_EXPR_LENGTH.value) }).catch(() => {})
  }, [])

  return (
    <Tabs defaultValue="config">
      <TabsList>
        <TabsTrigger value="config"><Settings2 className="mr-1.5 h-3.5 w-3.5" />全局配置</TabsTrigger>
        <TabsTrigger value="deps"><Package className="mr-1.5 h-3.5 w-3.5" />依赖状态</TabsTrigger>
        <TabsTrigger value="about"><FileText className="mr-1.5 h-3.5 w-3.5" />关于</TabsTrigger>
      </TabsList>

      <TabsContent value="config" className="mt-4">
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">搜索与生成配置</CardTitle>
              <CardDescription>对应 alphagen/config.py（当前为只读展示，实际修改需改源码）</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              {catalog && Object.entries(catalog.global_config).map(([k, v]: any) => (
                <div key={k} className="flex items-center justify-between gap-3 rounded-lg border p-3">
                  <div className="min-w-0">
                    <p className="font-mono text-xs font-semibold">{k}</p>
                    <p className="text-[10px] text-muted-foreground">{v.desc}</p>
                  </div>
                  {Array.isArray(v.value) ? (
                    <Badge variant="outline" className="shrink-0 font-mono text-[10px]">[{v.value.slice(0, 4).join(",")}…]</Badge>
                  ) : (
                    <Input disabled className="h-8 w-24 text-right font-mono text-xs" value={typeof v.value === "number" ? v.value : maxLen} />
                  )}
                </div>
              ))}
              <p className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
                <RotateCcw className="h-3 w-3" /> 修改全局配置后需重启后端训练进程生效
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">默认算子集合</CardTitle>
              <CardDescription>config.OPERATORS · 已启用的算子</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex flex-wrap gap-1.5">
                {catalog?.operators.filter((o) => o.enabled).map((o) => (
                  <Badge key={o.name} variant="secondary" className="font-mono text-[10px]">{o.name}</Badge>
                ))}
              </div>
              <Separator className="my-4" />
              <p className="mb-2 text-xs font-semibold text-muted-foreground">可选但未默认启用</p>
              <div className="flex flex-wrap gap-1.5">
                {catalog?.operators.filter((o) => !o.enabled).map((o) => (
                  <Badge key={o.name} variant="outline" className="font-mono text-[10px] opacity-60">{o.name}</Badge>
                ))}
              </div>
            </CardContent>
          </Card>
        </div>
      </TabsContent>

      <TabsContent value="deps" className="mt-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Python 依赖</CardTitle>
            <CardDescription>后端运行环境检测到的重要依赖</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="grid gap-2 md:grid-cols-2">
              {status?.deps && Object.entries(status.deps).map(([name, info]: any) => (
                <div key={name} className="flex items-center justify-between rounded-lg border p-3">
                  <div className="flex items-center gap-2">
                    {info.installed ? <Check className="h-4 w-4 text-emerald-500" /> : <X className="h-4 w-4 text-red-500" />}
                    <span className="font-mono text-xs">{name}</span>
                  </div>
                  <span className="text-[10px] text-muted-foreground">{info.installed ? info.version : "未安装"}</span>
                </div>
              ))}
            </div>
            <Separator className="my-4" />
            <div className="flex items-center gap-2 rounded-lg bg-muted/40 p-3 text-xs">
              <Cpu className="h-4 w-4" />
              <span>计算设备：</span><Badge variant={status?.gpu_available ? "success" : "secondary"}>{status?.device || "检测中"}</Badge>
              <span className="ml-auto text-muted-foreground">Python {status?.python || "—"}</span>
            </div>
          </CardContent>
        </Card>
      </TabsContent>

      <TabsContent value="about" className="mt-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">AlphaGen Studio</CardTitle>
            <CardDescription>因子挖掘前后端分离看板</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <div className="flex items-center gap-2"><Github className="h-4 w-4" /><span>原项目：</span><a className="text-blue-600 underline" href={catalog?.project.repo} target="_blank" rel="noreferrer">HIT-FinD-Lab/AlphaGen</a></div>
            <div className="flex items-center gap-2"><Github className="h-4 w-4" /><span>本 Fork：</span><a className="text-blue-600 underline" href={catalog?.project.fork} target="_blank" rel="noreferrer">huyonghao/alphagen</a></div>
            <p className="text-muted-foreground">论文：{catalog?.project.paper}</p>
            <Separator />
            <p className="text-xs leading-relaxed text-muted-foreground">
              前端：React + Vite + Tailwind + shadcn/ui（dashboard-01 风格）<br />
              后端：FastAPI，封装全部后端能力为 REST API<br />
              本看板覆盖后端所有可调选项与功能：5 种挖掘方法、28 个算子、6 类字段、时序/横截面评价、因子池、回测、数据管理与来源接入。
            </p>
          </CardContent>
        </Card>
      </TabsContent>
    </Tabs>
  )
}
