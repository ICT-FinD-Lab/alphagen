import * as React from "react"
import { Settings2, Cpu, Package, RotateCcw, ExternalLink, FileText, Check, X, Save, Loader2 } from "lucide-react"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Input } from "@/components/ui/input"
import { Separator } from "@/components/ui/separator"
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { api, type Catalog, type GlobalConfigItem } from "@/lib/api"

export default function Settings() {
  const [status, setStatus] = React.useState<any>(null)
  const [catalog, setCatalog] = React.useState<Catalog | null>(null)
  const [schema, setSchema] = React.useState<Record<string, GlobalConfigItem>>({})
  const [draft, setDraft] = React.useState<Record<string, any>>({})
  const [listText, setListText] = React.useState<Record<string, string>>({})
  const [saving, setSaving] = React.useState(false)
  const [toast, setToast] = React.useState<string>("")

  const load = React.useCallback(() => {
    api.systemStatus().then(setStatus).catch(() => {})
    api.catalog().then(setCatalog).catch(() => {})
    api.getConfig().then((d) => {
      setSchema(d.schema || {})
      setDraft(d.config || {})
      const texts: Record<string, string> = {}
      Object.entries(d.config || {}).forEach(([k, v]: any) => {
        if (Array.isArray(v)) texts[k] = v.join(", ")
      })
      setListText(texts)
    }).catch(() => {})
  }, [])

  React.useEffect(() => { load() }, [load])

  function flash(msg: string) {
    setToast(msg)
    setTimeout(() => setToast(""), 2200)
  }

  async function save() {
    setSaving(true)
    try {
      // 把列表文本解析回数组
      const payload: Record<string, any> = { ...draft }
      Object.entries(schema).forEach(([k, item]) => {
        if (["int_list", "float_list", "str_list"].includes(item.type)) {
          const parts = (listText[k] || "").split(",").map((s) => s.trim()).filter(Boolean)
          if (item.type === "int_list") payload[k] = parts.map(Number).filter((n) => !isNaN(n))
          else if (item.type === "float_list") payload[k] = parts.map(Number).filter((n) => !isNaN(n))
          else payload[k] = parts
        } else if (item.type === "int") {
          payload[k] = Number(draft[k])
        } else if (item.type === "float") {
          payload[k] = Number(draft[k])
        }
      })
      await api.setConfig(payload)
      flash("已保存，训练时将自动生效")
      load()
    } catch (e: any) {
      flash("保存失败：" + e.message)
    } finally {
      setSaving(false)
    }
  }

  async function reset() {
    setSaving(true)
    try {
      await api.resetConfig()
      flash("已恢复默认配置")
      load()
    } catch (e: any) {
      flash("重置失败：" + e.message)
    } finally {
      setSaving(false)
    }
  }

  return (
    <Tabs defaultValue="config">
      <TabsList>
        <TabsTrigger value="config"><Settings2 className="mr-1.5 h-3.5 w-3.5" />全局配置</TabsTrigger>
        <TabsTrigger value="deps"><Package className="mr-1.5 h-3.5 w-3.5" />依赖状态</TabsTrigger>
        <TabsTrigger value="about"><FileText className="mr-1.5 h-3.5 w-3.5" />关于</TabsTrigger>
      </TabsList>

      <TabsContent value="config" className="mt-4">
        {toast && (
          <div className="mb-4 flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-700">
            <Check className="h-4 w-4" />{toast}
          </div>
        )}
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="text-base">搜索与生成配置（可编辑）</CardTitle>
              <CardDescription>对应 alphagen/config.py · 保存后训练自动生效，无需改源码</CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              {Object.entries(schema).map(([k, item]) => (
                <div key={k} className="space-y-1 rounded-lg border p-3">
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-mono text-xs font-semibold">{k}</p>
                    <Badge variant="outline" className="shrink-0 text-[9px]">{item.type}</Badge>
                  </div>
                  <p className="text-[10px] text-muted-foreground">{item.desc}</p>
                  {["int_list", "float_list", "str_list"].includes(item.type) ? (
                    <Input
                      className="h-8 font-mono text-xs"
                      value={listText[k] ?? ""}
                      onChange={(e) => setListText({ ...listText, [k]: e.target.value })}
                      placeholder="逗号分隔"
                    />
                  ) : (
                    <Input
                      type={item.type === "int" || item.type === "float" ? "number" : "text"}
                      className="h-8 font-mono text-xs"
                      value={draft[k] ?? ""}
                      min={item.min} max={item.max} step={item.step}
                      onChange={(e) => setDraft({ ...draft, [k]: item.type === "int" ? parseInt(e.target.value) : item.type === "float" ? parseFloat(e.target.value) : e.target.value })}
                    />
                  )}
                </div>
              ))}
              <div className="flex gap-2 pt-1">
                <Button className="flex-1" size="sm" onClick={save} disabled={saving}>
                  {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Save className="h-4 w-4" />} 保存配置
                </Button>
                <Button variant="outline" size="sm" onClick={reset} disabled={saving}>
                  <RotateCcw className="h-4 w-4" /> 恢复默认
                </Button>
              </div>
              <p className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
                <RotateCcw className="h-3 w-3" /> 修改算子集合/时间窗会改变动作空间，需重新训练生效
              </p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-base">默认算子集合</CardTitle>
              <CardDescription>config.OPERATORS · 已启用的算子（随上方配置更新）</CardDescription>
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
            <div className="flex items-center gap-2"><ExternalLink className="h-4 w-4" /><span>原项目：</span><a className="text-blue-600 underline" href={catalog?.project.repo} target="_blank" rel="noreferrer">HIT-FinD-Lab/AlphaGen</a></div>
            <div className="flex items-center gap-2"><ExternalLink className="h-4 w-4" /><span>本 Fork：</span><a className="text-blue-600 underline" href={catalog?.project.fork} target="_blank" rel="noreferrer">huyonghao/alphagen</a></div>
            <p className="text-muted-foreground">论文：{catalog?.project.paper}</p>
            <Separator />
            <p className="text-xs leading-relaxed text-muted-foreground">
              前端：React + Vite + Tailwind + shadcn/ui（dashboard-01 风格）<br />
              后端：FastAPI，封装全部后端能力为 REST API<br />
              本看板覆盖后端所有可调选项与功能：3 种挖掘方法（RL / 官方 gplearn GP / LLM）+ 2 类基线（Alpha158+LightGBM / Naive 买入持有）、全部算子/字段、全局配置、PPO 超参、单标的/横截面双口径评价、因子池、回测、数据管理与生成参数。所有参数与变量均可在前端设置并真实生效。挖掘方法产出新因子表达式；基线用于对照，不挖新因子。
            </p>
          </CardContent>
        </Card>
      </TabsContent>
    </Tabs>
  )
}
