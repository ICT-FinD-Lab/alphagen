import * as React from "react"
import { Database, FileSpreadsheet, Eye, Sparkles, RefreshCw } from "lucide-react"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select"
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table"
import { api, type Catalog, type ParamDef } from "@/lib/api"

export default function Data() {
  const [items, setItems] = React.useState<any[]>([])
  const [preview, setPreview] = React.useState<any>(null)
  const [previewName, setPreviewName] = React.useState("")
  const [catalog, setCatalog] = React.useState<Catalog | null>(null)
  const [gen, setGen] = React.useState<Record<string, any>>({})
  const [busy, setBusy] = React.useState(false)
  const fileRef = React.useRef<HTMLInputElement>(null)

  const load = React.useCallback(() => api.dataList().then((d) => setItems(d.items || [])).catch(() => {}), [])
  React.useEffect(() => {
    load()
    api.catalog().then((c) => {
      setCatalog(c)
      const p: Record<string, any> = {}
      ;(c.data_gen_params || []).forEach((x: ParamDef) => { p[x.key] = x.default })
      setGen(p)
    }).catch(() => {})
  }, [load])

  async function upload(file: File) {
    setBusy(true)
    try { await api.uploadData(file); load() } finally { setBusy(false) }
  }

  async function generate() {
    setBusy(true)
    try { await api.generateData(gen); load() } finally { setBusy(false) }
  }

  async function showPreview(name: string) {
    setPreviewName(name)
    const d = await api.dataPreview(name, 40)
    setPreview(d)
  }

  return (
    <div className="grid gap-4 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-5">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">数据文件</CardTitle>
            <CardDescription>支持 CSV / Parquet / Feather</CardDescription>
          </CardHeader>
          <CardContent>
            <div className="space-y-2">
              {items.map((it) => (
                <div key={it.path} className="flex items-center gap-2 rounded-lg border p-3">
                  <div className="flex h-9 w-9 items-center justify-center rounded-md bg-muted"><FileSpreadsheet className="h-4 w-4 text-muted-foreground" /></div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate font-mono text-xs font-medium">{it.name}</p>
                    <p className="text-[10px] text-muted-foreground">{it.size_kb} KB · {it.source}</p>
                  </div>
                  <Button variant="ghost" size="icon" onClick={() => showPreview(it.name)} title="预览"><Eye className="h-4 w-4" /></Button>
                </div>
              ))}
              {items.length === 0 && <p className="py-6 text-center text-sm text-muted-foreground">暂无数据文件</p>}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">上传数据</CardTitle>
            <CardDescription>需含 date/open/high/low/close/volume 列</CardDescription>
          </CardHeader>
          <CardContent>
            <input ref={fileRef} type="file" accept=".csv,.parquet,.pq,.feather,.ft,.gz" className="hidden" onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            <button
              onClick={() => fileRef.current?.click()}
              className="flex w-full flex-col items-center gap-2 rounded-lg border-2 border-dashed p-8 text-center transition-colors hover:border-primary/50 hover:bg-muted/30"
            >
              {busy ? <RefreshCw className="h-6 w-6 animate-spin text-muted-foreground" /> : <Database className="h-6 w-6 text-muted-foreground" />}
              <p className="text-sm font-medium">{busy ? "处理中…" : "点击选择文件"}</p>
              <p className="text-xs text-muted-foreground">CSV / Parquet / Feather · 列名大小写自动归一</p>
            </button>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base flex items-center gap-2"><Sparkles className="h-4 w-4" /> 生成示例数据</CardTitle>
            <CardDescription>用几何布朗运动生成 OHLCV</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid grid-cols-2 gap-2">
              {(catalog?.data_gen_params || []).map((p) => (
                <div key={p.key} className={["drift", "volatility", "volume_mu", "volume_sigma", "start_price", "open_noise", "hl_noise"].includes(p.key) ? "col-span-2" : ""}>
                  <Label className="text-xs">{p.label}</Label>
                  {p.type === "select" ? (
                    <Select value={String(gen[p.key] ?? p.default)} onValueChange={(v) => setGen({ ...gen, [p.key]: v })}>
                      <SelectTrigger className="mt-1 h-8 text-xs"><SelectValue /></SelectTrigger>
                      <SelectContent>{p.options?.map((o) => <SelectItem key={o} value={o} className="text-xs">{o}</SelectItem>)}</SelectContent>
                    </Select>
                  ) : (
                    <Input
                      type={p.type === "int" || p.type === "float" ? "number" : "text"}
                      className="mt-1 h-8 text-xs"
                      value={gen[p.key] ?? p.default}
                      min={p.min} max={p.max} step={p.step}
                      onChange={(e) => setGen({ ...gen, [p.key]: p.type === "int" ? parseInt(e.target.value) || 0 : p.type === "float" ? parseFloat(e.target.value) || 0 : e.target.value })}
                    />
                  )}
                </div>
              ))}
            </div>
            <Button className="w-full" size="sm" onClick={generate} disabled={busy}>
              {busy ? "生成中…" : "生成并保存"}
            </Button>
          </CardContent>
        </Card>
      </div>

      <div className="lg:col-span-7">
        <Card className="h-full">
          <CardHeader className="flex flex-row items-center justify-between">
            <div>
              <CardTitle className="text-base">数据预览</CardTitle>
              <CardDescription>{preview ? `${previewName} · 共 ${preview.total_rows} 行` : "选择文件查看前几行"}</CardDescription>
            </div>
            {preview && <Button variant="ghost" size="icon" onClick={() => showPreview(previewName)}><RefreshCw className="h-4 w-4" /></Button>}
          </CardHeader>
          <CardContent>
            {preview ? (
              <div className="overflow-auto rounded-lg border">
                <Table>
                  <TableHeader><TableRow>{preview.columns.map((c: string) => <TableHead key={c} className="whitespace-nowrap">{c}</TableHead>)}</TableRow></TableHeader>
                  <TableBody>
                    {preview.rows.map((r: any, i: number) => (
                      <TableRow key={i}>
                        {preview.columns.map((c: string) => <TableCell key={c} className="whitespace-nowrap font-mono text-[11px]">{typeof r[c] === "number" ? r[c].toFixed(3) : r[c]}</TableCell>)}
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center py-24 text-center">
                <Database className="h-10 w-10 text-muted-foreground" />
                <p className="mt-3 text-sm font-medium">点击上方数据文件的预览按钮</p>
                <p className="mt-1 text-xs text-muted-foreground">表格将在此显示</p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
