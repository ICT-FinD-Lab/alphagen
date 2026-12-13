import * as React from "react"
import { Database, FileSpreadsheet, Eye, Sparkles, RefreshCw } from "lucide-react"
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select"
import { Table, TableHeader, TableBody, TableRow, TableHead, TableCell } from "@/components/ui/table"
import { api } from "@/lib/api"

export default function Data() {
  const [items, setItems] = React.useState<any[]>([])
  const [preview, setPreview] = React.useState<any>(null)
  const [previewName, setPreviewName] = React.useState("")
  const [gen, setGen] = React.useState({ filename: "my_data", n_days: 1200, fmt: "csv", seed: 42, start: "2018-01-01" })
  const [busy, setBusy] = React.useState(false)
  const fileRef = React.useRef<HTMLInputElement>(null)

  const load = React.useCallback(() => api.dataList().then((d) => setItems(d.items || [])).catch(() => {}), [])
  React.useEffect(() => { load() }, [load])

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
              <div><Label className="text-xs">文件名</Label><Input className="h-8 text-xs" value={gen.filename} onChange={(e) => setGen({ ...gen, filename: e.target.value })} /></div>
              <div><Label className="text-xs">天数</Label><Input type="number" className="h-8 text-xs" value={gen.n_days} onChange={(e) => setGen({ ...gen, n_days: parseInt(e.target.value) || 1200 })} /></div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <Label className="text-xs">格式</Label>
                <Select value={gen.fmt} onValueChange={(v) => setGen({ ...gen, fmt: v })}>
                  <SelectTrigger className="h-8 text-xs"><SelectValue /></SelectTrigger>
                  <SelectContent><SelectItem value="csv" className="text-xs">CSV</SelectItem><SelectItem value="parquet" className="text-xs">Parquet</SelectItem></SelectContent>
                </Select>
              </div>
              <div><Label className="text-xs">随机种子</Label><Input type="number" className="h-8 text-xs" value={gen.seed} onChange={(e) => setGen({ ...gen, seed: parseInt(e.target.value) || 42 })} /></div>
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
