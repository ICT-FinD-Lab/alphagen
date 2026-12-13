import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom"
import { AppShell } from "@/components/layout/AppShell"
import Overview from "@/pages/Overview"
import Mining from "@/pages/Mining"
import Expression from "@/pages/Expression"
import Pool from "@/pages/Pool"
import Data from "@/pages/Data"
import Backtest from "@/pages/Backtest"
import Compare from "@/pages/Compare"
import Settings from "@/pages/Settings"

export default function App() {
  return (
    <BrowserRouter>
      <AppShell>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/mining" element={<Mining />} />
          <Route path="/expression" element={<Expression />} />
          <Route path="/pool" element={<Pool />} />
          <Route path="/data" element={<Data />} />
          <Route path="/backtest" element={<Backtest />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </BrowserRouter>
  )
}
