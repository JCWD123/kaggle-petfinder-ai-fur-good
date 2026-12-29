import React, { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import Navbar from './components/Navbar'
import ShelterTriagePage from './pages/ShelterTriagePage'
import UpliftStudioPage from './pages/UpliftStudioPage'
import DonateGlowUpPage from './pages/DonateGlowUpPage'
import EconomicsPage from './pages/EconomicsPage'

function parseRoute() {
  const path = window.location.pathname || '/'
  const params = new URLSearchParams(window.location.search)
  return {
    path: ['/studio', '/donate', '/economics'].includes(path) ? path : '/',
    petId: params.get('pet') || '',
    tab: params.get('tab') || '',
  }
}

export default function App() {
  const [route, setRoute] = useState(parseRoute)
  const [health, setHealth] = useState(null)
  const [economics, setEconomics] = useState(null)

  const refreshTelemetry = useCallback(() => {
    api.getHealth().then(setHealth).catch(() => {})
    api.getEconomics().then(setEconomics).catch(() => {})
  }, [])

  useEffect(() => {
    refreshTelemetry()
    const onPop = () => setRoute(parseRoute())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [refreshTelemetry])

  const navigate = useCallback((to) => {
    window.history.pushState({}, '', to)
    setRoute(parseRoute())
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }, [])

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col">
      <Navbar
        currentPath={route.path}
        navigate={navigate}
        health={health}
        economics={economics}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6 sm:py-8">
        {route.path === '/' && <ShelterTriagePage navigate={navigate} health={health} />}
        {route.path === '/studio' && (
          <UpliftStudioPage initialPetId={route.petId} navigate={navigate} />
        )}
        {route.path === '/donate' && (
          <DonateGlowUpPage
            initialPetId={route.petId}
            initialTab={route.tab}
            navigate={navigate}
          />
        )}
        {route.path === '/economics' && (
          <EconomicsPage economics={economics} refreshTelemetry={refreshTelemetry} />
        )}
      </main>

      <footer className="border-t border-hairline bg-surface/70 py-5 mt-8">
        <div className="mx-auto flex max-w-7xl flex-col gap-2 px-4 text-xs text-ink-secondary sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div>
            <strong className="font-serif text-ink">FurFund Studio</strong> · Open-Source ML Fundraising Workbench for
            PetFinder.my Shelters &amp; Rescuers
          </div>
          <div className="font-mono">
            Single-Process FastAPI + CPU ONNX/LightGBM + SQLite WAL · $0 GPU Overhead
          </div>
        </div>
      </footer>
    </div>
  )
}
