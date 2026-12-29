import React, { useState } from 'react'
import { HeartHandshake, Sparkles, Activity, LayoutList, Menu, X, Cpu } from 'lucide-react'

const NAV_ITEMS = [
  { path: '/', label: 'Shelter Triage', icon: LayoutList },
  { path: '/studio', label: 'Uplift & Photo Studio', icon: Sparkles },
  { path: '/donate', label: 'Donor Micro-Sponsor', icon: HeartHandshake },
  { path: '/economics', label: 'ML Rigor & Economics', icon: Activity },
]

export default function Navbar({ currentPath, navigate, health, economics }) {
  const [mobileOpen, setMobileOpen] = useState(false)

  const latency = economics?.latency_ms?.pet_score_p50
  const latencyLabel = latency != null ? `${Number(latency).toFixed(1)}ms` : 'CPU Ready'
  const isLiveMl = health?.mode === 'live_ml'

  const handleNav = (path) => {
    setMobileOpen(false)
    navigate(path)
  }

  return (
    <header className="sticky top-0 z-40 border-b border-hairline bg-canvas/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
        {/* Brand Mark */}
        <button
          type="button"
          onClick={() => handleNav('/')}
          className="flex items-center gap-3 text-left group"
        >
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-terracotta text-white shadow-sm transition-transform group-hover:scale-105">
            <svg viewBox="0 0 32 32" className="h-6 w-6 fill-current" aria-hidden="true">
              <circle cx="9.5" cy="11.5" r="2.7" />
              <circle cx="16" cy="8.5" r="2.7" />
              <circle cx="22.5" cy="11.5" r="2.7" />
              <path d="M9.5 20.5c0-4.6 13-4.6 13 0 1 4.8-2.8 7-6.5 5.4-3.7 1.6-7.5-.6-6.5-5.4z" />
            </svg>
          </div>
          <div>
            <div className="font-serif text-lg font-bold leading-tight text-ink">
              FurFund Studio
            </div>
            <div className="text-[11px] font-medium text-ink-secondary">
              for PetFinder.my Shelters &amp; Rescuers
            </div>
          </div>
        </button>

        {/* Desktop Nav */}
        <nav className="hidden lg:flex items-center gap-1" aria-label="Main navigation">
          {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
            const active = currentPath === path
            return (
              <button
                key={path}
                type="button"
                onClick={() => handleNav(path)}
                className={`flex items-center gap-1.5 whitespace-nowrap rounded-xl px-3 py-2 text-xs xl:text-sm font-semibold transition-colors ${
                  active
                    ? 'bg-ink text-white'
                    : 'text-ink-secondary hover:bg-subtle hover:text-ink'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{label}</span>
              </button>
            )
          })}
        </nav>

        {/* Compact Live Telemetry Pill + Mobile Trigger */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => handleNav('/economics')}
            className="hidden sm:inline-flex items-center gap-2 whitespace-nowrap rounded-full border border-hairline bg-surface px-3 py-1.5 text-xs font-mono text-ink transition-colors hover:border-terracotta/50"
            title="Live server telemetry — click for full ML & VPS unit economics"
          >
            <Cpu className="h-3.5 w-3.5 text-forest" />
            <span className="tabular-nums">CPU {latencyLabel} · $0 GPU</span>
            <span
              className={`rounded-full px-1.5 py-0.5 text-[10px] font-sans font-bold uppercase tracking-wide ${
                isLiveMl
                  ? 'bg-forest/15 text-forest'
                  : 'bg-watch/15 text-watch'
              }`}
            >
              {isLiveMl ? 'Live ML' : 'Demo Fallback'}
            </span>
          </button>

          <button
            type="button"
            onClick={() => setMobileOpen((v) => !v)}
            className="inline-flex lg:hidden items-center justify-center rounded-xl border border-hairline bg-surface p-2 text-ink hover:bg-subtle"
            aria-label="Toggle menu"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="border-t border-hairline bg-surface px-4 py-3 lg:hidden">
          <div className="flex flex-col gap-1.5">
            {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
              const active = currentPath === path
              return (
                <button
                  key={path}
                  type="button"
                  onClick={() => handleNav(path)}
                  className={`flex items-center gap-2.5 rounded-xl px-3.5 py-2.5 text-sm font-semibold ${
                    active ? 'bg-ink text-white' : 'text-ink hover:bg-subtle'
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  <span>{label}</span>
                </button>
              )
            })}
            <div className="mt-2 flex items-center justify-between rounded-xl bg-subtle px-3 py-2 text-xs font-mono text-ink-secondary">
              <span>CPU {latencyLabel} · $0 GPU</span>
              <span className={isLiveMl ? 'text-forest font-bold' : 'text-watch font-bold'}>
                {isLiveMl ? 'LIVE ML' : 'DEMO FALLBACK'}
              </span>
            </div>
          </div>
        </div>
      )}
    </header>
  )
}
