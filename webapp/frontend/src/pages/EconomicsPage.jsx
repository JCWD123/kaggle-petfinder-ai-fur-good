import React, { useEffect, useState } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  HardDrive,
  Info,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react'
import { api } from '../api'

function GateBadge({ label, value }) {
  if (value === true) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-forest/30 bg-forest/10 px-3 py-1 text-xs font-bold text-forest">
        <CheckCircle2 className="h-3.5 w-3.5" />
        {label}: PASS
      </span>
    )
  }
  if (value === false) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full border border-urgent/35 bg-urgent/10 px-3 py-1 text-xs font-bold text-urgent">
        <XCircle className="h-3.5 w-3.5" />
        {label}: FAIL
      </span>
    )
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full border border-watch/35 bg-watch/10 px-3 py-1 text-xs font-bold text-watch">
      <ShieldAlert className="h-3.5 w-3.5" />
      {label}: UNKNOWN
    </span>
  )
}

function MetricCell({ label, value, exact, sub }) {
  return (
    <div className="rounded-xl border border-hairline bg-canvas p-3.5">
      <div className="text-[11px] font-semibold uppercase tracking-wide text-ink-secondary">{label}</div>
      <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
        {value !== null && value !== undefined ? value : 'Unavailable'}
      </div>
      {exact && <div className="mt-0.5 font-mono text-[10px] text-ink-secondary">Exact logged: {exact}</div>}
      {sub && <div className="mt-0.5 text-[11px] text-ink-secondary">{sub}</div>}
    </div>
  )
}

export default function EconomicsPage({ economics: initialEcon, refreshTelemetry }) {
  const [econ, setEcon] = useState(initialEcon)

  // Transparent interactive unit-economics assumptions (ZERO hardcoded ROI claims — P0-7)
  const [monthlyListings, setMonthlyListings] = useState(5000)
  const [vpsUsd, setVpsUsd] = useState(6.0)
  const [fxMyrPerUsd, setFxMyrPerUsd] = useState(4.45)
  const [paymentFeePct, setPaymentFeePct] = useState(2.5)
  const [avgDonationRm, setAvgDonationRm] = useState(25)
  const [assumedDonors, setAssumedDonors] = useState(40)

  useEffect(() => {
    api.getEconomics().then((d) => {
      setEcon(d)
      const def = d?.hosting_economics?.default_assumptions
      if (def) {
        setMonthlyListings(def.monthly_listings ?? 5000)
        setVpsUsd(def.vps_monthly_usd ?? 6.0)
        setFxMyrPerUsd(def.myr_per_usd ?? 4.45)
        setPaymentFeePct(def.payment_fee_pct ?? 2.5)
        setAvgDonationRm(def.avg_donation_rm ?? 25)
        setAssumedDonors(def.assumed_monthly_donors ?? 40)
      }
    }).catch(() => {})
  }, [])

  if (!econ) {
    return <div className="editorial-card h-64 animate-pulse p-6" />
  }

  const host = econ.hosting_economics || {}
  const lat = econ.latency_ms || {}
  const audit = econ.cv_audit || {}
  const isLive = econ.mode === 'live_ml'

  // Fail-closed recomputation: never show All Gates PASS if any individual gate is false or missing
  const indGates = [
    audit.rescuer_zero_leakage,
    audit.swapguard_passed,
    audit.counterfactual_guard_passed,
    audit.pawpularity_swapguard_passed,
  ]
  const computedAllGatesPass =
    indGates.some((g) => g === false) || audit.all_gates_pass === false
      ? false
      : indGates.every((g) => g === true) && audit.all_gates_pass === true
      ? true
      : null

  // Live derived unit-economics math (every figure transparently computed from user assumptions)
  const hostingRm = vpsUsd * fxMyrPerUsd
  const netDonationRm = avgDonationRm * (1 - paymentFeePct / 100)
  const breakevenPledges = Math.ceil(hostingRm / Math.max(0.01, netDonationRm))
  const costPer1kUsd = (vpsUsd / Math.max(1, monthlyListings)) * 1000
  const grossDonationsRm = assumedDonors * avgDonationRm
  const netDonationsRm = assumedDonors * netDonationRm
  const netSurplusRm = netDonationsRm - hostingRm
  const llmCompareUsd = (monthlyListings / 1000) * 36

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="editorial-card p-6 sm:p-8">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div className="max-w-2xl space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full bg-subtle px-3 py-1 text-xs font-semibold text-forest">
              <Activity className="h-3.5 w-3.5" />
              <span>Measured Live Telemetry &amp; Transparent Unit Economics</span>
            </div>
            <h1 className="font-serif text-3xl font-bold text-ink">
              CPU-first shelter ML on a $6/mo VPS—with zero GPU or per-call API fees.
            </h1>
            <p className="text-sm leading-relaxed text-ink-secondary">
              Below we strictly separate <strong>Measured Live Server Telemetry</strong> from{' '}
              <strong>Editable Unit-Economics Assumptions</strong> so judges can verify every number independently.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              api.getEconomics().then(setEcon).catch(() => {})
              if (refreshTelemetry) refreshTelemetry()
            }}
            className="btn-secondary shrink-0 text-xs"
          >
            Refresh Live Telemetry
          </button>
        </div>
      </section>

      {econ.live_ml_failure_reason && !isLive && (
        <div className="rounded-xl border border-watch/40 bg-watch/10 p-4 text-xs text-ink flex items-start gap-2.5">
          <AlertTriangle className="h-4 w-4 text-watch shrink-0 mt-0.5" />
          <div>
            <strong className="text-watch">Fail-Closed Verification Notice:</strong> Running in{' '}
            <span className="font-mono font-bold">demo_fallback</span> ({econ.live_ml_failure_reason}). Production
            readiness (`FURFUND_REQUIRE_LIVE_ML=true`) returns HTTP 503 until all 7 artifacts, SHA256 digests, and
            independent gates verify PASS.
          </div>
        </div>
      )}

      {/* SECTION 1: STRICTLY MEASURED LIVE TELEMETRY */}
      <section className="space-y-2">
        <h2 className="text-xs font-bold uppercase tracking-wider text-ink-secondary px-1">
          Section 1 · Measured Live Process Telemetry (Zero Hardcoded Latencies)
        </h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="editorial-card p-5 space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-ink-secondary">
              <span>Measured Tabular Latency</span>
              <Clock className="h-4 w-4 text-terracotta" />
            </div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">
              {lat.pet_score_p50 != null ? `${lat.pet_score_p50.toFixed(2)} ms` : 'Awaiting sample'}
            </div>
            <div className="font-mono text-xs text-ink-secondary tabular-nums">
              p95: {lat.pet_score_p95 != null ? `${lat.pet_score_p95.toFixed(2)} ms` : '—'} ({lat.pet_samples || 0} calls)
            </div>
          </div>

          <div className="editorial-card p-5 space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-ink-secondary">
              <span>Measured Photo Clinic Latency</span>
              <Clock className="h-4 w-4 text-forest" />
            </div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">
              {lat.photo_score_p50 != null ? `${lat.photo_score_p50.toFixed(1)} ms` : 'Awaiting sample'}
            </div>
            <div className="font-mono text-xs text-ink-secondary tabular-nums">
              p95: {lat.photo_score_p95 != null ? `${lat.photo_score_p95.toFixed(1)} ms` : '—'} ({lat.photo_samples || 0} calls)
            </div>
          </div>

          <div className="editorial-card p-5 space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-ink-secondary">
              <span>Resident RAM &amp; Bundle</span>
              <Cpu className="h-4 w-4 text-forest" />
            </div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">
              {econ.rss_memory_mb?.toFixed(1)} MB
            </div>
            <div className="text-xs text-ink-secondary">
              Release bundle: <span className="font-mono font-semibold">{econ.bundle_mb?.toFixed(2)} MB</span> ·{' '}
              <span className={isLive ? 'text-forest font-bold' : 'text-watch font-bold'}>
                {isLive ? 'LIVE ML' : 'DEMO FALLBACK'}
              </span>
            </div>
          </div>

          <div className="editorial-card p-5 space-y-1">
            <div className="flex items-center justify-between text-xs font-semibold text-ink-secondary">
              <span>Catalog &amp; Per-Call Cost</span>
              <Database className="h-4 w-4 text-forest" />
            </div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">$0.00 / req</div>
            <div className="text-xs text-ink-secondary">
              {econ.catalog_count?.toLocaleString()} pets · SQLite WAL {econ.sqlite_wal ? 'Active' : 'Off'}
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 2: INTERACTIVE UNIT-ECONOMICS ASSUMPTIONS CALCULATOR (P0-7) */}
      <section className="editorial-card p-6 space-y-5">
        <div className="flex flex-col gap-2 md:flex-row md:items-center md:justify-between">
          <div>
            <h2 className="font-serif text-xl font-bold text-ink">
              Section 2 · Interactive Unit-Economics Calculator (Editable Assumptions)
            </h2>
            <p className="text-xs text-ink-secondary">
              {host.vps_tier}. Adjust every assumption below to inspect break-even pledges and net shelter surplus.
            </p>
          </div>
          <div className="rounded-xl bg-forest/10 border border-forest/25 px-4 py-2 text-right">
            <div className="text-[11px] font-semibold text-forest">Derived Break-Even Volume</div>
            <div className="font-mono text-sm font-bold text-forest tabular-nums">
              {breakevenPledges} pledge{breakevenPledges === 1 ? '' : 's'}/mo @ RM {netDonationRm.toFixed(2)} net covers RM{' '}
              {hostingRm.toFixed(2)}/mo
            </div>
          </div>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 rounded-2xl border border-hairline bg-canvas p-4">
          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">Monthly Listings Scored</span>
              <span className="font-mono font-bold">{monthlyListings.toLocaleString()}</span>
            </div>
            <input
              type="range"
              min="500"
              max="50000"
              step="500"
              value={monthlyListings}
              onChange={(e) => setMonthlyListings(Number(e.target.value))}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">VPS Hosting Tier (USD/mo)</span>
              <span className="font-mono font-bold">${vpsUsd.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="4"
              max="24"
              step="1"
              value={vpsUsd}
              onChange={(e) => setVpsUsd(Number(e.target.value))}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">FX Rate (MYR / USD)</span>
              <span className="font-mono font-bold">{fxMyrPerUsd.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="4.0"
              max="5.0"
              step="0.05"
              value={fxMyrPerUsd}
              onChange={(e) => setFxMyrPerUsd(Number(e.target.value))}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">Payment Fee (%)</span>
              <span className="font-mono font-bold">{paymentFeePct.toFixed(1)}%</span>
            </div>
            <input
              type="range"
              min="0"
              max="5"
              step="0.5"
              value={paymentFeePct}
              onChange={(e) => setPaymentFeePct(Number(e.target.value))}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">Average Gross Gift (RM)</span>
              <span className="font-mono font-bold">RM {avgDonationRm}</span>
            </div>
            <input
              type="range"
              min="10"
              max="150"
              step="5"
              value={avgDonationRm}
              onChange={(e) => setAvgDonationRm(Number(e.target.value))}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-ink-secondary">Assumed Monthly Donors</span>
              <span className="font-mono font-bold">{assumedDonors}</span>
            </div>
            <input
              type="range"
              min="1"
              max="300"
              step="1"
              value={assumedDonors}
              onChange={(e) => setAssumedDonors(Number(e.target.value))}
              className="w-full"
            />
          </label>
        </div>

        <div className="grid gap-4 md:grid-cols-4">
          <div className="rounded-2xl border-2 border-forest bg-forest/6 p-4 space-y-1">
            <div className="text-xs font-bold uppercase text-forest">Fixed Monthly Hosting</div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">
              ${vpsUsd.toFixed(2)} <span className="text-xs font-normal text-ink-secondary">(RM {hostingRm.toFixed(2)})</span>
            </div>
            <div className="text-xs text-ink-secondary">
              Cost / 1,000 listings: <strong className="font-mono">${costPer1kUsd.toFixed(2)}</strong>
            </div>
          </div>

          <div className="rounded-2xl border border-hairline bg-canvas p-4 space-y-1">
            <div className="text-xs font-bold uppercase text-ink-secondary">Net Gift After Fees</div>
            <div className="font-mono text-2xl font-bold text-ink tabular-nums">RM {netDonationRm.toFixed(2)}</div>
            <div className="text-xs text-ink-secondary">
              RM {avgDonationRm} gross less {paymentFeePct.toFixed(1)}% processor fee
            </div>
          </div>

          <div className="rounded-2xl border border-hairline bg-canvas p-4 space-y-1">
            <div className="text-xs font-bold uppercase text-ink-secondary">Assumed Net Surplus</div>
            <div
              className={`font-mono text-2xl font-bold tabular-nums ${
                netSurplusRm >= 0 ? 'text-forest' : 'text-urgent'
              }`}
            >
              RM {netSurplusRm.toFixed(0)}/mo
            </div>
            <div className="text-xs text-ink-secondary">
              From {assumedDonors} gifts (RM {grossDonationsRm.toFixed(0)} gross) minus hosting
            </div>
          </div>

          <div className="rounded-2xl border border-hairline bg-canvas p-4 space-y-1">
            <div className="text-xs font-bold uppercase text-ink-secondary">Reference LLM API Cost</div>
            <div className="font-mono text-2xl font-bold text-urgent tabular-nums">${llmCompareUsd.toFixed(0)}/mo</div>
            <div className="text-xs text-ink-secondary">
              Illustrative ~$0.036/listing vision+rewrite API benchmark vs $0/req local CPU
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 3: FROZEN RESCUERID 5-FOLD CV & EXPLICIT TRI-STATE GATES (P0-3 & P1-6) */}
      <section className="editorial-card p-5 sm:p-6 space-y-5 min-w-0 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 min-w-0">
          <div className="min-w-0 max-w-full">
            <h2 className="font-serif text-xl font-bold text-ink">
              Section 3 · Frozen RescuerID 5-Fold CV &amp; Independent Gate Audit
            </h2>
            <p className="text-xs text-ink-secondary break-words">
              {audit.fold_scheme} · Rescuer Folds SHA256{' '}
              <span className="font-mono break-all">{audit.frozen_folds_sha256 || 'unverified'}</span>
            </p>
          </div>
          <div className="flex flex-wrap gap-2 min-w-0">
            <GateBadge label="Zero Rescuer Leakage" value={audit.rescuer_zero_leakage} />
            <GateBadge label="SwapGuard" value={audit.swapguard_passed} />
            <GateBadge label="CounterfactualGuard" value={audit.counterfactual_guard_passed} />
            <GateBadge label="Vision SwapGuard" value={audit.pawpularity_swapguard_passed} />
            <GateBadge label="All Gates" value={computedAllGatesPass} />
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCell
            label="Long-Stay ROC-AUC"
            value={audit.roc_auc != null ? Number(audit.roc_auc).toFixed(4) : null}
            exact={audit.roc_auc != null ? Number(audit.roc_auc).toFixed(5) : null}
            sub={
              audit.immutable_roc_auc != null
                ? `Immutable-only: ${Number(audit.immutable_roc_auc).toFixed(5)}`
                : 'AdoptionSpeed == 4 OOF'
            }
          />
          <MetricCell
            label="Modifiable Lift (+95% CI)"
            value={audit.modifiable_lift_roc_auc != null ? `+${Number(audit.modifiable_lift_roc_auc).toFixed(4)}` : null}
            exact={audit.modifiable_lift_roc_auc != null ? `+${Number(audit.modifiable_lift_roc_auc).toFixed(5)}` : null}
            sub={
              Array.isArray(audit.modifiable_lift_roc_ci95) && audit.modifiable_lift_roc_ci95.length === 2
                ? `95% CI [+${Number(audit.modifiable_lift_roc_ci95[0]).toFixed(5)}, +${Number(audit.modifiable_lift_roc_ci95[1]).toFixed(5)}]`
                : 'CounterfactualGuard paired bootstrap'
            }
          />
          <MetricCell
            label="PR-AUC / QWK"
            value={
              audit.pr_auc != null
                ? `${Number(audit.pr_auc).toFixed(4)} / ${Number(audit.qwk || 0).toFixed(4)}`
                : null
            }
            exact={
              audit.pr_auc != null
                ? `${Number(audit.pr_auc).toFixed(5)} / ${Number(audit.qwk || 0).toFixed(5)}`
                : null
            }
            sub={
              audit.live_surrogate_roc_auc != null
                ? `Live surrogate ROC: ${Number(audit.live_surrogate_roc_auc).toFixed(5)}`
                : 'High-risk recall & ordinal speed'
            }
          />
          <MetricCell
            label="Calibration Brier / ECE"
            value={
              audit.brier != null
                ? `${Number(audit.brier).toFixed(4)} / ${Number(audit.ece || 0).toFixed(4)}`
                : null
            }
            exact={
              audit.brier != null
                ? `${Number(audit.brier).toFixed(5)} / ${Number(audit.ece || 0).toFixed(5)}`
                : null
            }
            sub="Fold-validated Platt JSON calibrator"
          />
          <MetricCell
            label="Pawpularity RMSE / r"
            value={
              (audit.pawpularity_onnx_rmse ?? audit.pawpularity_rmse) != null
                ? `${Number(audit.pawpularity_onnx_rmse ?? audit.pawpularity_rmse).toFixed(2)} / ${Number(audit.pawpularity_pearson_r || 0).toFixed(3)}`
                : null
            }
            exact={
              (audit.pawpularity_onnx_rmse ?? audit.pawpularity_rmse) != null
                ? `RMSE ${Number(audit.pawpularity_onnx_rmse ?? audit.pawpularity_rmse).toFixed(5)} · r ${Number(audit.pawpularity_pearson_r || 0).toFixed(5)}`
                : null
            }
            sub={audit.vision_eval_label}
          />
          <MetricCell
            label="12-Diag Mean AUC"
            value={audit.diag_mean_auc != null ? Number(audit.diag_mean_auc).toFixed(4) : null}
            exact={audit.diag_mean_auc != null ? Number(audit.diag_mean_auc).toFixed(5) : null}
            sub={
              audit.pawpularity_pytorch_rmse != null
                ? `PyTorch FP32 RMSE: ${Number(audit.pawpularity_pytorch_rmse).toFixed(5)}`
                : 'Multi-task photo clinic head'
            }
          />
          <MetricCell
            label="Offline CPU Benchmark"
            value={econ.cpu_benchmark?.p50_ms != null ? `${Number(econ.cpu_benchmark.p50_ms).toFixed(1)} ms` : null}
            exact={
              econ.cpu_benchmark?.p95_ms != null
                ? `p50 ${econ.cpu_benchmark.p50_ms}ms · p95 ${econ.cpu_benchmark.p95_ms}ms`
                : null
            }
            sub={
              econ.cpu_benchmark?.bundle_mb != null
                ? `Bundle ${econ.cpu_benchmark.bundle_mb} MB · RSS ${econ.cpu_benchmark.rss_ram_mb} MB`
                : 'Manifest release benchmark'
            }
          />
          <MetricCell
            label="Audit Verification Status"
            value={computedAllGatesPass === true && isLive ? 'VERIFIED' : computedAllGatesPass === false ? 'BLOCKED' : 'UNVERIFIED'}
            sub={
              audit.pawpularity_folds_sha256
                ? `Vision folds: ${String(audit.pawpularity_folds_sha256).slice(0, 12)}`
                : 'Requires all 7 digests + 5 gates'
            }
          />
        </div>

        <div className="rounded-2xl border border-terracotta/25 bg-subtle/70 p-4 space-y-1.5">
          <div className="flex items-center gap-2 text-sm font-bold text-ink">
            <Info className="h-4 w-4 text-terracotta" />
            <span>Causal Hygiene: Age–Sterilization Simpson&rsquo;s Paradox</span>
          </div>
          <p className="text-xs leading-relaxed text-ink-secondary">{econ.simpsons_paradox_note}</p>
        </div>
      </section>
    </div>
  )
}
