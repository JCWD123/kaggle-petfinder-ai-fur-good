import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Award,
  CheckCircle2,
  Download,
  Heart,
  HeartHandshake,
  Receipt,
  Sparkles,
  Upload,
} from 'lucide-react'
import { api } from '../api'
import {
  buildGlowUpCardSvg,
  downloadSvgAsPng,
  downloadSvgString,
} from '../utils/cardExporter'

export default function DonateGlowUpPage({ initialPetId, initialTab = 'sponsor', navigate }) {
  const [activeTab, setActiveTab] = useState(initialTab === 'glowup' ? 'glowup' : 'sponsor')

  // Tab A: Sponsor an Invisible Pet (honest risk_per_100rm ranking — P0-6)
  const [pets, setPets] = useState([])
  const [glowSamples, setGlowSamples] = useState([])
  const [selectedPet, setSelectedPet] = useState(null)
  const [selectedDetail, setSelectedDetail] = useState(null)
  const [donorName, setDonorName] = useState('Aisyah Rahman')
  const [donorNote, setDonorNote] = useState('For shelter vet care & visibility!')
  const [pledgingId, setPledgingId] = useState('')
  const [latestReceipt, setLatestReceipt] = useState(null)
  const [campaignsData, setCampaignsData] = useState(null)
  const [sponsorError, setSponsorError] = useState('')

  // Tab B: Glow-Up for Charity (non-self Shelter Twins — P1-3)
  const [glowPetName, setGlowPetName] = useState('Mochi')
  const [glowImageUrl, setGlowImageUrl] = useState('')
  const [glowResult, setGlowResult] = useState(null)
  const [glowLoading, setGlowLoading] = useState(false)
  const [glowError, setGlowError] = useState('')
  const [pwywAmount, setPwywAmount] = useState(8)
  const [glowDonor, setGlowDonor] = useState('Proud Pet Parent')
  const [glowReceipt, setGlowReceipt] = useState(null)
  const [hdUnlocked, setHdUnlocked] = useState(false)
  const glowFileRef = useRef(null)

  const refreshCampaigns = useCallback(() => {
    api.getCampaigns(20).then(setCampaignsData).catch(() => {})
  }, [])

  const selectPetForSponsor = useCallback(async (petId) => {
    try {
      const det = await api.getPetDetail(petId)
      setSelectedPet(det.pet)
      setSelectedDetail(det)
    } catch (err) {
      setSponsorError(err.message)
    }
  }, [])

  useEffect(() => {
    refreshCampaigns()
    api
      .getPets({ sort_by: 'risk_per_rm', min_risk: 0.45, limit: 12 })
      .then((res) => {
        const list = res.items || []
        const featured = (res.featured_examples || []).filter((p) => p.has_image)
        const photoFallback = list.filter((p) => p.has_image)
        setPets(list)
        setGlowSamples(
          [...featured, ...photoFallback]
            .filter((p, i, arr) => arr.findIndex((x) => x.pet_id === p.pet_id) === i)
            .slice(0, 3)
        )
        const targetId = initialPetId || photoFallback[0]?.pet_id || list[0]?.pet_id
        if (targetId) selectPetForSponsor(targetId)
      })
      .catch((err) => setSponsorError(err.message))
  }, [initialPetId, refreshCampaigns, selectPetForSponsor])

  const handleSponsorMilestone = async (milestone) => {
    if (!selectedPet) return
    setPledgingId(milestone.id)
    setSponsorError('')
    try {
      const res = await api.createPledge({
        pet_id: selectedPet.pet_id,
        pet_name: selectedPet.name,
        rescuer_id: selectedPet.rescuer_id,
        milestone_id: milestone.id,
        milestone_label: milestone.label,
        amount_rm: milestone.amount_rm,
        donor_name: donorName,
        pledge_type: 'milestone',
        note: donorNote,
      })
      setLatestReceipt(res.receipt)
      await selectPetForSponsor(selectedPet.pet_id)
      refreshCampaigns()
    } catch (err) {
      setSponsorError(err.message)
    } finally {
      setPledgingId('')
    }
  }

  const runGlowUp = async ({ file = null, samplePet = null }) => {
    setGlowError('')
    setGlowLoading(true)
    setGlowReceipt(null)
    setHdUnlocked(false)
    try {
      if (file) {
        if (file.size > 8 * 1024 * 1024) {
          throw new Error('Photo exceeds 8 MB limit. Please pick a smaller image.')
        }
        setGlowImageUrl(URL.createObjectURL(file))
        const res = await api.scorePhoto({ file, autoEnhance: true })
        setGlowResult(res)
      } else if (samplePet) {
        setGlowPetName(samplePet.name)
        setGlowImageUrl(samplePet.image_url)
        // Exclude source sample pet so matched Shelter Twins are strictly 3 distinct shelter animals (P1-3)
        const res = await api.scorePhoto({
          samplePetId: samplePet.pet_id,
          excludePetId: samplePet.pet_id,
          autoEnhance: true,
        })
        setGlowResult(res)
      }
    } catch (err) {
      setGlowError(err.message)
    } finally {
      setGlowLoading(false)
    }
  }

  const handlePwywUnlock = async () => {
    const topTwin = glowResult?.shelter_twins?.[0]
    try {
      const res = await api.createPledge({
        pet_id: topTwin?.pet_id || null,
        pet_name: topTwin ? `${topTwin.name} (Shelter Twin)` : `${glowPetName} Glow-Up Charity Gift`,
        milestone_id: 'glow_up_pwyw',
        milestone_label: `Glow-Up for Charity Micro-Gift (RM ${pwywAmount})`,
        amount_rm: Number(pwywAmount),
        donor_name: glowDonor,
        pledge_type: 'glow_up',
        note: `Unlocked HD Glow-Up card for ${glowPetName}`,
      })
      setGlowReceipt(res.receipt)
      setHdUnlocked(true)
      refreshCampaigns()
    } catch (err) {
      setGlowError(err.message)
    }
  }

  const handleSponsorTwin = async (twin) => {
    try {
      const res = await api.createPledge({
        pet_id: twin.pet_id,
        pet_name: twin.name,
        milestone_id: 'deworming',
        milestone_label: 'Shelter Twin Deworming & Visibility Boost',
        amount_rm: 25,
        donor_name: glowDonor,
        pledge_type: 'milestone',
        note: `Matched as High-Risk Shelter Twin for ${glowPetName}`,
      })
      setGlowReceipt(res.receipt)
      refreshCampaigns()
    } catch (err) {
      setGlowError(err.message)
    }
  }

  const downloadGlowCard = async (format) => {
    if (!glowResult) return
    const score = glowResult.enhanced_pawpularity_score ?? glowResult.pawpularity_score
    const tier = score >= 75 ? 'Radiant Spotlight' : score >= 55 ? 'Golden Companion' : 'Charming Rescue Star'
    const svg = await buildGlowUpCardSvg({
      petLabel: glowPetName,
      pawpularityScore: score,
      tierLabel: tier,
      imageUrl: glowResult.enhanced_image_base64 || glowImageUrl,
      twinName: glowResult.shelter_twins?.[0]?.name || '',
      donorReceiptId: glowReceipt?.receipt_id || '',
    })
    const fname = `furfund-glowup-${glowPetName.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.${format}`
    if (format === 'svg') {
      downloadSvgString(svg, fname)
    } else {
      await downloadSvgAsPng(svg, fname, 640, 820)
    }
  }

  return (
    <div className="space-y-6">
      <section className="editorial-card p-6">
        <div className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-subtle px-3 py-1 text-xs font-semibold text-forest">
              <HeartHandshake className="h-3.5 w-3.5" />
              <span>Loop 3 · Donor Micro-Sponsorship &amp; Viral Glow-Up</span>
            </div>
            <h1 className="mt-2 font-serif text-2xl font-bold text-ink sm:text-3xl">
              Fund transparent RM milestones—or glow up your own pet for charity.
            </h1>
          </div>

          <div className="flex flex-wrap rounded-xl border border-hairline bg-canvas p-1 gap-1">
            <button
              type="button"
              onClick={() => setActiveTab('sponsor')}
              className={`flex-1 sm:flex-none rounded-lg px-3 py-2 text-xs font-bold transition-colors ${
                activeTab === 'sponsor' ? 'bg-terracotta text-white' : 'text-ink-secondary hover:text-ink'
              }`}
            >
              Tab A · Sponsor Pet
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('glowup')}
              className={`flex-1 sm:flex-none rounded-lg px-3 py-2 text-xs font-bold transition-colors ${
                activeTab === 'glowup' ? 'bg-forest text-white' : 'text-ink-secondary hover:text-ink'
              }`}
            >
              Tab B · Glow-Up Charity
            </button>
          </div>
        </div>
      </section>

      {activeTab === 'sponsor' ? (
        <div className="grid gap-6 lg:grid-cols-12 items-start min-w-0">
          {/* Left: Documented Risk Exposure per RM 100/mo Care */}
          <div className="editorial-card p-4 sm:p-5 space-y-4 lg:col-span-5 min-w-0 overflow-hidden">
            <div>
              <h2 className="font-serif text-lg font-bold text-ink">Highest Long-Stay Risk per RM 100/mo Care</h2>
              <p className="text-xs text-ink-secondary break-words">
                Ranked transparently by <span className="font-mono break-all">P(long-stay) / (RM care / 100)</span> so small
                micro-gifts cover high-risk shelter care bills first.
              </p>
            </div>
            <div className="space-y-2.5 max-h-[580px] overflow-y-auto pr-1">
              {pets.map((p) => {
                const active = selectedPet?.pet_id === p.pet_id
                return (
                  <button
                    key={p.pet_id}
                    type="button"
                    onClick={() => selectPetForSponsor(p.pet_id)}
                    className={`flex w-full items-center gap-3 rounded-xl border p-3 text-left transition-all ${
                      active
                        ? 'border-terracotta bg-terracotta/8 ring-1 ring-terracotta'
                        : 'border-hairline bg-canvas hover:border-terracotta/40'
                    }`}
                  >
                    <img
                      src={p.image_url}
                      alt={p.name}
                      className="h-16 w-16 rounded-xl object-cover border border-hairline shrink-0 bg-subtle"
                    />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate font-serif font-bold text-ink">{p.name}</span>
                        <span className="rounded-full bg-urgent/12 px-2 py-0.5 font-mono text-[11px] font-bold text-urgent">
                          {Math.round(p.prob_long_stay * 100)}% risk
                        </span>
                      </div>
                      <div className="truncate text-xs text-ink-secondary">
                        {p.breed_name} · {p.age} mo · RM {p.est_monthly_care_rm.toFixed(0)}/mo
                      </div>
                      <div className="mt-1.5 flex items-center justify-between text-[11px]">
                        <span className="font-mono text-forest font-semibold">
                          Risk/RM100: {Number(p.risk_per_100rm || 0).toFixed(2)}
                        </span>
                        <span className="font-mono text-ink-secondary tabular-nums">
                          RM {p.funded_rm.toFixed(0)} / RM {p.goal_rm.toFixed(0)}
                        </span>
                      </div>
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Right: Itemized Shelter Bill Milestones (No Unvalidated Clinical Claims — P0-6) */}
          <div className="space-y-5 lg:col-span-7 min-w-0">
            {sponsorError && (
              <div className="rounded-xl border border-urgent/30 bg-urgent/10 p-3 text-xs text-urgent">
                {sponsorError}
              </div>
            )}

            {selectedPet && selectedDetail && (
              <div className="editorial-card p-4 sm:p-6 space-y-5 min-w-0 overflow-hidden">
                <div className="flex flex-col gap-4 sm:flex-row sm:items-center min-w-0">
                  <img
                    src={selectedPet.image_url}
                    alt={selectedPet.name}
                    className="h-24 w-24 rounded-2xl object-cover border border-hairline bg-subtle shrink-0"
                  />
                  <div className="flex-1 min-w-0 space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <h2 className="font-serif text-2xl font-bold text-ink break-words">{selectedPet.name}</h2>
                      <span className="rounded-full bg-urgent/12 px-2.5 py-0.5 font-mono text-xs font-bold text-urgent">
                        {Math.round(selectedPet.prob_long_stay * 100)}% ML Long-Stay Risk
                      </span>
                    </div>
                    <p className="text-xs text-ink-secondary break-words">
                      {selectedPet.breed_name} ({selectedPet.type_name}) · {selectedPet.age} months ·{' '}
                      {selectedPet.state_name} · Est. Shelter Care RM {selectedPet.est_monthly_care_rm.toFixed(0)}/mo
                    </p>
                    <p className="text-[11px] text-forest font-medium break-words">
                      Separate ML Listing-Quality Uplift Potential: -
                      {Math.round(selectedPet.modifiable_uplift_potential * 100)} pts from photo/story improvements
                      (distinct from clinical vet expenses below).
                    </p>
                    <div className="pt-2">
                      <div className="flex flex-wrap justify-between gap-1 text-xs mb-1">
                        <span className="font-semibold text-forest">Live SQLite WAL Funding Progress</span>
                        <span className="font-mono font-bold text-ink tabular-nums">
                          RM {selectedPet.funded_rm.toFixed(2)} / RM {selectedPet.goal_rm.toFixed(2)}
                        </span>
                      </div>
                      <div className="h-2.5 w-full overflow-hidden rounded-full bg-subtle">
                        <div
                          className="h-full rounded-full bg-forest transition-all"
                          style={{
                            width: `${Math.min(100, (selectedPet.funded_rm / Math.max(1, selectedPet.goal_rm)) * 100)}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2 border-t border-hairline pt-4">
                  <label className="block">
                    <span className="mb-1 block text-xs font-semibold text-ink-secondary">Your Name (for Receipt)</span>
                    <input
                      type="text"
                      value={donorName}
                      onChange={(e) => setDonorName(e.target.value)}
                      className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink"
                    />
                  </label>
                  <label className="block">
                    <span className="mb-1 block text-xs font-semibold text-ink-secondary">Encouragement Note</span>
                    <input
                      type="text"
                      value={donorNote}
                      onChange={(e) => setDonorNote(e.target.value)}
                      className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink"
                    />
                  </label>
                </div>

                {/* 4 Itemized Malaysian RM Care Bills */}
                <div className="grid gap-3 sm:grid-cols-2">
                  {selectedDetail.milestones.map((m) => (
                    <div
                      key={m.id}
                      className={`flex flex-col justify-between rounded-2xl border p-4 ${
                        m.is_funded ? 'border-forest/35 bg-forest/8' : 'border-hairline bg-canvas'
                      }`}
                    >
                      <div>
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <div className="font-bold text-sm text-ink">{m.label}</div>
                            <div className="text-[11px] text-ink-secondary">{m.label_bm}</div>
                          </div>
                          <span className="font-mono text-base font-bold text-terracotta tabular-nums">
                            RM {m.amount_rm.toFixed(0)}
                          </span>
                        </div>
                        <p className="mt-2 text-xs leading-relaxed text-ink-secondary">{m.description}</p>
                      </div>

                      <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-hairline pt-3">
                        <span className="text-[11px] font-semibold text-ink-secondary">{m.care_scope}</span>
                        <button
                          type="button"
                          disabled={pledgingId === m.id}
                          onClick={() => handleSponsorMilestone(m)}
                          className={m.is_funded ? 'btn-trust py-1.5 px-3 text-xs' : 'btn-primary py-1.5 px-3 text-xs'}
                        >
                          <Heart className="h-3.5 w-3.5" />
                          {pledgingId === m.id
                            ? 'Recording...'
                            : m.is_funded
                            ? 'Funded · Add RM ' + m.amount_rm.toFixed(0)
                            : 'Fund RM ' + m.amount_rm.toFixed(0)}
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {latestReceipt && (
              <div className="editorial-card border-forest/40 bg-forest/6 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-forest font-bold">
                    <Receipt className="h-5 w-5" />
                    <span className="font-serif text-lg">Transparent Impact Receipt</span>
                  </div>
                  <span className="rounded-full bg-forest px-2.5 py-0.5 font-mono text-[11px] font-bold text-white">
                    {latestReceipt.receipt_id}
                  </span>
                </div>
                <div className="grid gap-2 text-xs sm:grid-cols-3 bg-surface rounded-xl border border-hairline p-3.5">
                  <div>
                    <span className="text-ink-secondary block">Pet &amp; Itemized Bill</span>
                    <strong className="text-ink">
                      {latestReceipt.pet_name} · {latestReceipt.milestone_label}
                    </strong>
                  </div>
                  <div>
                    <span className="text-ink-secondary block">Verified Pledge</span>
                    <strong className="font-mono text-forest text-sm">RM {latestReceipt.amount_rm.toFixed(2)}</strong>
                  </div>
                  <div>
                    <span className="text-ink-secondary block">Donor &amp; Storage</span>
                    <strong className="text-ink">{latestReceipt.donor_name} · SQLite WAL</strong>
                  </div>
                </div>
                <p className="text-xs text-ink-secondary">{latestReceipt.transparency_note}</p>
              </div>
            )}

            {campaignsData && (
              <div className="editorial-card p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="font-serif text-base font-bold text-ink">Live Shelter Pledge Ledger (SQLite WAL)</h3>
                  <div className="flex items-center gap-3 font-mono text-xs tabular-nums">
                    <span className="text-forest font-bold">Total RM {campaignsData.total_pledged_rm.toFixed(2)}</span>
                    <span className="text-ink-secondary">
                      {campaignsData.total_pledges} receipts · {campaignsData.unique_pets_funded} pets
                    </span>
                  </div>
                </div>
                {campaignsData.recent_pledges.length === 0 ? (
                  <p className="text-xs text-ink-secondary">
                    No pledges recorded yet in this session—click any RM milestone above to test live SQLite WAL
                    persistence and generate an Impact Receipt!
                  </p>
                ) : (
                  <div className="divide-y divide-hairline">
                    {campaignsData.recent_pledges.slice(0, 6).map((pl) => (
                      <div key={pl.receipt_id} className="flex items-center justify-between py-2 text-xs">
                        <div>
                          <span className="font-semibold text-ink">{pl.donor_name}</span> funded{' '}
                          <strong className="text-ink">{pl.milestone_label}</strong> for{' '}
                          <span className="text-terracotta font-semibold">{pl.pet_name}</span>
                        </div>
                        <span className="font-mono font-bold text-forest tabular-nums shrink-0">
                          RM {Number(pl.amount_rm).toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="grid gap-6 lg:grid-cols-12 items-start">
          <div className="editorial-card p-6 space-y-5 lg:col-span-5">
            <div>
              <h2 className="font-serif text-xl font-bold text-ink">Glow-Up Your Pet for Charity</h2>
              <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
                Score your pet&rsquo;s photo for free, create a collectible Glow-Up card, and optionally donate RM 5–10
                to unlock HD export + meet 3 distinct <strong>High-Risk Shelter Twins</strong>!
              </p>
            </div>

            <label className="block">
              <span className="mb-1 block text-xs font-semibold text-ink-secondary">Your Pet&rsquo;s Name</span>
              <input
                type="text"
                value={glowPetName}
                onChange={(e) => setGlowPetName(e.target.value)}
                className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-sm text-ink"
              />
            </label>

            <div className="rounded-2xl border-2 border-dashed border-hairline bg-canvas p-5 text-center">
              <input
                ref={glowFileRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => runGlowUp({ file: e.target.files?.[0] })}
              />
              <Upload className="mx-auto h-6 w-6 text-forest" />
              <div className="mt-2 text-sm font-bold text-ink">Upload Your Pet&rsquo;s Photo (Free Score)</div>
              <div className="text-xs text-ink-secondary">JPEG / PNG / WEBP · up to 8 MB · CPU ML</div>
              <button
                type="button"
                disabled={glowLoading}
                onClick={() => glowFileRef.current?.click()}
                className="btn-trust mt-3 text-xs"
              >
                {glowLoading ? 'Analyzing Photo...' : 'Upload Pet Photo'}
              </button>
            </div>

            <div className="space-y-2 border-t border-hairline pt-4">
              <div className="text-xs font-bold uppercase tracking-wide text-ink-secondary">
                Or Try Instantly Without Uploading (Real Samples)
              </div>
              <div className="grid grid-cols-3 gap-2">
                {glowSamples.map((sample) => (
                  <button
                    key={sample.pet_id}
                    type="button"
                    disabled={glowLoading}
                    onClick={() => runGlowUp({ samplePet: sample })}
                    className="rounded-xl border border-hairline bg-canvas p-1.5 text-left hover:border-forest"
                  >
                    <img src={sample.image_url} alt={sample.name} className="h-16 w-full rounded-lg object-cover" />
                    <div className="mt-1 truncate text-[11px] font-bold text-ink">{sample.name}</div>
                  </button>
                ))}
              </div>
            </div>

            {glowError && (
              <div className="rounded-xl border border-urgent/30 bg-urgent/10 p-3 text-xs text-urgent">{glowError}</div>
            )}

            {glowResult && (
              <div className="rounded-2xl border border-terracotta/30 bg-terracotta/8 p-4 space-y-3">
                <div className="flex items-center gap-2 text-sm font-bold text-ink">
                  <Award className="h-4 w-4 text-terracotta" />
                  <span>Optional Pay-What-You-Want Charity Unlock</span>
                </div>
                <p className="text-xs text-ink-secondary">
                  Unlock the HD collectible card download &amp; send 100% directly to Malaysia&rsquo;s highest-risk
                  shelter twins.
                </p>
                <div className="flex gap-2">
                  {[5, 8, 10].map((amt) => (
                    <button
                      key={amt}
                      type="button"
                      onClick={() => setPwywAmount(amt)}
                      className={`flex-1 rounded-xl border py-2 font-mono text-sm font-bold ${
                        pwywAmount === amt
                          ? 'border-terracotta bg-terracotta text-white'
                          : 'border-hairline bg-surface text-ink'
                      }`}
                    >
                      RM {amt}
                    </button>
                  ))}
                </div>
                <input
                  type="text"
                  value={glowDonor}
                  onChange={(e) => setGlowDonor(e.target.value)}
                  placeholder="Your name on charity badge"
                  className="w-full rounded-xl border border-hairline bg-surface px-3 py-2 text-xs text-ink"
                />
                <button type="button" onClick={handlePwywUnlock} className="btn-primary w-full text-xs">
                  <Sparkles className="h-4 w-4" />
                  Donate RM {pwywAmount} &amp; Unlock HD Collectible Card
                </button>
              </div>
            )}
          </div>

          <div className="space-y-5 lg:col-span-7">
            {glowResult ? (
              <>
                <div className="editorial-card p-6 grid gap-5 sm:grid-cols-2 items-center">
                  <div className="relative overflow-hidden rounded-2xl border-2 border-terracotta bg-canvas p-2.5 shadow-sm">
                    <div className="flex items-center justify-between px-1 pb-2">
                      <span className="font-serif text-sm font-bold text-ink">{glowPetName}</span>
                      <span className="rounded-full bg-forest px-2.5 py-0.5 font-mono text-xs font-bold text-white">
                        {(glowResult.enhanced_pawpularity_score ?? glowResult.pawpularity_score).toFixed(1)} / 100
                      </span>
                    </div>
                    <img
                      src={glowResult.enhanced_image_base64 || glowImageUrl}
                      alt={glowPetName}
                      className="aspect-[4/3] w-full rounded-xl object-cover"
                    />
                    <div className="mt-2 flex items-center justify-between px-1 text-[11px] text-ink-secondary">
                      <span>PetFinder.my Charity Edition</span>
                      <span className="font-mono text-forest font-bold">
                        {glowResult.pawpularity_delta !== null
                          ? `Enhanced ${glowResult.pawpularity_delta >= 0 ? '+' : ''}${glowResult.pawpularity_delta.toFixed(1)}`
                          : 'Verified'}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-3">
                    <h3 className="font-serif text-xl font-bold text-ink">Collectible Glow-Up Ready!</h3>
                    <p className="text-xs leading-relaxed text-ink-secondary">
                      Scored in <strong className="font-mono text-ink">{glowResult.latency_ms} ms</strong> on CPU with
                      zero GPU hosting fees.{' '}
                      {hdUnlocked
                        ? 'HD export unlocked — thank you for giving!'
                        : 'Download standard SVG free, or give RM 5–10 to unlock HD PNG + charity receipt.'}
                    </p>
                    <div className="flex flex-wrap gap-2">
                      <button type="button" onClick={() => downloadGlowCard('svg')} className="btn-secondary text-xs py-2">
                        <Download className="h-3.5 w-3.5" />
                        Free Card (SVG)
                      </button>
                      <button
                        type="button"
                        disabled={!hdUnlocked}
                        onClick={() => downloadGlowCard('png')}
                        className="btn-trust text-xs py-2"
                      >
                        <Download className="h-3.5 w-3.5" />
                        {hdUnlocked ? 'Download HD PNG' : 'Donate RM 5+ for HD PNG'}
                      </button>
                    </div>
                    {glowReceipt && (
                      <div className="rounded-xl border border-forest/30 bg-forest/10 p-3 text-xs text-forest">
                        <div className="flex items-center gap-1.5 font-bold">
                          <CheckCircle2 className="h-4 w-4" />
                          <span>
                            Receipt {glowReceipt.receipt_id} · RM {glowReceipt.amount_rm.toFixed(2)} saved
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                <div className="editorial-card p-6 space-y-4">
                  <div>
                    <h3 className="font-serif text-xl font-bold text-ink">
                      Meet {glowPetName}&rsquo;s Top-3 High-Risk Shelter Twins
                    </h3>
                    <p className="text-xs text-ink-secondary">
                      Matched via visual embedding cosine similarity (strictly excluding source pet).
                    </p>
                  </div>
                  <div className="grid gap-4 sm:grid-cols-3">
                    {(glowResult.shelter_twins || []).map((twin) => (
                      <div
                        key={twin.pet_id}
                        className="flex flex-col rounded-2xl border border-hairline bg-canvas overflow-hidden"
                      >
                        <div className="relative h-36 bg-subtle">
                          <img src={twin.image_url} alt={twin.name} className="h-full w-full object-cover" />
                          <span className="absolute right-2 top-2 rounded-full bg-forest px-2 py-0.5 font-mono text-[11px] font-bold text-white">
                            {Math.round(twin.similarity_score * 100)}% match
                          </span>
                        </div>
                        <div className="flex flex-1 flex-col p-3 space-y-2">
                          <div>
                            <div className="truncate font-serif font-bold text-ink">{twin.name}</div>
                            <div className="truncate text-[11px] text-ink-secondary">
                              {twin.breed_name} · {twin.age} mo · {twin.state_name}
                            </div>
                          </div>
                          <div className="text-[11px] font-mono text-urgent font-semibold">
                            {Math.round(twin.prob_long_stay * 100)}% long-stay risk · RM {twin.est_monthly_care_rm.toFixed(0)}/mo
                          </div>
                          <button
                            type="button"
                            onClick={() => handleSponsorTwin(twin)}
                            className="btn-primary mt-auto w-full py-1.5 text-xs"
                          >
                            <Heart className="h-3 w-3" />
                            Sponsor Twin (RM 25)
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="editorial-card p-10 text-center space-y-3">
                <Sparkles className="mx-auto h-10 w-10 text-terracotta" />
                <h3 className="font-serif text-xl font-bold text-ink">Upload a pet photo or pick a sample</h3>
                <p className="mx-auto max-w-md text-sm text-ink-secondary">
                  In one click, FurFund Studio scores photo appeal on CPU, auto-enhances lighting &amp; contrast, and
                  finds 3 visually similar high-risk Malaysian shelter pets waiting for a sponsor.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
