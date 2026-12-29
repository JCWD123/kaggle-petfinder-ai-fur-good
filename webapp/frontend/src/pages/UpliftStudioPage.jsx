import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Camera,
  CheckCircle2,
  Download,
  Image as ImageIcon,
  Info,
  KeyRound,
  Lock,
  RefreshCw,
  Sliders,
  Sparkles,
  Upload,
  Wand2,
  X,
} from 'lucide-react'
import { api } from '../api'
import {
  buildDonationCardSvg,
  downloadSvgAsPng,
  downloadSvgString,
} from '../utils/cardExporter'

export default function UpliftStudioPage({ initialPetId, navigate }) {
  const [featuredPets, setFeaturedPets] = useState([])
  const [petDetail, setPetDetail] = useState(null)
  const [loadingPet, setLoadingPet] = useState(true)
  const [error, setError] = useState('')

  // Editable modifiable listing controls
  const [simPhotoAmt, setSimPhotoAmt] = useState(6)
  const [simPawpularity, setSimPawpularity] = useState(68)
  const [simResolveMed, setSimResolveMed] = useState(true)
  const [simStoryCta, setSimStoryCta] = useState(true)
  const [simFee, setSimFee] = useState(50)
  const [descriptionDraft, setDescriptionDraft] = useState('')

  // Live score response from POST /api/score/pet
  const [liveScore, setLiveScore] = useState(null)
  const [scoringPet, setScoringPet] = useState(false)

  // Live Photo Clinic state from POST /api/score/photo
  const [photoResult, setPhotoResult] = useState(null)
  const [photoPreviewUrl, setPhotoPreviewUrl] = useState('')
  const [uploadedFile, setUploadedFile] = useState(null)
  const [scoringPhoto, setScoringPhoto] = useState(false)
  const [photoError, setPhotoError] = useState('')
  const [showEnhanced, setShowEnhanced] = useState(false)
  const fileInputRef = useRef(null)

  // Share card & optional BYOK copy polish
  const [cardLang, setCardLang] = useState('en')
  const [copyResult, setCopyResult] = useState(null)
  const [byokOpen, setByokOpen] = useState(false)
  const [byokKey, setByokKey] = useState('')
  const [byokBaseUrl, setByokBaseUrl] = useState('https://api.openai.com/v1')
  const [byokModel, setByokModel] = useState('gpt-4o-mini')
  const [polishing, setPolishing] = useState(false)
  const [exporting, setExporting] = useState(false)

  const loadPet = useCallback(async (petId) => {
    setLoadingPet(true)
    setError('')
    setPhotoError('')
    setUploadedFile(null)
    setShowEnhanced(false)
    setCopyResult(null)
    try {
      const det = await api.getPetDetail(petId)
      setPetDetail(det)
      const p = det.pet
      setDescriptionDraft(p.description || '')
      setSimPhotoAmt(Math.max(p.photo_amt, 6))
      setSimPawpularity(Math.max(Math.round(p.pawpularity_score || 40), 68))
      setSimFee(p.fee > 150 ? 50 : Math.round(p.fee))
      setSimResolveMed(p.vaccinated === 3 || p.dewormed === 3 || p.sterilized === 3)
      setSimStoryCta(true)
      setPhotoPreviewUrl(p.image_url)

      setLiveScore({
        mode: det.mode,
        latency_ms: 0.5,
        prob_long_stay: p.prob_long_stay,
        pred_speed_class: p.pred_speed_class,
        expected_stay_days: p.expected_stay_days,
        est_monthly_care_rm: p.est_monthly_care_rm,
        funding_priority_score: p.funding_priority_score,
        urgency_tier: p.urgency_tier,
        shap_base_value: det.shap_base_value,
        shap_contributions: det.shap_contributions,
        counterfactual: det.counterfactual,
      })

      // Auto-run Photo Clinic if pet has an image on disk
      if (p.has_image) {
        setScoringPhoto(true)
        api
          .scorePhoto({ samplePetId: p.pet_id, autoEnhance: false })
          .then((pr) => {
            setPhotoResult(pr)
            setSimPawpularity(Math.min(92, Math.max(Math.round(pr.pawpularity_score + 14), 68)))
          })
          .catch(() => setPhotoResult(null))
          .finally(() => setScoringPhoto(false))
      } else {
        setPhotoResult(null)
      }
    } catch (err) {
      setError(err.message)
    } finally {
      setLoadingPet(false)
    }
  }, [])

  // Load 3 featured real shelter pets on mount
  useEffect(() => {
    api
      .getPets({ limit: 3 })
      .then((res) => {
        const examples = res.featured_examples || res.items || []
        setFeaturedPets(examples)
        const startId = initialPetId || examples[0]?.pet_id
        if (startId) loadPet(startId)
      })
      .catch((err) => {
        setError(err.message)
        setLoadingPet(false)
      })
  }, [initialPetId, loadPet])

  // Live re-score counterfactual whenever modifiable sliders change
  const runCounterfactualScore = useCallback(
    async (overrides = {}) => {
      if (!petDetail?.pet) return
      const p = petDetail.pet
      setScoringPet(true)
      try {
        const res = await api.scorePet({
          pet_id: p.pet_id,
          name: p.name,
          type: p.type,
          age: p.age,
          breed1: p.breed1,
          gender: p.gender,
          color1: p.color1,
          maturity_size: p.maturity_size,
          fur_length: p.fur_length,
          vaccinated: p.vaccinated,
          dewormed: p.dewormed,
          sterilized: p.sterilized,
          health: p.health,
          quantity: p.quantity,
          state: p.state,
          fee: p.fee,
          photo_amt: p.photo_amt,
          description: overrides.description ?? descriptionDraft,
          pawpularity_score: photoResult?.pawpularity_score ?? p.pawpularity_score ?? 38,
          photo_blur_prob: photoResult?.diagnostics_map?.Blur ?? 0.18,
          photo_occlusion_prob: photoResult?.diagnostics_map?.Occlusion ?? 0.22,
          photo_eyes_prob: photoResult?.diagnostics_map?.Eyes ?? 0.65,
          photo_face_prob: photoResult?.diagnostics_map?.Face ?? 0.72,
          photo_near_prob: photoResult?.diagnostics_map?.Near ?? 0.58,
          sim_photo_amt: overrides.simPhotoAmt ?? simPhotoAmt,
          sim_pawpularity_score: overrides.simPawpularity ?? simPawpularity,
          sim_resolve_unknown_medical: overrides.simResolveMed ?? simResolveMed,
          sim_add_story_and_cta: overrides.simStoryCta ?? simStoryCta,
          sim_fee: overrides.simFee ?? simFee,
        })
        setLiveScore(res)
      } catch (err) {
        setError(err.message)
      } finally {
        setScoringPet(false)
      }
    },
    [
      petDetail,
      descriptionDraft,
      photoResult,
      simPhotoAmt,
      simPawpularity,
      simResolveMed,
      simStoryCta,
      simFee,
    ]
  )

  const handleFileUpload = async (file) => {
    if (!file) return
    if (file.size > 8 * 1024 * 1024) {
      setPhotoError('File exceeds the 8 MB limit. Please pick a smaller JPEG, PNG, or WEBP photo.')
      return
    }
    setPhotoError('')
    setUploadedFile(file)
    setShowEnhanced(false)
    const objUrl = URL.createObjectURL(file)
    setPhotoPreviewUrl(objUrl)

    setScoringPhoto(true)
    try {
      const res = await api.scorePhoto({ file, autoEnhance: false })
      setPhotoResult(res)
    } catch (err) {
      setPhotoError(err.message)
    } finally {
      setScoringPhoto(false)
    }
  }

  const handleAutoEnhance = async () => {
    if (!petDetail?.pet && !uploadedFile) return
    setScoringPhoto(true)
    setPhotoError('')
    try {
      const res = await api.scorePhoto({
        file: uploadedFile,
        samplePetId: uploadedFile ? null : petDetail.pet.pet_id,
        autoEnhance: true,
      })
      setPhotoResult(res)
      setShowEnhanced(true)
      if (res.enhanced_pawpularity_score) {
        setSimPawpularity(Math.round(res.enhanced_pawpularity_score))
        runCounterfactualScore({ simPawpularity: Math.round(res.enhanced_pawpularity_score) })
      }
    } catch (err) {
      setPhotoError(err.message)
    } finally {
      setScoringPhoto(false)
    }
  }

  const handlePolishCopy = async (useByok = false) => {
    if (!petDetail?.pet) return
    const p = petDetail.pet
    setPolishing(true)
    try {
      const res = await api.polishCopy({
        pet_name: p.name,
        type_name: p.type_name,
        breed_name: p.breed_name,
        age_months: p.age,
        state_name: p.state_name,
        prob_long_stay: liveScore?.prob_long_stay ?? p.prob_long_stay,
        top_needs: (liveScore?.counterfactual?.recommendations || []).map((r) => r.label),
        draft_text: descriptionDraft,
        language: 'both',
        api_key: useByok ? byokKey : null,
        base_url: useByok ? byokBaseUrl : null,
        model: useByok ? byokModel : null,
      })
      setCopyResult(res)
      setDescriptionDraft(cardLang === 'bm' ? res.caption_bm : res.caption_en)
      if (useByok) setByokOpen(false)
    } catch (err) {
      setError(err.message)
    } finally {
      setPolishing(false)
    }
  }

  const handleExportCard = async (format) => {
    if (!petDetail?.pet) return
    setExporting(true)
    try {
      const p = petDetail.pet
      const cf = liveScore?.counterfactual
      const svg = await buildDonationCardSvg({
        petName: p.name,
        breedName: p.breed_name,
        stateName: p.state_name,
        ageMonths: p.age,
        riskPct: Math.round((liveScore?.prob_long_stay ?? p.prob_long_stay) * 100),
        upliftPct: Math.round((cf?.risk_delta ?? p.modifiable_uplift_potential) * 100),
        monthlyRm: liveScore?.est_monthly_care_rm ?? p.est_monthly_care_rm,
        imageUrl: showEnhanced && photoResult?.enhanced_image_base64 ? photoResult.enhanced_image_base64 : photoPreviewUrl,
        lang: cardLang,
        customHeadline: cardLang === 'bm' ? copyResult?.headline_bm : copyResult?.headline_en,
        customCaption: cardLang === 'bm' ? copyResult?.caption_bm : copyResult?.caption_en,
      })
      const fname = `furfund-${p.pet_id}-${cardLang}.${format}`
      if (format === 'svg') {
        downloadSvgString(svg, fname)
      } else {
        await downloadSvgAsPng(svg, fname, 900, 520)
      }
    } finally {
      setExporting(false)
    }
  }

  const pet = petDetail?.pet
  const cf = liveScore?.counterfactual
  const shapList = liveScore?.shap_contributions || []
  const maxAbsShap = Math.max(0.25, ...shapList.map((s) => Math.abs(s.shap_value || 0)))

  return (
    <div className="space-y-6">
      {/* Studio Header & 3 Preloaded Shelter Pet Buttons */}
      <section className="editorial-card p-5 sm:p-6">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full bg-subtle px-3 py-1 text-xs font-semibold text-terracotta">
              <Sparkles className="h-3.5 w-3.5" />
              <span>Loop 2 · Uplift &amp; Photo Clinic Workbench</span>
            </div>
            <h1 className="mt-2 font-serif text-2xl font-bold text-ink sm:text-3xl">
              Turn overlooked shelter profiles into high-converting appeals.
            </h1>
          </div>

          <div className="flex flex-wrap gap-2">
            {featuredPets.map((ex, idx) => {
              const active = pet?.pet_id === ex.pet_id
              return (
                <button
                  key={ex.pet_id}
                  type="button"
                  onClick={() => loadPet(ex.pet_id)}
                  className={`flex items-center gap-2 rounded-xl border px-3 py-2 text-left text-xs font-semibold transition-all ${
                    active
                      ? 'border-terracotta bg-terracotta text-white'
                      : 'border-hairline bg-canvas text-ink hover:border-terracotta/50'
                  }`}
                >
                  <span className="font-mono opacity-80">#{idx + 1}</span>
                  <span className="max-w-[110px] truncate">{ex.name}</span>
                  <span className={`font-mono ${active ? 'text-white/90' : 'text-urgent'}`}>
                    {Math.round(ex.prob_long_stay * 100)}%
                  </span>
                </button>
              )
            })}
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-urgent/30 bg-urgent/10 p-4 text-sm text-urgent">{error}</div>
      )}

      {loadingPet && !pet ? (
        <div className="grid gap-5 lg:grid-cols-3">
          {[1, 2, 3].map((k) => (
            <div key={k} className="editorial-card h-[520px] animate-pulse p-5" />
          ))}
        </div>
      ) : pet ? (
        /* 3-Column Editorial Workbench (stacks cleanly on mobile) */
        <div className="grid gap-5 lg:grid-cols-12 items-start">
          {/* COLUMN 1: Pet Profile, Photo Uploader & Caption Editor */}
          <div className="editorial-card p-5 space-y-5 lg:col-span-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="font-serif text-xl font-bold text-ink">{pet.name}</h2>
                <p className="text-xs text-ink-secondary">
                  {pet.breed_name} · {pet.type_name} · {pet.age} months · {pet.state_name}
                </p>
              </div>
              <span className="rounded-full bg-subtle px-2.5 py-1 font-mono text-[11px] font-semibold text-ink-secondary">
                ID {pet.pet_id}
              </span>
            </div>

            {/* Drag / Drop Upload Zone */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault()
                const f = e.dataTransfer.files?.[0]
                if (f) handleFileUpload(f)
              }}
              className="rounded-2xl border-2 border-dashed border-hairline bg-canvas p-4 text-center transition-colors hover:border-terracotta/60"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => handleFileUpload(e.target.files?.[0])}
              />
              <Upload className="mx-auto h-5 w-5 text-terracotta" />
              <div className="mt-1.5 text-xs font-semibold text-ink">
                Drop a shelter photo to run live Photo Clinic
              </div>
              <div className="mt-0.5 text-[11px] text-ink-secondary">JPEG / PNG / WEBP · max 8 MB</div>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="btn-secondary mt-3 py-1.5 px-3 text-xs"
              >
                Choose Photo
              </button>
              {photoError && <p className="mt-2 text-xs text-urgent">{photoError}</p>}
            </div>

            {/* Immutable Pet Traits (Visibly Locked) */}
            <div className="rounded-xl border border-hairline bg-subtle/60 p-3.5 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-ink">
                  <Lock className="h-3.5 w-3.5 text-ink-secondary" />
                  Immutable Traits (Locked)
                </span>
                <span className="text-[10px] font-semibold text-ink-secondary">Anti-Simpson Guard</span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                <div className="rounded-lg bg-surface px-2.5 py-1.5 border border-hairline">
                  <span className="text-ink-secondary">Age: </span>
                  <strong className="font-mono">{pet.age} mo</strong>
                </div>
                <div className="rounded-lg bg-surface px-2.5 py-1.5 border border-hairline">
                  <span className="text-ink-secondary">Health: </span>
                  <strong>{pet.health_name}</strong>
                </div>
                <div className="rounded-lg bg-surface px-2.5 py-1.5 border border-hairline">
                  <span className="text-ink-secondary">Litter Qty: </span>
                  <strong className="font-mono">{pet.quantity}</strong>
                </div>
                <div className="rounded-lg bg-surface px-2.5 py-1.5 border border-hairline">
                  <span className="text-ink-secondary">Sterilized: </span>
                  <strong>{pet.sterilized === 1 ? 'Yes' : pet.sterilized === 2 ? 'No' : 'Not Sure'}</strong>
                </div>
              </div>
            </div>

            {/* Listing Description + Optional BYOK Polish */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <label className="text-xs font-bold text-ink">Listing Story &amp; Adoption CTA</label>
                <button
                  type="button"
                  onClick={() => setByokOpen(true)}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-terracotta hover:text-terracotta-hover"
                >
                  <KeyRound className="h-3 w-3" />
                  Copy Polish ($0 / BYOK)
                </button>
              </div>
              <textarea
                rows={4}
                value={descriptionDraft}
                onChange={(e) => setDescriptionDraft(e.target.value)}
                placeholder="Write a warm bilingual story with personality, medical status, and WhatsApp/PetFinder CTA..."
                className="w-full rounded-xl border border-hairline bg-canvas p-3 text-xs leading-relaxed text-ink focus:border-terracotta focus:outline-none"
              />
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] text-ink-secondary tabular-nums">
                  {descriptionDraft.length} chars
                </span>
                <button
                  type="button"
                  onClick={() => runCounterfactualScore({ description: descriptionDraft })}
                  className="btn-secondary py-1.5 px-3 text-xs"
                >
                  <RefreshCw className={`h-3 w-3 ${scoringPet ? 'animate-spin' : ''}`} />
                  Re-Score Text
                </button>
              </div>
            </div>
          </div>

          {/* COLUMN 2: Live Photo Clinic + 12 ML Diagnostics + Auto-Enhance */}
          <div className="editorial-card p-5 space-y-5 lg:col-span-4">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="font-serif text-lg font-bold text-ink">Live Photo Clinic</h2>
                <p className="text-xs text-ink-secondary">
                  {photoResult?.mode === 'live_ml'
                    ? 'ONNX Pawpularity Vision + 12 Diagnostics'
                    : 'OpenCV Photographic Diagnostics (Demo Fallback)'}
                </p>
              </div>
              {photoResult && (
                <span className="rounded-full bg-subtle px-2.5 py-1 font-mono text-[11px] text-ink-secondary tabular-nums">
                  {photoResult.latency_ms} ms
                </span>
              )}
            </div>

            {/* Image Preview & Before/After Toggle */}
            <div className="relative overflow-hidden rounded-2xl border border-hairline bg-subtle aspect-[4/3]">
              <img
                src={
                  showEnhanced && photoResult?.enhanced_image_base64
                    ? photoResult.enhanced_image_base64
                    : photoPreviewUrl || pet.image_url
                }
                alt={pet.name}
                className="h-full w-full object-cover"
              />
              {photoResult && (
                <div className="absolute left-3 bottom-3 flex items-center gap-2 rounded-xl bg-ink/85 px-3 py-1.5 text-white backdrop-blur">
                  <span className="text-[11px] uppercase tracking-wide opacity-80">Pawpularity</span>
                  <span className="font-mono text-base font-bold tabular-nums">
                    {showEnhanced && photoResult.enhanced_pawpularity_score !== null
                      ? photoResult.enhanced_pawpularity_score.toFixed(1)
                      : photoResult.pawpularity_score.toFixed(1)}
                  </span>
                  {photoResult.pawpularity_delta !== null && showEnhanced && (
                    <span
                      className={`rounded-full px-1.5 py-0.5 font-mono text-[11px] font-bold ${
                        photoResult.pawpularity_delta >= 0
                          ? 'bg-forest text-white'
                          : 'bg-watch text-white'
                      }`}
                    >
                      {photoResult.pawpularity_delta >= 0 ? '+' : ''}
                      {photoResult.pawpularity_delta.toFixed(1)}
                    </span>
                  )}
                </div>
              )}
              {photoResult?.enhanced_image_base64 && (
                <button
                  type="button"
                  onClick={() => setShowEnhanced((v) => !v)}
                  className="absolute right-3 top-3 rounded-full bg-surface/95 px-3 py-1 text-[11px] font-bold text-ink shadow-sm hover:bg-surface"
                >
                  {showEnhanced ? 'Viewing Enhanced · Show Original' : 'Viewing Original · Show Enhanced'}
                </button>
              )}
            </div>

            {/* One-Click Auto-Enhance CTA */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={scoringPhoto || (!pet.has_image && !uploadedFile)}
                onClick={handleAutoEnhance}
                className="btn-primary flex-1 py-2 text-xs"
              >
                <Wand2 className="h-4 w-4" />
                {scoringPhoto ? 'Scoring Photo...' : 'One-Click Auto-Enhance & Rescore'}
              </button>
            </div>

            {!pet.has_image && !uploadedFile && (
              <div className="rounded-xl border border-watch/30 bg-watch/10 p-3 text-xs text-ink">
                <strong className="text-watch">0 Shelter Photos Found:</strong> Upload any pet photo on the left to test
                live Photo Clinic diagnostics, or inspect how adding 4–6 photos cuts long-stay risk in the counterfactual
                panel.
              </div>
            )}

            {/* Enhancement Notes */}
            {photoResult?.enhancement_notes?.length > 0 && (
              <div className="rounded-xl border border-forest/25 bg-forest/10 p-3 space-y-1">
                <div className="text-xs font-bold text-forest">
                  Auto-Enhance Rescore:{' '}
                  <span className="font-mono">
                    {photoResult.pawpularity_score.toFixed(1)} &rarr;{' '}
                    {photoResult.enhanced_pawpularity_score?.toFixed(1)} (
                    {(photoResult.pawpularity_delta || 0) >= 0 ? '+' : ''}
                    {photoResult.pawpularity_delta?.toFixed(1)} pts)
                  </span>
                </div>
                <ul className="list-disc pl-4 text-[11px] text-ink space-y-0.5">
                  {photoResult.enhancement_notes.map((n, i) => (
                    <li key={i}>{n}</li>
                  ))}
                </ul>
              </div>
            )}

            {/* 12 ML Diagnostic Badges */}
            {photoResult?.diagnostics && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-xs font-bold text-ink">
                  <span>12 Photo Diagnostics</span>
                  <span className="font-mono text-[11px] font-normal text-ink-secondary">
                    Sharpness {Math.round(photoResult.cv_metrics?.sharpness_laplacian || 0)} · Light{' '}
                    {Math.round(photoResult.cv_metrics?.brightness_mean || 0)}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  {(showEnhanced && photoResult.enhanced_diagnostics
                    ? photoResult.enhanced_diagnostics
                    : photoResult.diagnostics
                  ).map((d) => {
                    const pillCls =
                      d.status === 'good'
                        ? 'border-forest/25 bg-forest/10 text-forest'
                        : d.status === 'warning'
                        ? 'border-watch/30 bg-watch/10 text-watch'
                        : 'border-urgent/30 bg-urgent/10 text-urgent'
                    return (
                      <div
                        key={d.name}
                        title={d.tip}
                        className={`rounded-xl border px-2.5 py-2 text-xs ${pillCls}`}
                      >
                        <div className="flex items-center justify-between font-semibold">
                          <span className="truncate">{d.name}</span>
                          <span className="font-mono tabular-nums">{Math.round(d.probability * 100)}%</span>
                        </div>
                        <p className="mt-0.5 line-clamp-1 text-[10px] text-ink-secondary">{d.tip}</p>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
          </div>

          {/* COLUMN 3: TreeSHAP Waterfall + Constrained Counterfactual Sliders + Share Card */}
          <div className="space-y-5 lg:col-span-4">
            {/* Risk Before -> After Card */}
            <div className="editorial-card p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="font-serif text-lg font-bold text-ink">Constrained Counterfactual Uplift</h2>
                <span className="rounded-full bg-subtle px-2.5 py-0.5 font-mono text-[11px] text-ink-secondary tabular-nums">
                  {liveScore?.latency_ms ?? 0.5} ms
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-xl border border-hairline bg-canvas p-2.5">
                  <div className="text-[10px] font-semibold uppercase text-ink-secondary">Current Risk</div>
                  <div className="mt-1 font-mono text-xl font-bold text-urgent tabular-nums">
                    {Math.round((cf?.baseline_prob ?? pet.prob_long_stay) * 100)}%
                  </div>
                </div>
                <div className="rounded-xl border border-forest/30 bg-forest/10 p-2.5">
                  <div className="text-[10px] font-semibold uppercase text-forest">After Fixes</div>
                  <div className="mt-1 font-mono text-xl font-bold text-forest tabular-nums">
                    {Math.round((cf?.simulated_prob ?? pet.prob_long_stay) * 100)}%
                  </div>
                </div>
                <div className="rounded-xl border border-hairline bg-subtle p-2.5">
                  <div className="text-[10px] font-semibold uppercase text-ink-secondary">Risk Drop</div>
                  <div className="mt-1 font-mono text-xl font-bold text-forest tabular-nums">
                    -{Math.round(Math.max(0, cf?.risk_delta ?? 0) * 100)} pts
                  </div>
                </div>
              </div>

              {/* Modifiable Sliders */}
              <div className="space-y-3 border-t border-hairline pt-3">
                <div className="flex items-center gap-1.5 text-xs font-bold text-ink">
                  <Sliders className="h-3.5 w-3.5 text-terracotta" />
                  <span>Modifiable Listing Levers (Live API Simulation)</span>
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-ink-secondary">Target Photo Count (currently {pet.photo_amt})</span>
                    <span className="font-mono font-bold text-ink">{simPhotoAmt} photos</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="10"
                    step="1"
                    value={simPhotoAmt}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setSimPhotoAmt(v)
                      runCounterfactualScore({ simPhotoAmt: v })
                    }}
                    className="w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-ink-secondary">Lead Photo Pawpularity Quality</span>
                    <span className="font-mono font-bold text-ink">{simPawpularity} / 100</span>
                  </div>
                  <input
                    type="range"
                    min="20"
                    max="95"
                    step="1"
                    value={simPawpularity}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setSimPawpularity(v)
                      runCounterfactualScore({ simPawpularity: v })
                    }}
                    className="w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-ink-secondary">Transparent Adoption Fee (RM)</span>
                    <span className="font-mono font-bold text-ink">RM {simFee}</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="300"
                    step="10"
                    value={simFee}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setSimFee(v)
                      runCounterfactualScore({ simFee: v })
                    }}
                    className="w-full"
                  />
                </div>

                <div className="grid grid-cols-1 gap-2 pt-1">
                  <label className="flex items-center gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={simStoryCta}
                      onChange={(e) => {
                        setSimStoryCta(e.target.checked)
                        runCounterfactualScore({ simStoryCta: e.target.checked })
                      }}
                      className="rounded accent-forest"
                    />
                    <span>Add complete EN/BM personality story &amp; WhatsApp CTA</span>
                  </label>
                  <label className="flex items-center gap-2 rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={simResolveMed}
                      onChange={(e) => {
                        setSimResolveMed(e.target.checked)
                        runCounterfactualScore({ simResolveMed: e.target.checked })
                      }}
                      className="rounded accent-forest"
                    />
                    <span>Resolve &ldquo;Not Sure&rdquo; vet fields via RM 25 checkup</span>
                  </label>
                </div>
              </div>

              {/* Simpson's Paradox Guard Notice */}
              <div className="rounded-xl border border-hairline bg-subtle/70 p-3 text-[11px] leading-relaxed text-ink-secondary">
                <div className="mb-1 flex items-center gap-1.5 font-bold text-ink">
                  <Info className="h-3.5 w-3.5 text-terracotta" />
                  <span>Age–Sterilization Simpson&rsquo;s Paradox Guard</span>
                </div>
                {cf?.simpsons_paradox_note}
              </div>
            </div>

            {/* Exact TreeSHAP Risk Waterfall */}
            <div className="editorial-card p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-serif text-base font-bold text-ink">TreeSHAP Risk Attribution</h3>
                <span className="text-[11px] text-ink-secondary">log-odds impact</span>
              </div>
              <div className="space-y-2">
                {shapList.slice(0, 7).map((item) => {
                  const pctWidth = Math.min(100, Math.round((Math.abs(item.shap_value) / maxAbsShap) * 100))
                  const pushesRiskUp = item.shap_value > 0
                  return (
                    <div key={item.feature} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="flex items-center gap-1.5 font-medium text-ink">
                          {item.group === 'immutable' ? (
                            <Lock className="h-3 w-3 text-ink-secondary shrink-0" />
                          ) : (
                            <Sliders className="h-3 w-3 text-forest shrink-0" />
                          )}
                          <span className="truncate max-w-[165px]">{item.label}</span>
                        </span>
                        <span
                          className={`font-mono font-semibold tabular-nums ${
                            pushesRiskUp ? 'text-urgent' : 'text-forest'
                          }`}
                        >
                          {pushesRiskUp ? '+' : ''}
                          {item.shap_value.toFixed(2)}
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-subtle overflow-hidden">
                        <div
                          className={`h-full rounded-full ${pushesRiskUp ? 'bg-urgent/80' : 'bg-forest/80'}`}
                          style={{ width: `${Math.max(4, pctWidth)}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>

            {/* EN / Bahasa Melayu Shareable Donation Card Exporter */}
            <div className="editorial-card p-5 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-serif text-base font-bold text-ink">Shareable Donation Card</h3>
                <div className="inline-flex rounded-lg border border-hairline bg-canvas p-0.5 text-xs font-semibold">
                  <button
                    type="button"
                    onClick={() => setCardLang('en')}
                    className={`rounded-md px-2.5 py-1 ${cardLang === 'en' ? 'bg-ink text-white' : 'text-ink-secondary'}`}
                  >
                    EN
                  </button>
                  <button
                    type="button"
                    onClick={() => setCardLang('bm')}
                    className={`rounded-md px-2.5 py-1 ${cardLang === 'bm' ? 'bg-ink text-white' : 'text-ink-secondary'}`}
                  >
                    BM
                  </button>
                </div>
              </div>

              <div className="rounded-xl border border-hairline bg-canvas p-3.5 space-y-2">
                <div className="flex items-center gap-3">
                  <img
                    src={showEnhanced && photoResult?.enhanced_image_base64 ? photoResult.enhanced_image_base64 : photoPreviewUrl || pet.image_url}
                    alt={pet.name}
                    className="h-14 w-14 rounded-xl object-cover border border-hairline"
                  />
                  <div className="min-w-0">
                    <div className="text-[10px] font-bold uppercase tracking-wide text-urgent">
                      {cardLang === 'bm' ? 'KEUTAMAAN TINGGI' : 'INVISIBLE PET ALERT'} ·{' '}
                      {Math.round((liveScore?.prob_long_stay ?? pet.prob_long_stay) * 100)}%
                    </div>
                    <div className="truncate font-serif text-sm font-bold text-ink">
                      {cardLang === 'bm'
                        ? copyResult?.headline_bm || `Bantu ${pet.name} Ditemui Hari Ini`
                        : copyResult?.headline_en || `Help ${pet.name} Leave the Shelter`}
                    </div>
                    <div className="text-[11px] text-ink-secondary">
                      RM {(liveScore?.est_monthly_care_rm ?? pet.est_monthly_care_rm).toFixed(0)}/mo care · {pet.state_name}
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={exporting}
                  onClick={() => handleExportCard('png')}
                  className="btn-primary py-2 text-xs"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export PNG
                </button>
                <button
                  type="button"
                  disabled={exporting}
                  onClick={() => handleExportCard('svg')}
                  className="btn-secondary py-2 text-xs"
                >
                  <ImageIcon className="h-3.5 w-3.5" />
                  Export SVG
                </button>
              </div>
              <button
                type="button"
                onClick={() => navigate(`/donate?pet=${pet.pet_id}`)}
                className="btn-trust w-full py-2 text-xs"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Sponsor {pet.name}&rsquo;s Itemized Milestones
              </button>
            </div>
          </div>
        </div>
      ) : null}

      {/* Optional BYOK LLM Copy Polish Modal */}
      {byokOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/50 p-4 backdrop-blur-sm">
          <div className="editorial-card w-full max-w-lg p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="font-serif text-xl font-bold text-ink">Bilingual Copy Polish ($0 Default / Optional BYOK)</h3>
                <p className="text-xs text-ink-secondary">
                  Core ML scoring never requires an LLM. Generate free ML-grounded EN/BM copy, or optionally pass your own key.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setByokOpen(false)}
                className="rounded-lg p-1 text-ink-secondary hover:bg-subtle"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <div className="rounded-xl border border-forest/25 bg-forest/10 p-3.5 flex items-center justify-between gap-3">
              <div className="text-xs text-ink">
                <strong className="text-forest">Zero-Cost Local ML Template ($0.00):</strong> Uses live risk &amp;
                milestone signals with no external API calls.
              </div>
              <button
                type="button"
                disabled={polishing}
                onClick={() => handlePolishCopy(false).then(() => setByokOpen(false))}
                className="btn-trust shrink-0 py-1.5 px-3 text-xs"
              >
                Generate Free
              </button>
            </div>

            <div className="border-t border-hairline pt-3 space-y-3">
              <div className="text-xs font-bold uppercase tracking-wide text-ink-secondary">
                Optional Bring-Your-Own-Key (Never Stored or Logged)
              </div>
              <input
                type="password"
                value={byokKey}
                onChange={(e) => setByokKey(e.target.value)}
                placeholder="sk-... (optional OpenAI-compatible API key)"
                className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
              />
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  value={byokBaseUrl}
                  onChange={(e) => setByokBaseUrl(e.target.value)}
                  placeholder="Base URL"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
                />
                <input
                  type="text"
                  value={byokModel}
                  onChange={(e) => setByokModel(e.target.value)}
                  placeholder="Model (e.g. gpt-4o-mini)"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
                />
              </div>
              <div className="flex justify-end gap-2">
                <button type="button" onClick={() => setByokOpen(false)} className="btn-secondary text-xs">
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={polishing || !byokKey.trim()}
                  onClick={() => handlePolishCopy(true)}
                  className="btn-primary text-xs"
                >
                  {polishing ? 'Polishing...' : 'Polish with BYOK'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
