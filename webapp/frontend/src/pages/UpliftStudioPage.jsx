import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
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

const BYOK_PROVIDERS = [
  { id: 'openai', label: 'OpenAI (api.openai.com)', defaultModel: 'gpt-4o-mini' },
  { id: 'openrouter', label: 'OpenRouter (openrouter.ai)', defaultModel: 'openai/gpt-4o-mini' },
  { id: 'groq', label: 'Groq (api.groq.com)', defaultModel: 'llama-3.1-8b-instant' },
  { id: 'deepseek', label: 'DeepSeek (api.deepseek.com)', defaultModel: 'deepseek-chat' },
  { id: 'gemini_openai', label: 'Google Gemini (generativelanguage.googleapis.com)', defaultModel: 'gemini-2.0-flash' },
]

export default function UpliftStudioPage({ initialPetId, navigate }) {
  const [featuredPets, setFeaturedPets] = useState([])
  const [petDetail, setPetDetail] = useState(null)
  const [loadingPet, setLoadingPet] = useState(true)
  const [error, setError] = useState('')

  // Editable modifiable listing controls (initialized to pet's actual current state)
  const [simPhotoAmt, setSimPhotoAmt] = useState(1)
  const [simPawpularity, setSimPawpularity] = useState(40)
  const [simResolveMed, setSimResolveMed] = useState(false)
  const [simStoryCta, setSimStoryCta] = useState(false)
  const [simFee, setSimFee] = useState(0)
  const [descriptionDraft, setDescriptionDraft] = useState('')

  // Single live baseline & live simulation response from POST /api/score/pet (P0-5 & P0-7)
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

  // Share card & strictly allowlisted BYOK copy polish (P0-1)
  const [cardLang, setCardLang] = useState('en')
  const [copyResult, setCopyResult] = useState(null)
  const [byokOpen, setByokOpen] = useState(false)
  const [byokProvider, setByokProvider] = useState('openai')
  const [byokKey, setByokKey] = useState('')
  const [byokModel, setByokModel] = useState('gpt-4o-mini')
  const [polishing, setPolishing] = useState(false)
  const [exporting, setExporting] = useState(false)

  const buildVisionOverrides = useCallback((pr, useEnhanced) => {
    if (!pr) return {}
    const diagFeats =
      useEnhanced && pr.enhanced_diagnostics_features
        ? pr.enhanced_diagnostics_features
        : pr.diagnostics_features || {}
    const cv = useEnhanced && pr.enhanced_cv_metrics ? pr.enhanced_cv_metrics : pr.cv_metrics || {}
    const paw =
      useEnhanced && pr.enhanced_pawpularity_score != null
        ? pr.enhanced_pawpularity_score
        : pr.pawpularity_score
    return {
      pawpularity_score: paw,
      ...diagFeats,
      photo_cv_sharpness: cv.photo_cv_sharpness,
      photo_cv_brightness: cv.photo_cv_brightness,
      photo_cv_contrast: cv.photo_cv_contrast,
      photo_cv_saturation: cv.photo_cv_saturation,
      photo_cv_aspect_ratio: cv.photo_cv_aspect_ratio,
      photo_cv_edge_density: cv.photo_cv_edge_density,
    }
  }, [])

  const loadPet = useCallback(async (petId) => {
    setLoadingPet(true)
    setError('')
    setPhotoError('')
    setUploadedFile(null)
    setShowEnhanced(false)
    setCopyResult(null)
    setLiveScore(null)
    try {
      const det = await api.getPetDetail(petId)
      setPetDetail(det)
      const p = det.pet
      const initPhoto = p.photo_amt
      const initPaw = Math.round(p.pawpularity_score ?? 37)
      const initFee = Math.round(p.fee)

      setDescriptionDraft(p.description || '')
      setSimPhotoAmt(initPhoto)
      setSimPawpularity(initPaw)
      setSimFee(initFee)
      setSimResolveMed(false)
      setSimStoryCta(false)
      setPhotoPreviewUrl(p.image_url)

      // Compute ONE genuine live baseline via POST /api/score/pet hydrated by pet_id (P0-4, P0-5, P0-7)
      const baseline = await api.scorePet({
        pet_id: p.pet_id,
        sim_photo_amt: initPhoto,
        sim_pawpularity_score: p.photo_amt > 0 ? initPaw : null,
        sim_resolve_unknown_medical: false,
        sim_add_story_and_cta: false,
        sim_fee: initFee,
      })
      setLiveScore(baseline)

      if (p.has_image) {
        setScoringPhoto(true)
        api
          .scorePhoto({ samplePetId: p.pet_id, excludePetId: p.pet_id, autoEnhance: false })
          .then((pr) => {
            setPhotoResult(pr)
            setSimPawpularity(Math.round(pr.pawpularity_score))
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

  const runCounterfactualScore = useCallback(
    async (overrides = {}) => {
      if (!petDetail?.pet) return
      const p = petDetail.pet
      setScoringPet(true)
      try {
        const useEnh = overrides.showEnhanced ?? showEnhanced
        const pr = overrides.photoResult !== undefined ? overrides.photoResult : photoResult
        const visionPayload = overrides.includeVisionOverrides ? buildVisionOverrides(pr, useEnh) : {}

        const targetPhotos = overrides.simPhotoAmt ?? simPhotoAmt
        const targetPaw = overrides.simPawpularity ?? simPawpularity

        // Hydrate all 87 features server-side by pet_id and pass strictly isolated slider levers (P0-4 & P0-5)
        const res = await api.scorePet({
          pet_id: p.pet_id,
          description: overrides.description ?? descriptionDraft,
          ...visionPayload,
          sim_photo_amt: targetPhotos,
          sim_pawpularity_score: targetPhotos > 0 ? targetPaw : null,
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
      showEnhanced,
      buildVisionOverrides,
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
    setPhotoPreviewUrl(URL.createObjectURL(file))

    setScoringPhoto(true)
    try {
      const res = await api.scorePhoto({
        file,
        excludePetId: petDetail?.pet?.pet_id || null,
        autoEnhance: false,
      })
      setPhotoResult(res)
      const nextPaw = Math.round(res.pawpularity_score)
      const nextPhotos = Math.max(1, simPhotoAmt)
      setSimPawpularity(nextPaw)
      setSimPhotoAmt(nextPhotos)
      await runCounterfactualScore({
        photoResult: res,
        showEnhanced: false,
        includeVisionOverrides: true,
        simPhotoAmt: nextPhotos,
        simPawpularity: nextPaw,
      })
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
        excludePetId: petDetail?.pet?.pet_id || null,
        autoEnhance: true,
      })
      setPhotoResult(res)
      setShowEnhanced(true)
      if (res.enhanced_pawpularity_score != null) {
        const enhPaw = Math.round(res.enhanced_pawpularity_score)
        setSimPawpularity(enhPaw)
        await runCounterfactualScore({
          photoResult: res,
          showEnhanced: true,
          includeVisionOverrides: true,
          simPawpularity: enhPaw,
        })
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
        provider: useByok ? byokProvider : null,
        api_key: useByok ? byokKey : null,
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
        upliftPct: Math.round(Math.max(0, cf?.risk_delta ?? p.modifiable_uplift_potential) * 100),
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
  const signedChangePts = cf ? Number(cf.signed_change_pts) : 0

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
              <div className="text-right shrink-0 space-y-1">
                <span className="block rounded-full bg-subtle px-2.5 py-0.5 font-mono text-[11px] font-semibold text-ink-secondary">
                  ID {pet.pet_id}
                </span>
                <span
                  className="block font-mono text-[10px] text-ink-secondary"
                  title="Precomputed 5-Fold Out-Of-Fold Risk from shelter_catalog.parquet"
                >
                  Catalog OOF: {(pet.prob_long_stay * 100).toFixed(1)}%
                </span>
              </div>
            </div>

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

            {/* Listing Description + Allowlisted BYOK Polish */}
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
                live Photo Clinic diagnostics, or simulate adding photos in the isolated counterfactual panel.
              </div>
            )}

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

            {photoResult?.diagnostics && (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between text-xs font-bold text-ink">
                  <span>12 Photo Diagnostics</span>
                  <span className="font-mono text-[11px] font-normal text-ink-secondary">
                    Sharp {Number((showEnhanced && photoResult.enhanced_cv_metrics ? photoResult.enhanced_cv_metrics : photoResult.cv_metrics)?.photo_cv_sharpness || 0).toFixed(2)} · Light{' '}
                    {Number((showEnhanced && photoResult.enhanced_cv_metrics ? photoResult.enhanced_cv_metrics : photoResult.cv_metrics)?.photo_cv_brightness || 0).toFixed(2)}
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
                      <div key={d.name} title={d.tip} className={`rounded-xl border px-2.5 py-2 text-xs ${pillCls}`}>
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

          {/* COLUMN 3: Single Live Baseline Counterfactuals + TreeSHAP + Share Card */}
          <div className="space-y-5 lg:col-span-4">
            <div className="editorial-card p-5 space-y-4">
              <div className="flex items-center justify-between">
                <h2 className="font-serif text-lg font-bold text-ink">Constrained Counterfactual Uplift</h2>
                <span className="rounded-full bg-subtle px-2.5 py-0.5 font-mono text-[11px] text-ink-secondary tabular-nums">
                  {liveScore?.latency_ms != null ? `${liveScore.latency_ms} ms` : 'Measuring...'}
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5 text-center">
                <div className="rounded-xl border border-hairline bg-canvas p-2.5">
                  <div className="text-[10px] font-semibold uppercase text-ink-secondary">Live Baseline</div>
                  <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
                    {cf ? `${(cf.baseline_prob * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div className="rounded-xl border border-hairline bg-subtle p-2.5">
                  <div className="text-[10px] font-semibold uppercase text-ink-secondary">Simulated</div>
                  <div className="mt-1 font-mono text-xl font-bold text-ink tabular-nums">
                    {cf ? `${(cf.simulated_prob * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
                <div
                  className={`rounded-xl border p-2.5 ${
                    signedChangePts < -0.05
                      ? 'border-forest/30 bg-forest/10'
                      : signedChangePts > 0.05
                      ? 'border-urgent/30 bg-urgent/10'
                      : 'border-hairline bg-canvas'
                  }`}
                >
                  <div className="text-[10px] font-semibold uppercase text-ink-secondary">Signed Change</div>
                  <div
                    className={`mt-1 font-mono text-xl font-bold tabular-nums ${
                      signedChangePts < -0.05
                        ? 'text-forest'
                        : signedChangePts > 0.05
                        ? 'text-urgent'
                        : 'text-ink-secondary'
                    }`}
                  >
                    {signedChangePts > 0 ? `+${signedChangePts.toFixed(1)}` : signedChangePts.toFixed(1)} pts
                  </div>
                </div>
              </div>

              {/* Isolated Modifiable Sliders */}
              <div className="space-y-3 border-t border-hairline pt-3">
                <div className="flex items-center justify-between text-xs font-bold text-ink">
                  <span className="inline-flex items-center gap-1.5">
                    <Sliders className="h-3.5 w-3.5 text-terracotta" />
                    <span>Isolated Modifiable Levers</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      const optPhotos = Math.max(pet.photo_amt, 6)
                      const optPaw = Math.max(Math.round(photoResult?.pawpularity_score ?? pet.pawpularity_score ?? 40), 68)
                      setSimPhotoAmt(optPhotos)
                      setSimPawpularity(optPaw)
                      setSimStoryCta(true)
                      setSimResolveMed(true)
                      runCounterfactualScore({
                        simPhotoAmt: optPhotos,
                        simPawpularity: optPaw,
                        simStoryCta: true,
                        simResolveMed: true,
                      })
                    }}
                    className="text-[11px] font-semibold text-forest hover:underline"
                  >
                    Apply Recommended Fixes
                  </button>
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-ink-secondary">Target Photo Count (baseline {pet.photo_amt})</span>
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
                    <span className="font-mono font-bold text-ink">
                      {simPhotoAmt > 0 ? `${simPawpularity} / 100` : 'N/A (0 photos)'}
                    </span>
                  </div>
                  <input
                    type="range"
                    min="20"
                    max="95"
                    step="1"
                    disabled={simPhotoAmt <= 0}
                    value={simPawpularity}
                    onChange={(e) => {
                      const v = Number(e.target.value)
                      setSimPawpularity(v)
                      runCounterfactualScore({ simPawpularity: v })
                    }}
                    className="w-full disabled:opacity-40"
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
                    <span>Simulate complete EN/BM personality story &amp; WhatsApp CTA</span>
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
                    <span>Simulate confirming &ldquo;Not Sure&rdquo; vet fields</span>
                  </label>
                </div>
              </div>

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

      {/* Strictly Allowlisted BYOK LLM Copy Polish Modal (SSRF-Proof — P0-1) */}
      {byokOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/50 p-4 backdrop-blur-sm">
          <div className="editorial-card w-full max-w-lg p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="font-serif text-xl font-bold text-ink">Bilingual Copy Polish ($0 Default / Allowlisted BYOK)</h3>
                <p className="text-xs text-ink-secondary">
                  Core ML scoring never requires an LLM. Generate free ML-grounded EN/BM copy, or choose an allowlisted HTTPS provider.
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
                milestone signals with zero external network calls.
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
                Optional Bring-Your-Own-Key (Fixed HTTPS Provider Allowlist · Key Never Saved)
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <select
                  value={byokProvider}
                  onChange={(e) => {
                    const nextId = e.target.value
                    setByokProvider(nextId)
                    const found = BYOK_PROVIDERS.find((x) => x.id === nextId)
                    if (found) setByokModel(found.defaultModel)
                  }}
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
                >
                  {BYOK_PROVIDERS.map((pr) => (
                    <option key={pr.id} value={pr.id}>
                      {pr.label}
                    </option>
                  ))}
                </select>
                <input
                  type="text"
                  value={byokModel}
                  onChange={(e) => setByokModel(e.target.value)}
                  placeholder="Model name"
                  className="rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
                />
              </div>
              <input
                type="password"
                value={byokKey}
                onChange={(e) => setByokKey(e.target.value)}
                placeholder="Paste your provider API key (sent directly over HTTPS, never stored)"
                className="w-full rounded-xl border border-hairline bg-canvas px-3 py-2 text-xs text-ink"
              />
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
                  {polishing ? 'Polishing...' : 'Polish with Allowlisted Provider'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
