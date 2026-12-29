/**
 * Client-side SVG & PNG exporter for EN / Bahasa Melayu Donation Cards and Glow-Up Collectible Cards.
 */

function escapeXml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

function wrapLines(text, maxChars = 44, maxLines = 3) {
  const words = String(text || '').trim().split(/\s+/)
  const lines = []
  let cur = ''
  for (const w of words) {
    if ((cur + ' ' + w).trim().length <= maxChars) {
      cur = (cur + ' ' + w).trim()
    } else {
      if (cur) lines.push(cur)
      cur = w
      if (lines.length >= maxLines - 1) break
    }
  }
  if (cur && lines.length < maxLines) lines.push(cur)
  return lines
}

async function imageUrlToDataUri(url) {
  if (!url) return ''
  if (url.startsWith('data:')) return url
  try {
    const res = await fetch(url)
    const blob = await res.blob()
    return await new Promise((resolve) => {
      const reader = new FileReader()
      reader.onloadend = () => resolve(String(reader.result || ''))
      reader.onerror = () => resolve('')
      reader.readAsDataURL(blob)
    })
  } catch {
    return ''
  }
}

export async function buildDonationCardSvg({
  petName,
  breedName,
  stateName,
  ageMonths,
  riskPct,
  riskDeltaPts = 0,
  monthlyRm,
  imageUrl,
  lang = 'en',
  customHeadline = '',
  customCaption = '',
}) {
  const dataUri = await imageUrlToDataUri(imageUrl)
  const isBm = lang === 'bm'
  const headline =
    customHeadline ||
    (isBm
      ? `Bantu ${petName} Ditemui Hari Ini`
      : `Help ${petName} Leave the Shelter`)
  const subcopy =
    customCaption ||
    (isBm
      ? `${breedName} · ${ageMonths} bln · ${stateName}. Risiko tinggal lama ${riskPct}%. Taja RM 25 untuk rawatan & makanan.`
      : `${breedName} · ${ageMonths} mo · ${stateName}. Calibrated ${riskPct}% long-stay risk. Sponsor RM 25 for verified shelter care.`)
  const cta = isBm
    ? 'Taja RM 25 di FurFund Studio · PetFinder.my'
    : 'Sponsor RM 25 on FurFund Studio · PetFinder.my'

  const lines = wrapLines(subcopy, 48, 3)
  const deltaNum = Number.isFinite(Number(riskDeltaPts)) ? Number(riskDeltaPts) : 0
  let deltaBg = '#FAF7F2'
  let deltaBorder = '#E5DDD0'
  let deltaInk = '#57605A'
  let deltaLabel = isBm ? 'PERUBAHAN SIMULASI' : 'SIMULATED CHANGE'
  let deltaText = '0.0 pts'
  if (deltaNum > 0.05) {
    deltaBg = '#EEF7F3'
    deltaBorder = '#C5E1D5'
    deltaInk = '#1F6F54'
    deltaLabel = isBm ? 'POTENSI TURUN RISIKO' : 'LISTING UPLIFT'
    deltaText = `-${deltaNum.toFixed(1)} pts`
  } else if (deltaNum < -0.05) {
    deltaBg = '#FBEAE4'
    deltaBorder = '#E8B8A6'
    deltaInk = '#B83227'
    deltaLabel = isBm ? 'RISIKO MENINGKAT' : 'SIMULATED RISK CHANGE'
    deltaText = `+${Math.abs(deltaNum).toFixed(1)} pts`
  }

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="900" height="520" viewBox="0 0 900 520">
  <defs>
    <clipPath id="photoClip">
      <rect x="36" y="42" width="340" height="436" rx="22"/>
    </clipPath>
  </defs>
  <rect width="900" height="520" rx="28" fill="#FAF7F2"/>
  <rect x="12" y="12" width="876" height="496" rx="24" fill="#FFFFFF" stroke="#E5DDD0" stroke-width="2"/>

  <rect x="36" y="42" width="340" height="436" rx="22" fill="#F3EDE3"/>
  ${
    dataUri
      ? `<image href="${dataUri}" x="36" y="42" width="340" height="436" preserveAspectRatio="xMidYMid slice" clip-path="url(#photoClip)"/>`
      : ''
  }

  <rect x="408" y="46" width="212" height="32" rx="16" fill="#FBEAE4" stroke="#E8B8A6"/>
  <text x="514" y="67" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#B83227">
    ${isBm ? 'KEUTAMAAN TINGGI' : 'INVISIBLE PET ALERT'} · ${riskPct}%
  </text>

  <text x="408" y="124" font-family="Georgia, serif" font-size="34" font-weight="700" fill="#1F2421">${escapeXml(headline.slice(0, 34))}</text>
  <text x="408" y="156" font-family="system-ui, sans-serif" font-size="16" font-weight="600" fill="#57605A">${escapeXml(breedName)} · ${ageMonths} ${isBm ? 'bulan' : 'months'} · ${escapeXml(stateName)}</text>

  ${lines
    .map(
      (ln, idx) =>
        `<text x="408" y="${198 + idx * 26}" font-family="system-ui, sans-serif" font-size="16" fill="#1F2421">${escapeXml(ln)}</text>`
    )
    .join('\n  ')}

  <rect x="408" y="294" width="215" height="84" rx="16" fill="#FAF7F2" stroke="#E5DDD0"/>
  <text x="426" y="322" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#57605A">${isBm ? 'KOS JAGAAN / BULAN' : 'MONTHLY CARE COST'}</text>
  <text x="426" y="358" font-family="monospace" font-size="26" font-weight="700" fill="#1F2421">RM ${Number(monthlyRm || 180).toFixed(0)}</text>

  <rect x="640" y="294" width="215" height="84" rx="16" fill="${deltaBg}" stroke="${deltaBorder}"/>
  <text x="658" y="322" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="${deltaInk}">${deltaLabel}</text>
  <text x="658" y="358" font-family="monospace" font-size="26" font-weight="700" fill="${deltaInk}">${deltaText}</text>

  <rect x="408" y="406" width="448" height="62" rx="16" fill="#C85A32"/>
  <text x="632" y="443" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#FFFFFF">${escapeXml(cta)}</text>
</svg>`
}

export async function buildGlowUpCardSvg({
  petLabel = 'My Companion',
  pawpularityScore = 72,
  tierLabel = 'Golden Spotlight',
  imageUrl = '',
  twinName = '',
  donorReceiptId = '',
}) {
  const dataUri = await imageUrlToDataUri(imageUrl)
  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="640" height="820" viewBox="0 0 640 820">
  <defs>
    <clipPath id="glowClip">
      <rect x="44" y="96" width="552" height="440" rx="22"/>
    </clipPath>
  </defs>
  <rect width="640" height="820" rx="30" fill="#FAF7F2"/>
  <rect x="16" y="16" width="608" height="788" rx="24" fill="#FFFFFF" stroke="#C85A32" stroke-width="3"/>

  <text x="44" y="64" font-family="Georgia, serif" font-size="24" font-weight="700" fill="#1F2421">FurFund Glow-Up Collectible</text>
  <rect x="444" y="38" width="152" height="36" rx="18" fill="#1F6F54"/>
  <text x="520" y="61" text-anchor="middle" font-family="monospace" font-size="16" font-weight="700" fill="#FFFFFF">SCORE ${Number(pawpularityScore).toFixed(1)}</text>

  <rect x="44" y="96" width="552" height="440" rx="22" fill="#F3EDE3"/>
  ${
    dataUri
      ? `<image href="${dataUri}" x="44" y="96" width="552" height="440" preserveAspectRatio="xMidYMid slice" clip-path="url(#glowClip)"/>`
      : ''
  }

  <text x="44" y="586" font-family="Georgia, serif" font-size="34" font-weight="700" fill="#1F2421">${escapeXml(petLabel)}</text>
  <text x="44" y="618" font-family="system-ui, sans-serif" font-size="16" font-weight="600" fill="#C85A32">${escapeXml(tierLabel)} · PetFinder.my Charity Edition</text>

  <rect x="44" y="646" width="552" height="122" rx="18" fill="#FAF7F2" stroke="#E5DDD0"/>
  <text x="64" y="682" font-family="system-ui, sans-serif" font-size="14" font-weight="700" fill="#1F6F54">CHARITY IMPACT MATCH</text>
  <text x="64" y="712" font-family="system-ui, sans-serif" font-size="16" fill="#1F2421">
    ${escapeXml(twinName ? `Matched with High-Risk Shelter Twin: ${twinName}` : 'Supports Invisible Shelter Pets across Malaysia')}
  </text>
  <text x="64" y="744" font-family="monospace" font-size="13" fill="#57605A">
    ${escapeXml(donorReceiptId ? `Verified Impact Receipt: ${donorReceiptId}` : 'FurFund Studio · CPU ML · $0 GPU Overhead')}
  </text>
</svg>`
}

export function downloadSvgString(svgString, filename) {
  const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export async function downloadSvgAsPng(svgString, filename, width = 900, height = 520) {
  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' })
  const url = URL.createObjectURL(svgBlob)
  try {
    const img = await new Promise((resolve, reject) => {
      const i = new Image()
      i.onload = () => resolve(i)
      i.onerror = reject
      i.src = url
    })
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#FAF7F2'
    ctx.fillRect(0, 0, width, height)
    ctx.drawImage(img, 0, 0, width, height)
    const pngUrl = canvas.toDataURL('image/png')
    const a = document.createElement('a')
    a.href = pngUrl
    a.download = filename
    document.body.appendChild(a)
    a.click()
    a.remove()
  } finally {
    URL.revokeObjectURL(url)
  }
}
