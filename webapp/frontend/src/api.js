/**
 * FurFund Studio REST API client (same-origin with FastAPI backend, strict 10s SLA timeout).
 */

async function requestJson(url, options = {}) {
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), options.timeoutMs || 10000)
  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
    })
    const text = await res.text()
    let data = null
    try {
      data = text ? JSON.parse(text) : null
    } catch {
      data = { detail: text || `HTTP ${res.status}` }
    }
    if (!res.ok) {
      const msg = (data && (data.detail || data.message)) || `Request failed (${res.status})`
      throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
    }
    return data
  } catch (err) {
    if (err.name === 'AbortError') {
      throw new Error('Request timed out (>10s). Please try again.')
    }
    throw err
  } finally {
    clearTimeout(timeout)
  }
}

export const api = {
  getHealth() {
    return requestJson('/health')
  },
  getRescuers(limit = 20) {
    return requestJson(`/api/catalog/rescuers?limit=${limit}`)
  },
  getPets(params = {}) {
    const qs = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '' && v !== 'all') {
        qs.set(k, String(v))
      }
    })
    return requestJson(`/api/catalog/pets?${qs.toString()}`)
  },
  getPetDetail(petId, careMultiplier = 1.0) {
    return requestJson(`/api/catalog/pets/${encodeURIComponent(petId)}?care_multiplier=${careMultiplier}`)
  },
  scorePet(payload) {
    return requestJson('/api/score/pet', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    })
  },
  scorePhoto({ file = null, samplePetId = null, excludePetId = null, autoEnhance = false }) {
    const fd = new FormData()
    if (file) {
      fd.append('file', file)
    } else if (samplePetId) {
      fd.append('sample_pet_id', samplePetId)
    }
    if (excludePetId) {
      fd.append('exclude_pet_id', excludePetId)
    }
    fd.append('auto_enhance', autoEnhance ? 'true' : 'false')
    return requestJson('/api/score/photo', {
      method: 'POST',
      body: fd,
      timeoutMs: 10000,
    })
  },
  polishCopy(payload) {
    return requestJson('/api/copy/polish', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    })
  },
  getCampaigns(limit = 30) {
    return requestJson(`/api/campaigns?limit=${limit}`)
  },
  createPledge(payload) {
    return requestJson('/api/campaigns/pledge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    })
  },
  getEconomics() {
    return requestJson('/api/metrics/economics')
  },
}
