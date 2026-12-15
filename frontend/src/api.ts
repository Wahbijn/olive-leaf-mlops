/** Appels à l'API FastAPI. */
import type { Classe, Prediction, RagReponse, ReponseChaine, Sante } from './types'
import type { Lang } from './i18n'                                       // RAG

export const API_URL = (import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '')

/** Type d'erreur → permet d'afficher un message humain traduit. */
export type ErreurType = 'invalide' | 'trop_lourde' | 'indisponible' | 'injoignable' | 'inconnue'

export class ApiError extends Error {
  constructor(public type: ErreurType, public detail?: string) {
    super(detail ?? type)
  }
}

const DELAI_MS = 90_000 // le calcul Grad-CAM peut être long sur CPU

async function appeler(url: string, init?: RequestInit): Promise<Response> {
  const ctrl = new AbortController()
  const minuteur = setTimeout(() => ctrl.abort(), DELAI_MS)
  try {
    return await fetch(url, { ...init, signal: ctrl.signal })
  } catch {
    // Réseau coupé, API éteinte, CORS ou délai dépassé
    throw new ApiError('injoignable')
  } finally {
    clearTimeout(minuteur)
  }
}

export async function lireSante(): Promise<Sante> {
  const rep = await appeler(`${API_URL}/health`)
  if (!rep.ok) throw new ApiError('injoignable')
  return rep.json()
}

/** Analyse complète : image préparée, classification, Grad-CAM, version du modèle, temps. */
export async function predire(fichier: Blob, nom: string): Promise<ReponseChaine> {
  const form = new FormData()
  form.append('fichier', fichier, nom)
  const rep = await appeler(`${API_URL}/predict?heatmap=true`, { method: 'POST', body: form })
  if (rep.ok) return rep.json()

  let detail: string | undefined
  try {
    detail = (await rep.json()).detail
  } catch {
    /* corps non JSON : on ignore */
  }
  if (rep.status === 400) throw new ApiError('invalide', detail)
  if (rep.status === 413) throw new ApiError('trop_lourde', detail)
  if (rep.status === 503) throw new ApiError('indisponible', detail)
  throw new ApiError('inconnue', detail)
}

/** Vue « diagnostic » (ResultCard, HeatmapCompare) construite à partir de la chaîne complète. */
export function versPrediction(c: ReponseChaine): Prediction {
  const k = c.classification
  return {
    classe: k.classe,
    classe_predite: k.classe_predite,
    confiance: k.confiance,
    incertain: k.incertain,
    probabilites: k.probabilites,
    seuil_confiance: k.seuil,
    heatmap_base64: c.heatmap,
  }
}

// ---------- RAG : assistant agronomique ----------

/** L'assistant est-il prêt côté serveur (index construit, modèle chargé) ? */
export async function ragPret(): Promise<boolean> {
  try {
    const rep = await appeler(`${API_URL}/rag/health`)
    return rep.ok && (await rep.json()).pret === true
  } catch {
    return false
  }
}

export async function poserQuestion(
  question: string,
  classe: Classe | null,
  confiance: number | null,
  langue: Lang,
): Promise<RagReponse> {
  const rep = await appeler(`${API_URL}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, classe, confiance, langue }),
  })
  if (rep.ok) return rep.json()
  if (rep.status === 503) throw new ApiError('indisponible')
  throw new ApiError('inconnue')
}