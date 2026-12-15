/** Types partagés avec le contrat de l'API FastAPI. */

export type ClasseMaladie = 'healthy' | 'aculus' | 'peacock_spot'
export type Classe = ClasseMaladie | 'incertain'

/** Origine du modèle : fichier local (models/model_V1.pt). */
export type SourceModele = 'local'

/** Le modèle tel qu'exposé par GET /health. */
export interface ModeleSante {
  role: 'classifieur'
  nom: string
  version: string | null
  alias: string | null
  source: SourceModele
  architecture: string | null
  classes: string[]
  seuil_confiance: number | null
}

export interface Sante {
  statut: 'ok' | 'degrade'
  modele_charge: boolean
  architecture: string | null
  classes: string[]
  seuil_confiance: number | null
  erreur: string | null
  /** Classifieur : nom, version et origine */
  modeles: ModeleSante[]
}

/** Vue « diagnostic » : sous-ensemble de la chaîne, utilisé par la carte de résultat. */
export interface Prediction {
  classe: Classe
  classe_predite: ClasseMaladie
  confiance: number // 0 à 1
  incertain: boolean
  probabilites: Record<ClasseMaladie, number>
  seuil_confiance: number
  heatmap_base64: string | null
}

/** Contrat de POST /predict : préparation → classifieur → Grad-CAM (api/main.py, Analyse). */
export interface Classification {
  classe: Classe
  classe_predite: ClasseMaladie
  confiance: number // 0 à 1
  incertain: boolean
  probabilites: Record<ClasseMaladie, number>
  seuil: number // 0 à 1
}

export interface VersionModele {
  nom: string
  version: string | null
  alias: string | null
  source: SourceModele
}

export interface Versions {
  classifieur: VersionModele
}

export interface Timings {
  classification_ms: number
  total_ms: number
}

export interface ReponseChaine {
  /** PNG en base64 de l'image préparée (carrée, 224 px), celle vue par le classifieur */
  image: string
  classification: Classification
  /** Grad-CAM en base64, calculé sur l'image préparée */
  heatmap: string | null
  versions: Versions
  timings: Timings
}

/** Une analyse conservée dans l'historique de la session (en mémoire uniquement). */
export interface Analyse {
  id: number
  date: Date
  /** Photo « préparée » (carrée, 224 px, comme celle vue par le modèle) */
  photoPreparee: string
  resultat: Prediction
  /** Photo envoyée, en URL de données (étape 1 du pipeline) */
  photoOriginale?: string
  /** Chaîne complète, quand l'API la renvoie */
  chaine?: ReponseChaine
}

export const CLASSES: ClasseMaladie[] = ['healthy', 'aculus', 'peacock_spot']

/** Contrat de POST /ask (assistant RAG). */
export interface RagSource {
  numero: number
  titre: string
  url: string | null
  extrait: string
  score: number
}

export interface RagReponse {
  reponse: string
  sources: RagSource[]
  refuse: boolean
}