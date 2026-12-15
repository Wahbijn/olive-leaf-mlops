/** Assistant agronomique (RAG) : questions libres ou suggérées, réponses avec sources citées. */
import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { ApiError, poserQuestion, ragPret } from '../api'
import { QUESTIONS } from '../data/questions'
import { useI18n, type Cle } from '../i18n'
import type { Analyse, RagSource } from '../types'
import css from './Assistant.module.css'

interface Message {
  id: number
  role: 'user' | 'bot'
  texte: string
  sources?: RagSource[]
  refuse?: boolean
}

const LONGUEUR_MAX = 500 // identique à la validation de l'API

/** Les liens ne sont ouverts que s'ils sont en http(s) (jamais javascript:, data:...). */
const lienSur = (url: string | null) => (url && /^https?:\/\//i.test(url) ? url : null)

/** Gras (**x**) et italique (*x*) -> éléments React ; tout le reste est du texte, échappé par React. */
function enLigne(texte: string): ReactNode[] {
  return texte
    .split(/(\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*)/g)
    .filter((m) => m !== '')
    .map((m, i) => {
      if (/^\*\*.+\*\*$/.test(m)) return <strong key={i}>{m.slice(2, -2)}</strong>
      if (/^\*[^*]+\*$/.test(m)) return <em key={i}>{m.slice(1, -1)}</em>
      return m.replace(/\*\*|`/g, '') // marqueurs orphelins : jamais affichés bruts
    })
}

const PUCE = /^\s*[-*•]\s+(.*)$/
const NUMERO = /^\s*(\d+)[.)]\s+(.*)$/
const TITRE = /^\s*#{1,6}\s+(.*)$/

/** Réponse de l'assistant : paragraphes, listes à puces ou numérotées, titres et gras (sous-ensemble de Markdown). */
function TexteRiche({ texte }: { texte: string }) {
  const blocs: ReactNode[] = []
  let paragraphe: string[] = []
  let liste: { ordonnee: boolean; items: { numero?: number; texte: string }[] } | null = null

  const fermer = () => {
    if (paragraphe.length > 0) {
      const lignes = paragraphe
      blocs.push(
        <p key={blocs.length} dir="auto">
          {lignes.map((l, i) => <span key={i}>{i > 0 && <br />}{enLigne(l)}</span>)}
        </p>,
      )
      paragraphe = []
    }
    if (liste) {
      const { ordonnee, items } = liste
      const contenu = items.map((it, i) => <li key={i} value={it.numero} dir="auto">{enLigne(it.texte)}</li>)
      blocs.push(ordonnee ? <ol key={blocs.length}>{contenu}</ol> : <ul key={blocs.length}>{contenu}</ul>)
      liste = null
    }
  }

  for (const ligne of texte.split('\n')) {
    const puce = PUCE.exec(ligne)
    const numero = NUMERO.exec(ligne)
    const titre = TITRE.exec(ligne)
    if (puce || numero) {
      const ordonnee = !puce
      if (paragraphe.length > 0 || (liste && liste.ordonnee !== ordonnee)) fermer()
      liste ??= { ordonnee, items: [] }
      liste.items.push(puce ? { texte: puce[1] } : { numero: Number(numero![1]), texte: numero![2] })
    } else if (titre) {
      fermer()
      blocs.push(<p key={blocs.length} dir="auto"><strong>{enLigne(titre[1].replace(/\*\*/g, ''))}</strong></p>)
    } else if (ligne.trim() === '') {
      if (!liste) fermer() // une ligne vide entre deux éléments d'une même liste ne la coupe pas
      else if (paragraphe.length > 0) fermer()
    } else if (liste && /^\s{2,}\S/.test(ligne)) {
      liste.items[liste.items.length - 1].texte += ' ' + ligne.trim() // suite indentée d'un élément de liste
    } else {
      if (liste) fermer()
      paragraphe.push(ligne.trim())
    }
  }
  fermer()
  return <div className={css.riche}>{blocs}</div>
}

export default function Assistant({ analyse }: { analyse: Analyse }) {
  const { t, lang } = useI18n()
  const [pret, setPret] = useState<boolean | null>(null) // null = vérification en cours
  const [messages, setMessages] = useState<Message[]>([])
  const [saisie, setSaisie] = useState('')
  const [enCours, setEnCours] = useState(false)
  const [erreurCle, setErreurCle] = useState<Cle | null>(null)
  const compteur = useRef(0)
  const liste = useRef<HTMLDivElement>(null)

  const { classe, confiance } = analyse.resultat
  const suggestions = QUESTIONS[classe][lang]

  useEffect(() => {
    let actif = true
    ragPret().then((ok) => actif && setPret(ok))
    return () => { actif = false }
  }, [])

  // Fait défiler la conversation vers le dernier message
  useEffect(() => {
    liste.current?.scrollTo({ top: liste.current.scrollHeight, behavior: 'smooth' })
  }, [messages, enCours])

  const envoyer = async (texte: string) => {
    const question = texte.trim()
    if (!question || enCours) return
    setSaisie('')
    setErreurCle(null)
    setMessages((m) => [...m, { id: ++compteur.current, role: 'user', texte: question }])
    setEnCours(true)
    try {
      const rep = await poserQuestion(question, classe, confiance, lang)
      setMessages((m) => [
        ...m,
        { id: ++compteur.current, role: 'bot', texte: rep.reponse, sources: rep.sources, refuse: rep.refuse },
      ])
    } catch (e) {
      setErreurCle(e instanceof ApiError && e.type === 'injoignable' ? 'ragErrDown' : 'ragErrGeneric')
    } finally {
      setEnCours(false)
    }
  }

  const soumettre = (e: FormEvent) => {
    e.preventDefault()
    void envoyer(saisie)
  }

  if (pret === false) {
    return (
      <section className={css.assistant} aria-labelledby="titre-rag">
        <h2 id="titre-rag" className={css.titre}>{t('ragTitle')}</h2>
        <p className={css.indispo}>{t('ragUnavailable')}</p>
      </section>
    )
  }

  return (
    <section className={css.assistant} aria-labelledby="titre-rag">
      <h2 id="titre-rag" className={css.titre}>{t('ragTitle')}</h2>
      <p className={css.intro}>{t('ragIntro')}</p>

      {messages.length === 0 && (
        <div className={css.suggestions} role="group" aria-label={t('ragSuggestions')}>
          {suggestions.map((q) => (
            <button key={q} type="button" className={css.puce} onClick={() => void envoyer(q)} disabled={enCours || pret === null}>
              {q}
            </button>
          ))}
        </div>
      )}

      {(messages.length > 0 || enCours) && (
        <div ref={liste} className={css.conversation} role="log" aria-live="polite">
          {messages.map((m) => (
            <div key={m.id} className={`${css.message} ${m.role === 'user' ? css.utilisateur : css.bot}`}>
              <span className={css.auteur}>{m.role === 'user' ? t('ragYou') : t('ragBot')}</span>
              {m.role === 'bot' ? <TexteRiche texte={m.texte} /> : <p dir="auto" className={css.texte}>{m.texte}</p>}
              {m.sources && m.sources.length > 0 && !m.refuse && (
                <details className={css.sources}>
                  <summary>{t('ragSources', { n: m.sources.length })}</summary>
                  <ol>
                    {m.sources.map((s) => {
                      const href = lienSur(s.url)
                      return (
                        <li key={s.numero} value={s.numero}>
                          <strong dir="auto">{s.titre}</strong>
                          <q dir="auto" className={css.extrait}>{s.extrait}</q>
                          {href && (
                            <a href={href} target="_blank" rel="noopener noreferrer">{t('ragOpenSource')}</a>
                          )}
                        </li>
                      )
                    })}
                  </ol>
                </details>
              )}
            </div>
          ))}
          {enCours && <p className={css.attente}>{t('ragThinking')}</p>}
        </div>
      )}

      {erreurCle && <p className={css.erreur} role="alert">{t(erreurCle)}</p>}

      <form className={css.formulaire} onSubmit={soumettre}>
        <label htmlFor="question-rag" className={css.etiquette}>{t('ragLabel')}</label>
        <input
          id="question-rag"
          type="text"
          value={saisie}
          maxLength={LONGUEUR_MAX}
          onChange={(e) => setSaisie(e.target.value)}
          placeholder={t('ragPlaceholder')}
          disabled={enCours || pret === null}
          autoComplete="off"
        />
        <button type="submit" className="btn" disabled={enCours || pret === null || saisie.trim().length < 3}>
          {t('ragSend')}
        </button>
      </form>

      <p className={css.mention}>{t('ragDisclaimer')}</p>
    </section>
  )
}
