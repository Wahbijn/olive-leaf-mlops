/** Page « Système » : état de l'API, modèle en service, documentation de l'API. */
import { useEffect, useState } from 'react'
import { API_URL, lireSante } from '../api'
import { useI18n, type Cle } from '../i18n'
import type { ModeleSante } from '../types'
import ApiStatus from './ApiStatus'
import css from './SystemePage.module.css'

interface Props {
  onRetour: () => void
}

/** Outils liés à la plateforme. */
const LIENS: { cle: Cle; url: string }[] = [
  { cle: 'sysDocs', url: `${API_URL}/docs` },
]

export default function SystemePage({ onRetour }: Props) {
  const { t } = useI18n()
  const [modeles, setModeles] = useState<ModeleSante[] | null>(null)

  useEffect(() => {
    let actif = true
    lireSante()
      .then((s) => actif && setModeles(s.modeles ?? []))
      .catch(() => actif && setModeles([]))
    return () => {
      actif = false
    }
  }, [])

  return (
    <div className={css.page}>
      <div className={css.haut}>
        <h2 className={css.titre}>{t('sysTitle')}</h2>
        <button type="button" className="btn" onClick={onRetour}>{t('sysBack')}</button>
      </div>
      <p className={css.intro}>{t('sysIntro')}</p>

      <section className={css.carte} aria-labelledby="sys-api">
        <h3 id="sys-api" className={css.sousTitre}>{t('sysApi')}</h3>
        <ApiStatus />
        <p className={css.url} dir="ltr">{API_URL}</p>
      </section>

      <section className={css.carte} aria-labelledby="sys-modeles">
        <h3 id="sys-modeles" className={css.sousTitre}>{t('sysModels')}</h3>
        {modeles && modeles.length > 0 ? (
          <table className={css.tableau}>
            <tbody>
              {modeles.map((m) => (
                <tr key={m.role}>
                  <th scope="row">{t('classifierModel')}</th>
                  <td dir="ltr">{m.nom}</td>
                  <td dir="ltr">{m.version ?? '—'}</td>
                  <td dir="ltr">{m.alias ?? '—'}</td>
                  <td>{t('sourceLocal')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className={css.vide}>{t('sysModelsMissing')}</p>
        )}
      </section>

      <section className={css.carte} aria-labelledby="sys-liens">
        <h3 id="sys-liens" className={css.sousTitre}>{t('sysLinks')}</h3>
        <ul className={css.liens}>
          {LIENS.map(({ cle, url }) => (
            <li key={cle}>
              <a href={url} target="_blank" rel="noopener noreferrer">{t(cle)}</a>
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
