/** Parcours pas à pas d'une photo : photo envoyée, image préparée, classification, Grad-CAM, technique. */
import type { ReactNode } from 'react'
import { useI18n } from '../i18n'
import { CLASSES, type ReponseChaine, type VersionModele } from '../types'
import ConfidenceGauge from './ConfidenceGauge'
import HeatmapCompare from './HeatmapCompare'
import css from './Pipeline.module.css'

interface Props {
  chaine: ReponseChaine
  /** Photo envoyée, en URL de données */
  photoOriginale: string
}

export default function Pipeline({ chaine, photoOriginale }: Props) {
  const { t } = useI18n()
  const { classification, versions, timings } = chaine
  const imageUrl = `data:image/png;base64,${chaine.image}`

  return (
    <section className={css.pipeline} aria-labelledby="titre-pipeline">
      <h2 id="titre-pipeline" className={css.titre}>{t('pipelineTitle')}</h2>
      <p className={css.intro}>{t('pipelineIntro')}</p>

      <div className={css.etapes}>
        {/* 1 · Photo envoyée */}
        <Etape titre={t('step1Title')} aide={t('step1Hint')}>
          <div className={css.photo}>
            <img src={photoOriginale} alt={t('previewAlt')} />
          </div>
        </Etape>

        {/* 2 · Image préparée envoyée au classifieur */}
        <Etape titre={t('step2Title')} aide={t('step2Hint')}>
          <img className={css.crop} src={imageUrl} alt={t('step2Title')} />
        </Etape>

        {/* 3 · Classification */}
        <Etape titre={t('step3Title')}>
          <p className={css.ligne}>
            <strong style={{ color: `var(--c-${classification.classe})` }}>
              {classification.incertain ? t('uncertainTitle') : t(`class.${classification.classe}`)}
            </strong>
          </p>
          <ConfidenceGauge
            confiance={classification.confiance}
            seuil={classification.seuil}
            couleur={`var(--c-${classification.classe})`}
          />
          <ul className={css.barres}>
            {CLASSES.map((c) => {
              const p = classification.probabilites[c] ?? 0
              return (
                <li key={c} className={css.barre}>
                  <span className={css.nomBarre}>{t(`short.${c}`)}</span>
                  <span className={css.piste} aria-hidden="true">
                    <span className={css.remplissage} style={{ width: `${p * 100}%`, background: `var(--c-${c})` }} />
                    <span className={css.repere} style={{ insetInlineStart: `${classification.seuil * 100}%` }} />
                  </span>
                  <span className={css.valeur} dir="ltr">{(p * 100).toFixed(1)} %</span>
                </li>
              )
            })}
          </ul>
        </Etape>

        {/* 4 · Grad-CAM sur l'image préparée */}
        <Etape titre={t('step4Title')} aide={t('step4Hint')}>
          <HeatmapCompare key={imageUrl} avant={imageUrl} heatmapBase64={chaine.heatmap} />
        </Etape>

        {/* 5 · Version du modèle et temps de calcul */}
        <Etape titre={t('step5Title')}>
          <ul className={css.versions}>
            <LigneModele role={t('classifierModel')} modele={versions.classifieur} />
          </ul>
          <dl className={css.temps}>
            <dt>{t('timingClassification')}</dt>
            <dd dir="ltr">{Math.round(timings.classification_ms)} ms</dd>
            <dt>{t('timingTotal')}</dt>
            <dd dir="ltr">{Math.round(timings.total_ms)} ms</dd>
          </dl>
        </Etape>
      </div>
    </section>
  )
}

function Etape({ titre, aide, children }: { titre: string; aide?: string; children: ReactNode }) {
  return (
    <article className={css.etape}>
      <h3 className={css.titreEtape}>{titre}</h3>
      {aide && <p className={css.aide}>{aide}</p>}
      {children}
    </article>
  )
}

function LigneModele({ role, modele }: { role: string; modele: VersionModele }) {
  const { t } = useI18n()
  return (
    <li className={css.modele}>
      <strong>{role}</strong> · <span dir="ltr">{modele.nom}</span> · {t('versionLabel')}{' '}
      <span dir="ltr">{modele.version ?? '—'}</span> · {t('aliasLabel')}{' '}
      <span dir="ltr">{modele.alias ?? '—'}</span> · {t('modelSource')}{' '}
      {t('sourceLocal')}
    </li>
  )
}
