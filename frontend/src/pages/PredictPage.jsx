import { useState } from 'react'
import axios from 'axios'
import './PredictPage.css'

const US_PLACEHOLDER = `The defendant, John Smith, was charged with wire fraud under 18 U.S.C. § 1343 after allegedly defrauding investors of $2.3 million through a Ponzi scheme operating from 2019 to 2022. The prosecution presented bank records, email communications, and testimony from 12 victims. The defense argued lack of intent and claimed the defendant believed the investment returns were achievable. The case is before the United States District Court for the Southern District of New York.`

const INDIAN_PLACEHOLDER = `<FACTS>
The accused was charged under IPC Section 302 (murder) and Section 34 (common intention). On the night of 15 March 2022, the deceased was found with multiple stab wounds near the accused's residence. Eyewitness testimony places the accused at the scene. The post-mortem report confirms death by homicide.
</FACTS>
<ARGUMENTS>
Defence: Alibi witness places accused at a family function 10 km away. No direct forensic evidence links accused to the weapon.
Prosecution: CCTV footage shows accused near the scene. Blood-stained clothing recovered from accused's residence matched deceased's blood type.
</ARGUMENTS>
<OBSERVATIONS>
The Sessions Court notes contradictory witness statements and absence of the alleged murder weapon. The prosecution relies primarily on circumstantial evidence.
</OBSERVATIONS>`

export default function PredictPage() {
  const [approach, setApproach] = useState('indian')
  const [caseText, setCaseText] = useState('')
  const [topK, setTopK] = useState(5)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handlePreset = () => {
    setCaseText(approach === 'us' ? US_PLACEHOLDER : INDIAN_PLACEHOLDER)
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!caseText.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const res = await axios.post('/api/predict', {
        case_text: caseText,
        approach,
        top_k: topK,
      })
      setResult(res.data)
    } catch (err) {
      const detail = err.response?.data?.detail || err.message
      setError(detail)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="predict-page fade-in">
      <div className="predict-header">
        <h1>Case Outcome <span className="gradient-text">Prediction</span></h1>
        <p className="text-muted">
          Paste a legal case description and select the jurisdiction. The AI will retrieve
          relevant laws from Qdrant and generate a reasoned outcome prediction.
        </p>
      </div>

      <div className="predict-layout">
        {/* Input panel */}
        <form className="card input-panel" onSubmit={handleSubmit} id="predict-form">
          {/* Approach selector */}
          <div className="form-group">
            <label className="form-label">Jurisdiction</label>
            <div className="approach-tabs">
              {[
                { value: 'us',     label: '🇺🇸  US Federal', cls: 'badge-us' },
                { value: 'indian', label: '🇮🇳  Indian SC',  cls: 'badge-indian' },
              ].map(tab => (
                <button
                  key={tab.value}
                  type="button"
                  id={`tab-${tab.value}`}
                  className={`approach-tab ${approach === tab.value ? 'active-' + tab.value : ''}`}
                  onClick={() => { setApproach(tab.value); setCaseText(''); setResult(null); }}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Case text */}
          <div className="form-group">
            <div className="form-label-row">
              <label className="form-label" htmlFor="case-text">Case Description</label>
              <button type="button" className="btn btn-ghost text-sm" onClick={handlePreset}>
                Load Example
              </button>
            </div>
            <textarea
              id="case-text"
              rows={14}
              placeholder={approach === 'us' ? 'Paste US case facts, charges, and background…' : 'Paste Indian case with <FACTS>, <ARGUMENTS>, <OBSERVATIONS> tags…'}
              value={caseText}
              onChange={e => setCaseText(e.target.value)}
              required
            />
            <p className="text-xs text-muted mt-2">
              {caseText.length} characters · Min 50 required
            </p>
          </div>

          {/* Top-K */}
          <div className="form-group">
            <label className="form-label" htmlFor="top-k">
              Retrieved Law Chunks (top-k): <strong>{topK}</strong>
            </label>
            <input
              id="top-k"
              type="range"
              min={1} max={10} step={1}
              value={topK}
              onChange={e => setTopK(Number(e.target.value))}
              className="range-slider"
            />
          </div>

          <button
            type="submit"
            className="btn btn-primary w-full"
            disabled={loading || caseText.length < 50}
            id="predict-btn"
          >
            {loading ? (
              <><div className="spinner" /> Analysing Case…</>
            ) : (
              'Predict Outcome →'
            )}
          </button>
        </form>

        {/* Result panel */}
        <div className="result-panel">
          {!result && !error && !loading && (
            <div className="result-empty card">
              <div className="empty-icon">⚖️</div>
              <p className="text-muted text-center">
                Your case prediction will appear here after analysis.
              </p>
            </div>
          )}

          {loading && (
            <div className="result-empty card">
              <div className="spinner" style={{ width: 40, height: 40, borderWidth: 4 }} />
              <p className="text-muted text-center mt-4">
                Retrieving relevant laws and generating prediction…
              </p>
            </div>
          )}

          {error && (
            <div className="card error-card fade-in">
              <h3 style={{ color: 'var(--clr-error)' }}>⚠ Prediction Failed</h3>
              <p className="text-muted mt-2 text-sm">{error}</p>
            </div>
          )}

          {result && (
            <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              {/* Prediction */}
              <div className="card prediction-card">
                <div className="flex items-center gap-2 mb-3">
                  <span className={`badge ${result.approach.includes('us') ? 'badge-us' : 'badge-indian'}`}>
                    {result.approach.includes('us') ? '🇺🇸 US Approach' : '🇮🇳 Indian Approach'}
                  </span>
                  <span className="badge badge-success">Prediction Ready</span>
                </div>
                <h3 className="mb-3">Predicted Outcome</h3>
                <div className="prediction-text serif">
                  {result.prediction}
                </div>
              </div>

              {/* Retrieved laws */}
              <div className="card">
                <h4 className="mb-3">
                  Retrieved Laws
                  <span className="badge text-xs" style={{ marginLeft: 8, background: 'var(--clr-surface-2)', color: 'var(--clr-text-muted)', border: '1px solid var(--clr-border)' }}>
                    {result.retrieved_laws.length} chunks
                  </span>
                </h4>
                <div className="laws-list">
                  {result.retrieved_laws.map((law, i) => (
                    <div key={i} className="law-item">
                      <div className="law-meta text-xs text-muted">
                        {law.section && <span>§ {law.section}</span>}
                        {law.page !== undefined && <span>Page {law.page}</span>}
                      </div>
                      <p className="law-content text-sm">{law.content}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
