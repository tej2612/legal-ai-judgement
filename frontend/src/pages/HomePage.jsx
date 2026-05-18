import { Link } from 'react-router-dom'
import './HomePage.css'

const stats = [
  { label: 'Faithfulness', value1: '0.72', value2: '0.71', desc: 'RAG attribution quality' },
  { label: 'ROUGE-1', value1: '0.50', value2: '0.48', desc: 'Lexical overlap with ground truth' },
  { label: 'BERTScore', value1: '0.90', value2: '0.89', desc: 'Semantic similarity' },
]

const approaches = [
  {
    id: 'us',
    badge: 'Approach 1',
    badgeClass: 'badge-us',
    title: 'US Case Outcome Prediction',
    flag: '🇺🇸',
    items: [
      'LLaMA-3 8B + LoRA fine-tuning',
      '250 US federal case summaries',
      'US Code knowledge base (JSON)',
      'Qdrant vector search',
    ],
  },
  {
    id: 'indian',
    badge: 'Approach 2',
    badgeClass: 'badge-indian',
    title: 'Indian SC Case Prediction',
    flag: '🇮🇳',
    items: [
      'LLaMA-3 8B — continuous pre-training + LoRA',
      '1,562 Indian SC case summaries',
      'Indian Penal Code PDF indexed in Qdrant',
      'XML-structured training format',
    ],
  },
]

export default function HomePage() {
  return (
    <div className="home fade-in">
      {/* Hero */}
      <section className="hero">
        <div className="hero-badge badge badge-success">
          <span className="dot" /> Research Project
        </div>
        <h1 className="hero-title">
          Predicting Legal Judgements via<br />
          <span className="gradient-text serif">Domain-Adaptive LLMs</span>
        </h1>
        <p className="hero-sub text-muted">
          Two fine-tuned LLaMA-3 models combined with Qdrant-powered Retrieval-Augmented
          Generation to predict outcomes of US federal and Indian Supreme Court cases.
        </p>
        <div className="hero-actions">
          <Link to="/predict" className="btn btn-primary">
            Try the Predictor →
          </Link>
          <Link to="/about" className="btn btn-ghost">
            Learn More
          </Link>
        </div>
      </section>

      {/* Stats */}
      <section className="stats-grid">
        {stats.map(s => (
          <div key={s.label} className="card stat-card">
            <p className="text-xs text-muted" style={{ marginBottom: 6 }}>{s.label}</p>
            <div className="stat-values">
              <span className="stat-num" style={{ color: 'var(--clr-accent-1)' }}>{s.value1}</span>
              <span className="stat-sep">/</span>
              <span className="stat-num" style={{ color: 'var(--clr-accent-gold)' }}>{s.value2}</span>
            </div>
            <p className="text-xs text-muted mt-2">{s.desc}</p>
            <div className="stat-labels">
              <span className="badge badge-us text-xs">US</span>
              <span className="badge badge-indian text-xs">India</span>
            </div>
          </div>
        ))}
      </section>

      {/* Approach Cards */}
      <section className="approaches">
        <h2 className="section-title">Two Complementary Approaches</h2>
        <div className="approaches-grid">
          {approaches.map(a => (
            <div key={a.id} className={`card approach-card approach-${a.id}`}>
              <div className="flex items-center gap-2 mb-4">
                <span className="approach-flag">{a.flag}</span>
                <span className={`badge ${a.badgeClass}`}>{a.badge}</span>
              </div>
              <h3>{a.title}</h3>
              <ul className="approach-list mt-4">
                {a.items.map(item => (
                  <li key={item}>
                    <span className="check">✓</span> {item}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* Architecture Callout */}
      <section className="card arch-card mt-6">
        <h3 className="gradient-text">Unified Architecture</h3>
        <p className="text-muted mt-2">
          Both approaches share the same Qdrant vector store infrastructure and
          FastAPI backend. Switch between jurisdictions in a single API call.
        </p>
        <div className="arch-flow mt-4">
          {['Case Text', 'Qdrant Retriever', 'LLaMA-3 + LoRA', 'Judgement Prediction'].map((step, i, arr) => (
            <div key={step} className="arch-step-wrap">
              <div className="arch-step">{step}</div>
              {i < arr.length - 1 && <span className="arch-arrow">→</span>}
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
