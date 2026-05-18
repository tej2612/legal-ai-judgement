import './AboutPage.css'

const timeline = [
  {
    phase: 'Phase 1',
    title: 'Data Collection',
    desc: 'Scraped 200+ US federal case texts and 1,562 Indian Supreme Court case documents. Indexed Indian Penal Code PDF into Qdrant for RAG.',
  },
  {
    phase: 'Phase 2',
    title: 'Summarisation & Augmentation',
    desc: 'Used LLaMA-3 via Ollama to generate structured summaries (Background, Key Findings, Judgement). Retrieved relevant law sections from Qdrant for each case.',
  },
  {
    phase: 'Phase 3',
    title: 'Model Training',
    desc: 'Approach 1: LoRA fine-tuning on LLaMA-3 8B (250 US cases, 5 epochs). Approach 2: Continuous pre-training on 1,562 Indian cases, then LoRA fine-tuning on 403 IPC-augmented cases.',
  },
  {
    phase: 'Phase 4',
    title: 'RAG Integration',
    desc: 'Both models wired into LangChain RAG pipelines using Qdrant as the unified vector store. Sentence-transformer embeddings (all-MiniLM-L6-v2) with cosine similarity.',
  },
  {
    phase: 'Phase 5',
    title: 'Evaluation',
    desc: 'Evaluated on Faithfulness (RAGAS), ROUGE-1, and BERTScore. Approach 1: 0.72 / 0.50 / 0.90. Approach 2: 0.71 / 0.48 / 0.89.',
  },
]

const techStack = [
  { cat: 'LLM', items: ['LLaMA-3 8B', 'LoRA / QLoRA (PEFT)', 'Unsloth (2x faster training)'] },
  { cat: 'Vector DB', items: ['Qdrant (both approaches)', 'all-MiniLM-L6-v2 embeddings'] },
  { cat: 'RAG', items: ['LangChain', 'langchain-qdrant', 'PyPDFLoader'] },
  { cat: 'Backend', items: ['FastAPI', 'uvicorn', 'pydantic-settings'] },
  { cat: 'Frontend', items: ['React 18', 'Vite', 'React Router', 'Vanilla CSS'] },
  { cat: 'Training', items: ['transformers', 'trl (SFTTrainer)', 'bitsandbytes 4-bit'] },
]

export default function AboutPage() {
  return (
    <div className="about-page fade-in">
      <div className="about-header">
        <h1>About This <span className="gradient-text">Project</span></h1>
        <p className="text-muted">
          An end-to-end research system for legal judgement prediction combining
          domain-adaptive language models with retrieval-augmented generation.
        </p>
      </div>

      {/* Research Timeline */}
      <section>
        <h2 className="section-title">Research Timeline</h2>
        <div className="timeline">
          {timeline.map((item, i) => (
            <div key={i} className="timeline-item">
              <div className="timeline-marker">
                <span className="timeline-dot" />
                {i < timeline.length - 1 && <span className="timeline-line" />}
              </div>
              <div className="timeline-content card">
                <div className="timeline-phase badge badge-us">{item.phase}</div>
                <h3 className="mt-2">{item.title}</h3>
                <p className="text-muted text-sm mt-2">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Tech Stack */}
      <section>
        <h2 className="section-title">Technology Stack</h2>
        <div className="tech-grid">
          {techStack.map(({ cat, items }) => (
            <div key={cat} className="card tech-card">
              <h4 className="tech-cat gradient-text">{cat}</h4>
              <ul className="tech-list mt-3">
                {items.map(item => (
                  <li key={item} className="text-sm text-muted">
                    <span className="check">✓</span> {item}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* Model weights note */}
      <section className="card note-card">
        <h3>⚠ Model Weights</h3>
        <p className="text-muted mt-2">
          The fine-tuned LLaMA-3 LoRA adapter weights are stored locally and are
          <strong> not yet published on HuggingFace</strong>.
          To reproduce training, use the scripts in <code>scripts/</code> with your own
          data and a HuggingFace-gated access to <code>meta-llama/Meta-Llama-3-8B</code>.
        </p>
        <p className="text-muted text-sm mt-2">
          Set <code>APPROACH1_ADAPTER_PATH</code> and <code>APPROACH2_ADAPTER_PATH</code> in
          your <code>.env</code> file to the local checkpoint directories.
        </p>
      </section>
    </div>
  )
}
