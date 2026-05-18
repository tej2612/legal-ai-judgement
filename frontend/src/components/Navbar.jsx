import { Link, useLocation } from 'react-router-dom'
import './Navbar.css'

const ScalesIcon = () => (
  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 3v18M3 9l9-6 9 6M3 15h18"/>
    <path d="M5 15c0 2.2 1.8 4 4 4s4-1.8 4-4"/>
    <path d="M11 15c0 2.2 1.8 4 4 4s4-1.8 4-4"/>
  </svg>
)

export default function Navbar() {
  const { pathname } = useLocation()
  const nav = [
    { to: '/',        label: 'Overview' },
    { to: '/predict', label: 'Predict' },
    { to: '/about',   label: 'About' },
  ]

  return (
    <nav className="navbar glass">
      <div className="navbar-inner">
        <Link to="/" className="navbar-brand">
          <ScalesIcon />
          <span>Legal<span className="brand-accent">AI</span></span>
        </Link>

        <ul className="navbar-links">
          {nav.map(({ to, label }) => (
            <li key={to}>
              <Link to={to} className={`nav-link ${pathname === to ? 'active' : ''}`}>
                {label}
              </Link>
            </li>
          ))}
        </ul>

        <a
          href="https://github.com/your-username/legal-ai-judgement"
          target="_blank"
          rel="noopener noreferrer"
          className="btn btn-ghost text-sm"
        >
          GitHub ↗
        </a>
      </div>
    </nav>
  )
}
