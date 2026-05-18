import { Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar.jsx'
import HomePage from './pages/HomePage.jsx'
import PredictPage from './pages/PredictPage.jsx'
import AboutPage from './pages/AboutPage.jsx'
import './App.css'

export default function App() {
  return (
    <div className="app-shell">
      <Navbar />
      <main className="main-content">
        <Routes>
          <Route path="/"        element={<HomePage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/about"   element={<AboutPage />} />
        </Routes>
      </main>
    </div>
  )
}
