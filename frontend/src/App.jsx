import { useState } from 'react'

const API_URL = import.meta.env.VITE_API_BASE_URL || '/api';

function App() {
  const [ticket, setTicket] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e) => {
    e.preventDefault()

    if (!ticket.trim()) {
      setError('Please enter ticket details.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: ticket }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction failed.')
      }

      setResult(data)
    } catch (err) {
      setError(err.message || 'Unable to connect to backend.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <header className="header">
        <h1>TicketRouter</h1>
        <p>AI-Powered Customer Support Ticket Classification</p>
      </header>

      <main className="container">
        <section className="card">
          <h2>Submit a Support Ticket</h2>
          <p>Enter your issue and let AI identify the correct support category.</p>

          <form onSubmit={handleSubmit}>
            <label htmlFor="ticket">Ticket Description</label>
            <textarea
              id="ticket"
              rows="6"
              placeholder="Describe your issue here..."
              value={ticket}
              onChange={(e) => setTicket(e.target.value)}
            />

            <button type="submit" disabled={loading}>
              {loading ? 'Classifying...' : 'Classify Ticket'}
            </button>
          </form>

          {error && <p className="error">{error}</p>}

          {result && (
            <div className="result">
              <h3>Prediction Result</h3>
              <p><strong>Assigned Category:</strong> {result.category}</p>
              <p>
                <strong>AI Confidence:</strong>{' '}
                {(result.confidence * 100).toFixed(2)}%
              </p>
            </div>
          )}
        </section>
      </main>

      <footer>TicketRouter | AI-Based Ticket Classification</footer>
    </div>
  )
}

export default App
