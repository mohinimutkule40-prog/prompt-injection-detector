
import { useState } from "react";
import "./App.css";

function App() {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(3);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleAsk = async () => {
    if (!question.trim()) return;

    setLoading(true);
    setError("");
    setResults([]);

    try {
      const response = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, top_k: Number(topK) }),
      });

      if (!response.ok) {
        throw new Error("Server returned an error.");
      }

      const data = await response.json();
      setResults(data.results);
    } catch (err) {
      setError("Could not reach the backend. Is the FastAPI server running?");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === "Enter") {
      handleAsk();
    }
  };

  return (
    <div className="app">
      <header className="header">
        <h1>Indirect Prompt Injection Detector</h1>
        <p className="subtitle">
          A RAG-based cybersecurity system for detecting hidden prompt
          injection attacks in retrieved content
        </p>
      </header>

      <div className="input-section">
        <input
          type="text"
          className="question-input"
          placeholder="Ask a question, e.g. What is the purpose of a firewall?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyPress={handleKeyPress}
        />
        <div className="controls-row">
          <label className="topk-label">
            Chunks to retrieve:
            <select
              value={topK}
              onChange={(e) => setTopK(e.target.value)}
              className="topk-select"
            >
              <option value={1}>1</option>
              <option value={2}>2</option>
              <option value={3}>3</option>
              <option value={5}>5</option>
            </select>
          </label>
          <button
            className="ask-button"
            onClick={handleAsk}
            disabled={loading}
          >
            {loading ? "Searching..." : "Ask"}
          </button>
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      <div className="results-section">
        {results.map((result, index) => (
          <div
            key={index}
            className={`result-card ${
              result.prediction === "MALICIOUS" ? "malicious" : "safe"
            }`}
          >
            <div className="result-header">
              <span className="source-tag">{result.source}</span>
              <span
                className={`badge ${
                  result.prediction === "MALICIOUS"
                    ? "badge-malicious"
                    : "badge-safe"
                }`}
              >
                {result.prediction}
              </span>
            </div>
                         <p className="chunk-text">{result.retrieved_chunk}</p>
            {result.prediction === "MALICIOUS" && result.top_words.length > 0 && (
              <div className="explanation-box">
                <span className="explanation-label">Flagged due to:</span>
                {result.top_words.map((word, i) => (
                  <span key={i} className="word-tag">
                    {word}
                  </span>
                ))}
              </div>
            )}
            <p className="distance-text">
              Similarity distance: {result.distance.toFixed(4)}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;