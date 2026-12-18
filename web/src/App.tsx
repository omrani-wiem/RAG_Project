import { useEffect, useState } from "react";
import { api } from "./api";
import ExperimentsPage from "./pages/ExperimentsPage";
import SearchPage from "./pages/SearchPage";

type Tab = "search" | "experiments";
type Theme = "system" | "light" | "dark";

export default function App() {
  const [tab, setTabState] = useState<Tab>(() => (location.hash === "#experiences" ? "experiments" : "search"));
  const setTab = (t: Tab) => {
    setTabState(t);
    history.replaceState(null, "", t === "experiments" ? "#experiences" : "#recherche");
  };
  const [theme, setTheme] = useState<Theme>(() => (localStorage.getItem("theme") as Theme) ?? "system");
  const [apiUp, setApiUp] = useState<boolean | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") root.removeAttribute("data-theme");
    else root.setAttribute("data-theme", theme);
    localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    const check = () => api.health().then(setApiUp);
    check();
    const id = setInterval(check, 10_000);
    return () => clearInterval(id);
  }, []);

  return (
    <>
      <header className="topbar">
        <div className="brand">
          Hybrid RAG Bench<small>RRF · HNSW · RLS · budget de tokens</small>
        </div>
        <nav className="tabs" role="tablist">
          <button className="tab" role="tab" aria-selected={tab === "search"} onClick={() => setTab("search")}>
            Recherche
          </button>
          <button className="tab" role="tab" aria-selected={tab === "experiments"} onClick={() => setTab("experiments")}>
            Expériences
          </button>
        </nav>
        <div className="spacer" />
        <span className="status" title="État de l'API FastAPI">
          <span className={`status-dot ${apiUp === null ? "" : apiUp ? "ok" : "down"}`} />
          {apiUp === null ? "API…" : apiUp ? "API connectée" : "API injoignable"}
        </span>
        <select aria-label="Thème" value={theme} onChange={(e) => setTheme(e.target.value as Theme)} className="btn small">
          <option value="system">Thème système</option>
          <option value="light">Clair</option>
          <option value="dark">Sombre</option>
        </select>
      </header>
      <main>
        {apiUp === false && (
          <div className="card error">
            L'API ne répond pas. Lancez-la depuis la racine du projet :{" "}
            <code>uvicorn hybrid_rag.api:app --port 8000</code>
          </div>
        )}
        {tab === "search" ? <SearchPage /> : <ExperimentsPage />}
      </main>
    </>
  );
}
