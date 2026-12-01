import { useEffect, useState } from "react";
import { ArrowRight, ArrowUpRight, Database, FilePlus2, Search, ShieldCheck } from "lucide-react";
import { Link } from "react-router-dom";
import { api, APIError } from "../api/client";
import type { AnalyticsResponse, HealthResponse } from "../api/types";
import { PageIntro } from "../components/PageIntro";
import { ErrorState, InfoState, LoadingState } from "../components/StatusMessage";

export function DashboardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null);
  const [analyticsError, setAnalyticsError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  async function checkAPI() {
    setLoading(true);
    setError(null);
    try {
      setHealth(await api.health());
    } catch (err) {
      setError(err instanceof APIError ? err.message : "The backend status could not be checked.");
      setHealth(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { void checkAPI(); }, []);
  useEffect(() => {
    api.analytics().then(setAnalytics).catch((err: unknown) => {
      setAnalyticsError(err instanceof APIError ? err.message : "Analytics could not be loaded.");
    });
  }, []);

  return (
    <div className="page-stack">
      <PageIntro
        eyebrow="TRUTHLENS COMPONENT 3"
        title="Research workspace"
        description="Investigate claims with retrieved evidence and source-grounded explanations."
        actions={<span className="research-badge"><ShieldCheck size={15} /> Evidence-first workflow</span>}
      />

      <section className="welcome-panel">
        <div className="welcome-copy">
          <div className="welcome-kicker"><span /> C3 ANALYSIS ENVIRONMENT</div>
          <h2>Turn a claim into an evidence trail.</h2>
          <p>Submit text to retrieve relevant records, inspect provenance, and review the grounded-generation result.</p>
          <Link className="button button-light" to="/analysis">Start an analysis <ArrowRight size={16} /></Link>
        </div>
        <div className="welcome-illustration" aria-hidden="true">
          <div className="orb orb-one" /><div className="orb orb-two" /><div className="orb orb-three" />
          <div className="illustration-card"><Search size={25} /><span /><i /><b /></div>
          <div className="illustration-line line-a" /><div className="illustration-line line-b" />
        </div>
      </section>

      <section className="dashboard-grid" aria-label="Workspace status">
        <article className="dashboard-card api-status-card">
          <div className="card-topline"><div className="card-icon icon-green"><Database size={18} /></div><span className="card-overline">BACKEND CONNECTION</span></div>
          <h3>API status</h3>
          {loading ? <LoadingState label="Checking backend" /> : error ? <ErrorState message={error} retry={() => void checkAPI()} /> : (
            <div className="connection-result"><span className="connection-indicator" /> <strong>Connected</strong><small>{health?.service} · API {health?.api_version}</small></div>
          )}
          <small className="card-footnote">Liveness only; database and model readiness are not checked here.</small>
        </article>

        <article className="dashboard-card availability-card">
          <div className="card-topline"><div className="card-icon icon-blue"><FilePlus2 size={18} /></div><span className="card-overline">ANALYSIS ACTIVITY</span></div>
          <h3>{analytics ? "Stored activity" : analyticsError ? "Statistics unavailable" : "Loading activity"}</h3>
          {analytics ? <div className="analytics-grid">
            <div><strong>{analytics.analysis_count}</strong><span>analyses</span></div>
            <div><strong>{analytics.conversation_count}</strong><span>conversations</span></div>
          </div> : <p>{analyticsError || "Loading counts from saved records."}</p>}
            <Link className="text-link" to="/datasets">Upload or select a dataset <ArrowUpRight size={15} /></Link>
        </article>

        <article className="dashboard-card availability-card">
          <div className="card-topline"><div className="card-icon icon-lilac"><Search size={18} /></div><span className="card-overline">RETRIEVAL</span></div>
          <h3>Explore evidence</h3>
          <p>Search the configured evidence corpus and inspect the source metadata returned by retrieval.</p>
          <Link className="text-link" to="/evidence">Open evidence explorer <ArrowUpRight size={15} /></Link>
        </article>
      </section>

      <section className="dashboard-bottom-grid">
        <div className="panel quick-actions-panel">
          <div className="section-heading"><div><div className="eyebrow">GET STARTED</div><h2>Research tools</h2></div></div>
          <div className="quick-actions">
            <Link to="/analysis" className="quick-action"><div className="quick-action-icon teal"><FilePlus2 size={19} /></div><div><strong>Analyze a post</strong><span>Retrieve evidence and generate an explanation</span></div><ArrowRight size={17} /></Link>
            <Link to="/datasets" className="quick-action"><div className="quick-action-icon blue"><Database size={19} /></div><div><strong>Choose a dataset post</strong><span>Upload CSV data and select a record for analysis</span></div><ArrowRight size={17} /></Link>
            <Link to="/evidence" className="quick-action"><div className="quick-action-icon blue"><Search size={19} /></div><div><strong>Search evidence</strong><span>Review records and provenance directly</span></div><ArrowRight size={17} /></Link>
            <Link to="/chat" className="quick-action"><div className="quick-action-icon lilac"><ShieldCheck size={19} /></div><div><strong>Ask a follow-up</strong><span>Continue a persisted evidence conversation</span></div><ArrowRight size={17} /></Link>
          </div>
        </div>
        <div className="panel availability-panel">
          <div className="section-heading"><div><div className="eyebrow">DATA AVAILABILITY</div><h2>Workspace record</h2></div></div>
          <InfoState title="Analysis history is not exposed yet">Stored analyses contribute to the counts above, but there is no endpoint to browse their full result history.</InfoState>
          <div className="availability-detail"><span className="availability-mark">—</span><div><strong>Recent analyses</strong><small>Not exposed by the backend API</small></div></div>
          <div className="availability-detail"><span className="availability-mark">✓</span><div><strong>Developer feedback review</strong><small>Feedback is private and available through the protected review API</small></div></div>
        </div>
      </section>
    </div>
  );
}
