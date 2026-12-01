import { ArrowLeft, ArrowRight, CircleAlert, CircleCheck, CircleHelp, RotateCcw, ShieldCheck } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";
import { EvidenceCard } from "../components/EvidenceCard";
import { PageIntro } from "../components/PageIntro";
import { InfoState } from "../components/StatusMessage";
import { useAnalysis } from "../context/AnalysisContext";

function resultStatus(abstained: boolean, hasGrounded: boolean) {
  if (abstained) return { label: "Abstained", icon: CircleHelp, style: "status-neutral" };
  if (hasGrounded) return { label: "Grounded response validated", icon: CircleCheck, style: "status-good" };
  return { label: "Grounded status unavailable", icon: CircleAlert, style: "status-neutral" };
}

function classificationClass(value: string | null | undefined) {
  const normalized = value?.trim().toLowerCase();
  if (normalized === "fake") return "classification-fake";
  if (normalized === "real") return "classification-real";
  if (!normalized || normalized === "unknown" || normalized === "unavailable" || normalized === "not available") return "classification-unknown";
  return "classification-neutral";
}

export function AnalysisResultsPage() {
  const { latestAnalysis } = useAnalysis();
  const navigate = useNavigate();

  if (!latestAnalysis) {
    return (
      <div className="page-stack">
        <PageIntro eyebrow="ANALYSIS OUTPUT" title="Analysis results" description="Review the latest in-memory C3 response." />
        <div className="panel empty-results"><div className="empty-icon"><RotateCcw size={23} /></div><h2>No current result</h2><p>One-off analyses are not saved by the API. Run an analysis to see its response here. Refreshing the page clears this in-memory result.</p><Link className="button button-primary" to="/analysis">Start an analysis <ArrowRight size={16} /></Link></div>
      </div>
    );
  }

  const result = latestAnalysis;
  const grounded = result.grounded_generation;
  const status = resultStatus(result.abstained || Boolean(grounded?.abstained), Boolean(grounded));
  const StatusIcon = status.icon;
  const ratingState = { contentId: result.content_id, analysisId: result.analysis_id };

  return (
    <div className="page-stack">
      <PageIntro
        eyebrow="ANALYSIS OUTPUT"
        title="Analysis results"
        description="Review the API response, grounded-generation checks, and retrieved source records."
        actions={<div className="result-action-group"><button className="button button-outline" onClick={() => navigate("/chat", { state: { ...ratingState, datasetId: result.dataset_id } })}>Ask a follow-up</button><button className="button button-outline" onClick={() => navigate("/feedback", { state: ratingState })}>Rate this analysis</button></div>}
      />

      <div className="result-status-strip">
        <div className={`result-status ${status.style}`}><StatusIcon size={18} /><span>{status.label}</span></div>
        <div className="result-identifiers"><span>Content ID</span><code>{result.content_id}</code>{result.dataset_id && <><span>Dataset</span><code>{result.dataset_id}</code></>}</div>
      </div>
      {result.submitted_source_url && <div className="submitted-source-note"><span>Submitted source URL</span><a href={result.submitted_source_url} target="_blank" rel="noreferrer">{result.submitted_source_url}</a><small>Provided with the post; the API did not fetch or verify this page.</small></div>}

      {result.abstained && <div className="abstention-banner"><CircleHelp size={20} /><div><strong>The system abstained</strong><p>The supplied records did not support a verifiable answer. Review the retrieved material or refine the question.</p></div></div>}
      {result.warnings.length > 0 && <div className="warning-panel"><CircleAlert size={18} /><div><strong>Generation warnings</strong><ul>{result.warnings.map((warning, index) => <li key={`${warning}-${index}`}>{warning}</li>)}</ul></div></div>}

      <section className="result-overview-grid">
        <article className="panel result-primary-card">
          <div className="eyebrow">C3 EXPLANATION</div>
          <h2>Evidence-grounded response</h2>
          <p className="explanation-text">{result.explanation || "The API did not return an explanation."}</p>
          <div className="response-footnote"><ShieldCheck size={15} /> Textual citation checks do not establish source truth or semantic entailment.</div>
        </article>
        <article className="panel prediction-card">
          <div className="eyebrow">UPSTREAM CLASSIFICATION</div>
          <h2>Prediction & credibility</h2>
          <div className="availability-value"><span>Prediction</span><strong className={classificationClass(result.prediction)}>{result.prediction ?? "Not provided"}</strong></div>
          <div className="availability-value"><span>Dataset ground truth</span><strong className={classificationClass(result.ground_truth_label)}>{result.ground_truth_label ?? "Not provided"}</strong></div>
          <div className="availability-value"><span>Credibility score</span><strong>{typeof result.credibility_score === "number" ? `${(result.credibility_score * 100).toFixed(1)}%` : "Not provided"}</strong></div>
          <p className="card-footnote">C3 does not generate C2 labels or credibility scores. Values appear only if a trusted upstream path returns them.</p>
        </article>
      </section>

      <section className="panel xai-panel">
        <div className="eyebrow">EXPLAINABILITY DATA</div>
        <h2>Available XAI output</h2>
        {result.xai_outputs && Object.keys(result.xai_outputs).length > 0
          ? <pre className="xai-output">{JSON.stringify(result.xai_outputs, null, 2)}</pre>
          : <InfoState title="No XAI output was returned">No attribution, feature importance, SHAP/LIME value, or attention result is available for this analysis.</InfoState>}
      </section>

      {grounded && (
        <section className="panel claims-panel">
          <div className="section-heading"><div><div className="eyebrow">CLAIM VALIDATION</div><h2>Grounded-generation details</h2></div><span className="soft-count">{grounded.claims.length} claims</span></div>
          {grounded.claims.length ? <div className="claims-list">{grounded.claims.map((claim, index) => (
            <article className="claim-row" key={`${claim.claim}-${index}`}>
              <span className={`claim-status claim-${claim.support_status}`}>{claim.support_status}</span>
              <div className="claim-content"><strong>{claim.claim}</strong><p>{claim.reason}</p>{claim.citations.length > 0 && <div className="claim-citations">{claim.citations.map((citation) => <span key={citation.evidence_id}>Evidence <code>{citation.evidence_id}</code></span>)}</div>}</div>
            </article>
          ))}</div> : <InfoState title="No claim assessments returned">The response contained no structured claims to display.</InfoState>}
          <div className="grounding-meta"><span>Abstained: <strong>{grounded.abstained ? "Yes" : "No"}</strong></span><span>Prompt budget enforced: <strong>{grounded.prompt_budget?.enforced == null ? "Not reported" : grounded.prompt_budget.enforced ? "Yes" : "No"}</strong></span></div>
        </section>
      )}

      <section className="panel evidence-results-panel">
        <div className="section-heading"><div><div className="eyebrow">RETRIEVAL OUTPUT</div><h2>Retrieved evidence records</h2><p>Records returned by retrieval. Retrieval does not independently verify the publisher or the facts stated.</p></div><span className="soft-count">{result.evidence.length} records</span></div>
        {result.evidence.length ? <div className="evidence-list">{result.evidence.map((evidence, index) => <EvidenceCard key={evidence.evidence_id} evidence={evidence} rank={index + 1} />)}</div> : <InfoState title="No evidence returned">The retrieval pipeline did not provide evidence records for this response.</InfoState>}
      </section>

      <div className="results-actions"><button className="button button-outline" onClick={() => navigate("/analysis")}><ArrowLeft size={16} /> Analyze another post</button><Link className="text-link" to="/evidence">Explore the evidence corpus <ArrowRight size={15} /></Link></div>
    </div>
  );
}
