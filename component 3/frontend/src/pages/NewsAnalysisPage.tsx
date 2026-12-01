import { useEffect, useState, type FormEvent } from "react";
import { ArrowRight, FileText, Globe, LoaderCircle, ShieldCheck } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { api, APIError } from "../api/client";
import { PageIntro } from "../components/PageIntro";
import { ErrorState } from "../components/StatusMessage";
import { useAnalysis } from "../context/AnalysisContext";

export function NewsAnalysisPage() {
  const [content, setContent] = useState("");
  const [question, setQuestion] = useState("");
  const [sourceUrl, setSourceUrl] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const { setLatestAnalysis, selectedPost } = useAnalysis();
  const navigate = useNavigate();

  useEffect(() => {
    if (!selectedPost) return;
    setContent(selectedPost.content);
    setSourceUrl(selectedPost.source_url || "");
  }, [selectedPost]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!content.trim()) return;
    setError(null);
    setLoading(true);
    try {
      const result = await api.analyze({
        content: content.trim(),
        ...(selectedPost ? { content_id: selectedPost.content_id, dataset_id: selectedPost.dataset_id } : {}),
        ...(question.trim() ? { question: question.trim() } : {}),
        ...(sourceUrl.trim() ? { source_url: sourceUrl.trim() } : {}),
      });
      setLatestAnalysis(result);
      navigate("/results");
    } catch (err) {
      setError(err instanceof APIError ? err.message : "The analysis could not be completed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-stack">
      <PageIntro eyebrow="ANALYSIS WORKFLOW" title="Analyze a news claim" description="Submit the post text to retrieve relevant records and request a grounded explanation." />
      <div className="analysis-layout">
        <form className="panel analysis-form" onSubmit={submit}>
          <div className="form-section-title"><div className="form-section-icon"><FileText size={18} /></div><div><h2>Post details</h2><p>Text is required. A URL is saved as provenance only; the API does not fetch page content.</p></div></div>
          {selectedPost && <div className="selected-record-banner">Selected dataset post <code>{selectedPost.content_id}</code><span>Ground truth: {selectedPost.ground_truth_label || "not provided"} · not a C2 prediction</span></div>}
          <label className="field-label" htmlFor="post-content">Post or claim text <span className="required-mark">Required</span></label>
          <textarea
            id="post-content"
            className="text-area"
            placeholder="Paste the suspicious post or claim you want to investigate..."
            value={content}
            onChange={(event) => setContent(event.target.value)}
            maxLength={20_000}
            required
          />
          <div className="field-meta"><span>Keep the original claim wording where possible.</span><span>{content.length.toLocaleString()} / 20,000</span></div>

          <label className="field-label" htmlFor="research-question">Research question <span className="optional-mark">Optional</span></label>
          <input id="research-question" className="text-input" value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={20_000} placeholder="What would you like to verify about this claim?" />

          <div className="form-row">
            <div className="form-field">
              <label className="field-label" htmlFor="source-url"><Globe size={14} /> Source URL <span className="optional-mark">Optional</span></label>
              <input id="source-url" className="text-input" type="url" value={sourceUrl} onChange={(event) => setSourceUrl(event.target.value)} placeholder="https://example.com/article" />
              <small className="input-hint">Stored as provenance; text is not fetched from this URL.</small>
            </div>
          </div>

          {error && <ErrorState message={error} />}
          <div className="form-footer">
            <div className="privacy-note"><ShieldCheck size={16} /><span>The analysis and evidence snapshot are saved for chat and feedback links.</span></div>
            <button className="button button-primary" type="submit" disabled={!content.trim() || loading}>
              {loading ? <><LoaderCircle className="spin" size={17} /> Analyzing...</> : <>Analyze claim <ArrowRight size={16} /></>}
            </button>
          </div>
        </form>
        <aside className="panel workflow-aside">
          <div className="eyebrow">WHAT HAPPENS NEXT</div>
          <h2>From text to evidence</h2>
          <ol className="workflow-steps">
            <li><span>01</span><div><strong>Retrieve</strong><p>The C3 service searches the selected evidence corpus with its configured BGE model.</p></div></li>
            <li><span>02</span><div><strong>Generate</strong><p>The selected provider prepares an explanation from retrieved records.</p></div></li>
            <li><span>03</span><div><strong>Validate</strong><p>The response reports support status, citations, warnings, and abstention where returned.</p></div></li>
          </ol>
          <div className="aside-disclaimer"><ShieldCheck size={16} /><span>Retrieved similarity is not a truth score. Review original sources before making a judgment.</span></div>
        </aside>
      </div>
    </div>
  );
}
