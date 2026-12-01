import { useState, type FormEvent } from "react";
import { ArrowLeft, LoaderCircle, MessageSquareHeart, Send, Star } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { api, APIError } from "../api/client";
import type { FeedbackRequest } from "../api/types";
import { PageIntro } from "../components/PageIntro";
import { ErrorState, SuccessNotice } from "../components/StatusMessage";

interface FeedbackRouteState {
  contentId?: string;
  analysisId?: string;
  conversationId?: string;
  assistantTurnId?: string;
}

export function FeedbackPage() {
  const location = useLocation();
  const routeState = (location.state || {}) as FeedbackRouteState;
  const [rating, setRating] = useState<number | null>(null);
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitted, setSubmitted] = useState(false);
  const [loading, setLoading] = useState(false);
  const linkedToAnswer = Boolean(routeState.conversationId && routeState.assistantTurnId);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!rating) return;
    setError(null);
    setSubmitted(false);
    setLoading(true);
    const body: FeedbackRequest = {
      rating,
      ...(comment.trim() ? { comment: comment.trim() } : {}),
      ...(routeState.contentId ? { content_id: routeState.contentId } : {}),
      ...(routeState.analysisId ? { analysis_id: routeState.analysisId } : {}),
      ...(linkedToAnswer ? { conversation_id: routeState.conversationId, assistant_turn_id: routeState.assistantTurnId } : {}),
    };
    try {
      await api.submitFeedback(body);
      setSubmitted(true);
      setComment("");
      setRating(null);
    } catch (err) {
      setError(err instanceof APIError ? err.message : "Your feedback could not be submitted.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page-stack">
      <PageIntro eyebrow="RESEARCHER FEEDBACK" title="Share feedback" description="Your rating is stored by the backend and can be linked to the current analysis or answer." />
      <div className="feedback-layout">
        <form className="panel feedback-form" onSubmit={submit}>
          <div className="feedback-icon"><MessageSquareHeart size={22} /></div>
          <div className="eyebrow">RESPONSE QUALITY</div>
          <h2>How useful was this result?</h2>
          <p>Choose a rating and optionally explain what worked or needs improvement.</p>

          <fieldset className="rating-fieldset">
            <legend className="field-label">Your rating <span className="required-mark">Required</span></legend>
            <div className="rating-options" role="radiogroup" aria-label="Rating from one to five">
              {[1, 2, 3, 4, 5].map((value) => (
                <label key={value} className={`rating-option ${rating === value ? "rating-selected" : ""}`}>
                  <input type="radio" name="rating" value={value} checked={rating === value} onChange={() => setRating(value)} />
                  <Star size={18} fill={rating !== null && value <= rating ? "currentColor" : "none"} />
                  <span>{value}</span>
                </label>
              ))}
            </div>
            <div className="rating-caption"><span>Not useful</span><span>Very useful</span></div>
          </fieldset>

          <label className="field-label" htmlFor="feedback-comment">Comment <span className="optional-mark">Optional</span></label>
          <textarea id="feedback-comment" className="text-area feedback-textarea" value={comment} onChange={(event) => setComment(event.target.value)} maxLength={2_000} placeholder="Tell us what was helpful or what could be clearer..." />
          <div className="field-meta"><span>Do not include sensitive personal information.</span><span>{comment.length} / 2,000</span></div>

          {(routeState.contentId || linkedToAnswer) && (
            <div className="feedback-target"><span>Linked to</span><code>{linkedToAnswer ? `assistant turn ${routeState.assistantTurnId}` : `analysis ${routeState.contentId}`}</code></div>
          )}
          {error && <ErrorState message={error} />}
          {submitted && <SuccessNotice>Feedback submitted successfully.</SuccessNotice>}
          <div className="form-footer"><Link className="text-link" to="/"><ArrowLeft size={15} /> Back to workspace</Link><button className="button button-primary" type="submit" disabled={!rating || loading}>{loading ? <><LoaderCircle className="spin" size={16} /> Sending...</> : <>Submit feedback <Send size={15} /></>}</button></div>
        </form>
        <aside className="panel feedback-aside">
          <div className="eyebrow">ABOUT THIS FORM</div>
          <h3>Feedback is saved by the C3 API</h3>
          <p>Your response is sent to the implemented `POST /api/v1/feedback` endpoint.</p>
          <div className="aside-rule" />
          <p className="card-footnote">Feedback submission requires the PostgreSQL feedback migration. The form does not display prior feedback because the API does not expose a feedback history endpoint.</p>
        </aside>
      </div>
    </div>
  );
}
