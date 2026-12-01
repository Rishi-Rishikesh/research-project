import { useState, type FormEvent } from "react";
import { LoaderCircle, MessageSquareHeart, Send, Star, X } from "lucide-react";
import { api, APIError } from "../api/client";
import type { FeedbackRequest } from "../api/types";
import { ErrorState, SuccessNotice } from "./StatusMessage";

export interface FeedbackTarget {
  contentId: string;
  analysisId?: string;
  conversationId?: string;
  assistantTurnId?: string;
}

export function FeedbackDialog({ target, onClose }: { target: FeedbackTarget; onClose: () => void }) {
  const [rating, setRating] = useState<number | null>(null);
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!rating) return;
    setBusy(true);
    setError(null);
    const body: FeedbackRequest = {
      rating,
      ...(comment.trim() ? { comment: comment.trim() } : {}),
      content_id: target.contentId,
      ...(target.analysisId ? { analysis_id: target.analysisId } : {}),
      ...(target.conversationId ? { conversation_id: target.conversationId } : {}),
      ...(target.assistantTurnId ? { assistant_turn_id: target.assistantTurnId } : {}),
    };
    try {
      await api.submitFeedback(body);
      setSent(true);
      setComment("");
      setRating(null);
    } catch (reason) {
      setError(reason instanceof APIError ? reason.message : "Feedback could not be submitted. Please try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="dialog-backdrop feedback-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <section className="feedback-dialog" role="dialog" aria-modal="true" aria-labelledby="feedback-title">
        <button className="icon-button dialog-close" type="button" aria-label="Close feedback" onClick={onClose}><X size={19} /></button>
        <div className="feedback-dialog-icon"><MessageSquareHeart size={21} /></div>
        <p className="eyebrow">PRIVATE RESEARCH FEEDBACK</p>
        <h2 id="feedback-title">How helpful was this conversation?</h2>
        <p className="feedback-dialog-description">Your feedback is sent to the research team. Other users cannot browse feedback records here.</p>
        <form onSubmit={(event) => void submit(event)}>
          <fieldset className="feedback-stars">
            <legend>Rating <span>Required</span></legend>
            <div>{[1, 2, 3, 4, 5].map((value) => <label key={value} className={rating === value ? "feedback-star-selected" : ""}>
              <input type="radio" name="conversation-rating" value={value} checked={rating === value} onChange={() => setRating(value)} aria-label={`${value} out of 5`} />
              <Star size={22} fill={rating !== null && value <= rating ? "currentColor" : "none"} />
            </label>)}</div>
            <small><span>Not helpful</span><span>Very helpful</span></small>
          </fieldset>
          <label className="field-label" htmlFor="conversation-feedback">Comment <span className="optional-mark">Optional</span></label>
          <textarea id="conversation-feedback" className="text-area" value={comment} onChange={(event) => setComment(event.target.value)} maxLength={2_000} placeholder="What worked well, or what should be clearer?" />
          {error && <ErrorState message={error} />}
          {sent && <SuccessNotice>Feedback submitted successfully.</SuccessNotice>}
          <div className="feedback-dialog-actions"><button className="button button-outline" type="button" onClick={onClose}>Close</button><button className="button button-primary" type="submit" disabled={!rating || busy}>{busy ? <><LoaderCircle size={16} className="spin" /> Sending</> : <>Send feedback <Send size={15} /></>}</button></div>
        </form>
      </section>
    </div>
  );
}
