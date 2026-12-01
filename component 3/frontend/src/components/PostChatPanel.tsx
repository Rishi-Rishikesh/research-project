import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Bot, CircleAlert, LoaderCircle, MessageSquareHeart, Newspaper, Send, UserRound, X } from "lucide-react";
import { api, APIError } from "../api/client";
import type { ChatTurn, CitationResolution, DatasetPost } from "../api/types";

interface RateTarget {
  conversationId: string;
  assistantTurnId: string;
}

function friendlyError(error: unknown): string {
  if (!(error instanceof APIError)) return "The conversation could not be loaded. Please try again.";
  if (error.status === 503) return "The research service is temporarily unavailable. Please try again shortly.";
  if (error.status === 502 || error.status === 504) return "The answer could not be completed. Your question was saved; you can try another question.";
  if (error.status === 404) return "This conversation is no longer available.";
  return error.status && error.status < 500 ? error.message : "The conversation could not be completed. Please try again.";
}

export function PostChatPanel({ post, analysisId, onRate }: { post: DatasetPost; analysisId?: string; onRate: (target: RateTarget) => void }) {
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [citationByTurn, setCitationByTurn] = useState<Record<string, CitationResolution>>({});
  const [message, setMessage] = useState("");
  const [starting, setStarting] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);
  const assistantTurns = useMemo(() => turns.filter((turn) => turn.role === "assistant"), [turns]);

  useEffect(() => {
    let cancelled = false;
    const key = `truthlens.c3.postConversation.${post.content_id}`;
    async function start() {
      setStarting(true);
      setError(null);
      const saved = sessionStorage.getItem(key);
      if (saved) {
        try {
          const history = await api.getConversationHistory(saved);
          if (history.conversation.content_id === post.content_id) {
            if (cancelled) return;
            setConversationId(saved);
            setTurns(history.turns);
            const resolutions = await Promise.all(history.turns.filter((turn) => turn.role === "assistant" && turn.generation_status === "succeeded").map(async (turn) => {
              try { return [turn.turn_id, await api.resolveCitations(saved, turn.turn_id)] as const; }
              catch { return null; }
            }));
            if (!cancelled) setCitationByTurn(Object.fromEntries(resolutions.filter((item): item is NonNullable<typeof item> => item !== null)));
            if (!cancelled) setStarting(false);
            return;
          }
        } catch {
          sessionStorage.removeItem(key);
        }
      }
      try {
        const conversation = await api.createConversation({
          dataset_id: post.dataset_id,
          content_id: post.content_id,
          ...(analysisId ? { analysis_id: analysisId } : {}),
        });
        if (cancelled) return;
        sessionStorage.setItem(key, conversation.conversation_id);
        setConversationId(conversation.conversation_id);
        setTurns([]);
        setCitationByTurn({});
      } catch (reason) {
        if (!cancelled) setError(friendlyError(reason));
      } finally {
        if (!cancelled) setStarting(false);
      }
    }
    void start();
    return () => { cancelled = true; };
  }, [post.content_id, post.dataset_id, analysisId]);

  useEffect(() => { transcriptRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns]);

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!conversationId || !message.trim() || sending) return;
    const submitted = message.trim();
    setMessage("");
    setSending(true);
    setError(null);
    try {
      const result = await api.sendMessage(conversationId, submitted);
      setTurns((current) => [...current, result.user_turn, result.assistant_turn]);
      if (result.generation_status === "failed") {
        setError(result.error?.message || "The answer could not be generated. Your message was saved.");
      } else if (result.generation_status === "succeeded") {
        try {
          const resolution = await api.resolveCitations(conversationId, result.assistant_turn.turn_id);
          setCitationByTurn((current) => ({ ...current, [result.assistant_turn.turn_id]: resolution }));
        } catch {
          // The saved turn still contains its evidence snapshot if citation lookup is unavailable.
        }
      }
    } catch (reason) {
      setError(friendlyError(reason));
      setMessage(submitted);
    } finally {
      setSending(false);
    }
  }

  function onComposerKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  }

  const latestAssistant = assistantTurns.at(-1);

  return (
    <section className="post-chat-panel" aria-label="Ask AI about this post">
      <div className="post-chat-context"><span className="chat-context-icon"><Newspaper size={18} /></span><div><small>POST CONTEXT</small><strong>{post.content.slice(0, 120)}{post.content.length > 120 ? "…" : ""}</strong><span>Conversation is linked to this dataset post.</span></div></div>
      {starting ? <div className="chat-loading"><LoaderCircle size={18} className="spin" /> Preparing post conversation…</div> : (
        <>
          <div className="post-chat-transcript" aria-live="polite">
            {turns.length === 0 && <div className="post-chat-empty"><span><Bot size={22} /></span><strong>Ask about this post</strong><p>Responses use retrieved evidence and may abstain when the available material does not support an answer.</p></div>}
            {turns.map((turn) => {
              const isAssistant = turn.role === "assistant";
              const resolution = citationByTurn[turn.turn_id];
              return <article key={turn.turn_id} className={`post-chat-message ${isAssistant ? "post-chat-assistant" : "post-chat-user"}`}>
                <span className="post-chat-avatar">{isAssistant ? <Bot size={16} /> : <UserRound size={16} />}</span>
                <div className="post-chat-message-body"><div className="post-chat-message-meta"><strong>{isAssistant ? "TruthLens" : "You"}</strong>{isAssistant && <small className={`generation-pill generation-${turn.generation_status}`}>{turn.generation_status === "succeeded" ? "Evidence checked" : turn.generation_status}</small>}</div>
                  <p>{turn.content || (turn.generation_status === "failed" ? "The answer could not be generated." : "No answer text was returned.")}</p>
                  {isAssistant && turn.generation_status === "abstained" && <div className="chat-abstention-note"><CircleAlert size={14} /><span><strong>Not answered:</strong> {turn.warnings?.join(" ") || "The available evidence did not support an answer."}</span></div>}
                  {isAssistant && resolution?.citations?.length ? <div className="post-chat-citations"><strong>Evidence</strong>{resolution.citations.map((citation) => <div key={citation.evidence_id}><span>{citation.source_name || citation.source_identifier || "Source details unavailable"}</span>{citation.evidence_excerpt && <small>{citation.evidence_excerpt}</small>}{citation.source_url && <a href={citation.source_url} target="_blank" rel="noreferrer">Open source</a>}</div>)}</div> : null}
                  {isAssistant && resolution?.resolution_status === "not_citable" && <small className="citation-empty">No supported citations were returned for this answer.</small>}
                </div>
              </article>;
            })}
            {sending && <div className="chat-loading"><LoaderCircle size={17} className="spin" /> Retrieving evidence and generating…</div>}
            <div ref={transcriptRef} />
          </div>
          {error && <div className="post-chat-error" role="alert"><CircleAlert size={16} /> {error}</div>}
          <form className="post-chat-composer" onSubmit={(event) => void send(event)}>
            <label className="visually-hidden" htmlFor="post-question">Ask a question about this news post...</label>
            <textarea id="post-question" value={message} onChange={(event) => setMessage(event.target.value)} onKeyDown={onComposerKeyDown} placeholder="Ask a question about this news post..." rows={2} maxLength={20_000} disabled={starting || !conversationId || sending} />
            <div className="post-chat-composer-foot"><span>Enter to send · Shift + Enter for a new line</span><div><button className="icon-button" type="button" aria-label="Clear question" title="Clear question" onClick={() => setMessage("")} disabled={!message || sending}><X size={17} /></button><button className="button button-primary" type="submit" disabled={!message.trim() || !conversationId || sending}><Send size={15} /> Send</button></div></div>
          </form>
          {latestAssistant && conversationId && <button className="rate-conversation-button" type="button" onClick={() => onRate({ conversationId, assistantTurnId: latestAssistant.turn_id })}><MessageSquareHeart size={16} /> Rate this conversation</button>}
        </>
      )}
    </section>
  );
}
